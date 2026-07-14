"""Serve an HDF5 reconstruction directly as Zarr — no sidecar required.

``LazyHdf5Mapper`` presents the same dict-like interface as the Parquet mapper
in server.py (zarr key -> bytes) but resolves chunk byte offsets on demand from
the HDF5 chunk index: one B-tree probe per chunk via
``get_chunk_info_by_coord`` instead of the full-file walk a sidecar needs at
generation time. Opening is therefore instant regardless of file size; the
first request for each chunk pays one cheap index lookup, cached thereafter.

Metadata resolution order:
  1. Embedded OME-NGFF attributes on the HDF5 root group:
       multiscales — JSON string, the standard OME-NGFF v0.4 block whose
                     dataset "path" entries are HDF5 dataset paths
                     (e.g. "exchange/data", "exchange/data_02"); voxel size is
                     encoded in its coordinateTransformations
       omero       — JSON string, OME-NGFF display metadata (channel window);
                     copied verbatim into the served .zattrs when present
  2. Auto-detection via the same config heuristics the sidecar generator uses
     (sidecar.data_paths / sidecar.pixel_size_sources in defaults.yaml).

Works for plain chunked HDF5 files and for VDS pyramids (the reconblazer
recon.h5 layout, any nesting depth) — VDS levels are stitched by mapping each
global chunk index to the physical subfile that stores it.
"""

from __future__ import annotations

import bisect
import json
import os
import threading
from typing import Optional

import h5py
import numpy as np

from .config import load_config
from .sidecar import (
    _downscale_factor_from_key,
    _hdf5_compressor,
    _physical_sources,
    find_data_path,
    resolve_pixel_size,
)

_MULTISCALES_ATTR = "multiscales"
_OMERO_ATTR = "omero"


def _read_json_attr(h5_path: str, attr: str):
    """Parse a JSON-string root attribute; None when absent."""
    with h5py.File(h5_path, "r") as f:
        raw = f.attrs.get(attr)
    if raw is None:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        return json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Malformed {attr!r} root attribute in {h5_path}: {exc}")


class _Level:
    """One pyramid level: zarr metadata + the physical-subfile lookup table."""

    __slots__ = ("ds_key", "zarray_json", "chunk_shape", "z_starts", "sources", "compressor")

    def __init__(self, ds_key: str, zarray_json: str, chunk_shape: tuple,
                 z_starts: list[int], sources: list[tuple[int, str, str]],
                 compressor: Optional[dict] = None):
        self.ds_key = ds_key
        self.zarray_json = zarray_json
        self.chunk_shape = chunk_shape
        self.z_starts = z_starts    # sorted global z element offsets, for bisect
        self.sources = sources      # [(z_start, abs_path, dset_name), ...] same order
        self.compressor = compressor  # numcodecs dict advertised in .zarray, or None


def _read_embedded_multiscales(h5_path: str) -> Optional[list]:
    """Return the parsed multiscales list from the root attribute, or None."""
    parsed = _read_json_attr(h5_path, _MULTISCALES_ATTR)
    if parsed is None:
        return None
    if not isinstance(parsed, list) or not parsed or "datasets" not in parsed[0]:
        raise ValueError(f"'multiscales' root attribute in {h5_path} is not an OME-NGFF multiscales list")
    return parsed


def _discover_levels(h5_path: str, data_path: Optional[str], config: dict) -> tuple[list, dict]:
    """Return ([(ds_key, scale_um), ...] ascending, served_zattrs_dict).

    Prefers the embedded multiscales attribute; falls back to the sidecar
    naming convention (<data_path>_NN siblings) with auto-detected pixel size.
    """
    embedded = _read_embedded_multiscales(h5_path)
    if embedded is not None:
        entries = embedded[0]["datasets"]
        levels = []
        with h5py.File(h5_path, "r") as f:
            for entry in entries:
                ds_key = entry["path"]
                if ds_key not in f:
                    raise ValueError(
                        f"multiscales attribute references missing dataset {ds_key!r} in {h5_path}"
                    )
                levels.append(ds_key)
        # Served .zattrs: same block with HDF5 paths remapped to level indices.
        served = json.loads(json.dumps(embedded))  # deep copy
        for idx, entry in enumerate(served[0]["datasets"]):
            entry["path"] = str(idx)
        print(f"[lazy] using embedded multiscales attribute ({len(levels)} levels)", flush=True)
        return levels, {"multiscales": served}

    # Fallback: naming convention + pixel-size heuristics (same as the sidecar).
    if data_path is None:
        data_path = find_data_path(h5_path, config["sidecar"]["data_paths"])
        print(f"[lazy] auto-detected data_path: {data_path}", flush=True)
    pixel_size = resolve_pixel_size(h5_path, None, config)
    if pixel_size is None:
        raise ValueError(
            "Could not determine pixel size: no 'multiscales' or 'pixel_size_m' root "
            "attribute in the HDF5 file, and no config pixel_size_sources entry matched. "
            "Embed the metadata or extend sidecar.pixel_size_sources in the config."
        )

    group_path = os.path.dirname(data_path)
    ds_base = os.path.basename(data_path)
    factors = [(1, data_path)]
    with h5py.File(h5_path, "r") as f:
        group = f[group_path] if group_path else f
        for k in group.keys():
            if not k.startswith(ds_base + "_"):
                continue
            obj = group[k]
            if not isinstance(obj, h5py.Dataset):
                continue
            factor = _downscale_factor_from_key(k)
            if factor > 1:
                factors.append((factor, f"{group_path}/{k}" if group_path else k))
    factors.sort()

    pixel_um = pixel_size * 1e6
    levels = [ds_key for _, ds_key in factors]
    zattrs = {
        "multiscales": [
            {
                "version": "0.4",
                "axes": [
                    {"name": "z", "type": "space", "unit": "micrometer"},
                    {"name": "y", "type": "space", "unit": "micrometer"},
                    {"name": "x", "type": "space", "unit": "micrometer"},
                ],
                "datasets": [
                    {
                        "path": str(idx),
                        "coordinateTransformations": [
                            {"type": "scale", "scale": [pixel_um * factor] * 3},
                        ],
                    }
                    for idx, (factor, _) in enumerate(factors)
                ],
            }
        ]
    }
    return levels, zattrs


def _build_level(h5_path: str, ds_key: str) -> _Level:
    """Resolve one level's physical sources and build its zarr array metadata."""
    with h5py.File(h5_path, "r") as f:
        ds = f[ds_key]
        global_shape = list(ds.shape)
        if ds.ndim != 3:
            raise ValueError(f"{ds_key} in {h5_path} is {ds.ndim}-D; only 3-D volumes are supported")
        if ds.chunks is None and not ds.is_virtual:
            raise ValueError(
                f"{ds_key} in {h5_path} is contiguous (not chunked, not virtual) — "
                "there is no chunk index to serve. Generate a sidecar or rechunk the data."
            )

    sources = sorted(_physical_sources(h5_path, ds_key), key=lambda s: s[0])
    z0, fpath0, dset0 = sources[0]
    with h5py.File(fpath0, "r") as f:
        leaf = f[dset0]
        chunk_shape = leaf.chunks
        dtype = leaf.dtype
        compressor = _hdf5_compressor(leaf)

    chunk_z = chunk_shape[0]
    for z_start, fpath, _ in sources:
        if z_start % chunk_z != 0:
            raise ValueError(
                f"{ds_key}: subfile {os.path.basename(fpath)} starts at z={z_start}, "
                f"not a multiple of chunk_z={chunk_z} — chunks would straddle subfiles"
            )

    zarray = {
        "zarr_format": 2,
        "shape": global_shape,
        "chunks": list(chunk_shape),
        "dtype": np.dtype(dtype).str,
        "compressor": compressor,
        "fill_value": 0,
        "order": "C",
        "filters": None,
    }
    return _Level(
        ds_key=ds_key,
        zarray_json=json.dumps(zarray),
        chunk_shape=tuple(chunk_shape),
        z_starts=[s[0] for s in sources],
        sources=sources,
        compressor=compressor,
    )


class LazyHdf5Mapper:
    """Dict-like zarr-key → bytes mapper backed directly by an HDF5 file."""

    def __init__(self, h5_path: str, data_path: Optional[str] = None,
                 config: Optional[dict] = None):
        if config is None:
            config = load_config()
        self._h5_path = os.path.abspath(h5_path)

        level_keys, zattrs = _discover_levels(self._h5_path, data_path, config)
        omero = _read_json_attr(self._h5_path, _OMERO_ATTR)
        if omero is not None:
            zattrs["omero"] = omero
        self._levels: list[_Level] = [_build_level(self._h5_path, k) for k in level_keys]

        self._meta: dict[str, bytes] = {
            ".zgroup": json.dumps({"zarr_format": 2}).encode(),
            ".zattrs": json.dumps(zattrs).encode(),
        }
        for idx, level in enumerate(self._levels):
            self._meta[f"{idx}/.zarray"] = level.zarray_json.encode()

        # Per-subfile handles, opened lazily on first chunk request:
        #   dataset ids for index probes (guarded by _h5_lock — HDF5 is not
        #   thread-safe), raw fds for lock-free positional reads (os.pread).
        self._h5_files: dict[str, h5py.File] = {}
        self._dsets: dict[tuple[str, str], h5py.Dataset] = {}
        self._fds: dict[str, int] = {}
        self._h5_lock = threading.Lock()
        self._offset_cache: dict[str, tuple[str, int, int, int]] = {}
        self._codec_cache: dict[str, object] = {}  # per-level numcodecs codec (filter-mask normalization)

        for idx, level in enumerate(self._levels):
            za = json.loads(level.zarray_json)
            print(
                f"[lazy]   level {idx} ({level.ds_key}): shape={za['shape']} "
                f"chunks={za['chunks']} dtype={za['dtype']} "
                f"subfiles={len(level.sources)}",
                flush=True,
            )

    # ── chunk resolution ─────────────────────────────────────────────────────

    def _resolve(self, key: str) -> tuple[str, int, int, int]:
        """Map 'level/cz.cy.cx' → (abs_path, byte_offset, length, filter_mask)
        via one B-tree probe."""
        cached = self._offset_cache.get(key)
        if cached is not None:
            return cached

        level_str, _, chunk_str = key.partition("/")
        try:
            level = self._levels[int(level_str)]
            cz, cy, cx = (int(c) for c in chunk_str.split("."))
        except (ValueError, IndexError):
            raise KeyError(key)

        chunk_z, chunk_y, chunk_x = level.chunk_shape
        gz = cz * chunk_z  # global z element offset of the chunk
        i = bisect.bisect_right(level.z_starts, gz) - 1
        if i < 0:
            raise KeyError(key)
        z_start, fpath, dset_name = level.sources[i]
        local_coord = (gz - z_start, cy * chunk_y, cx * chunk_x)

        with self._h5_lock:
            ds = self._dsets.get((fpath, dset_name))
            if ds is None:
                f = self._h5_files.get(fpath)
                if f is None:
                    f = h5py.File(fpath, "r")
                    self._h5_files[fpath] = f
                ds = f[dset_name]
                self._dsets[(fpath, dset_name)] = ds
            if any(c < 0 or c >= s for c, s in zip(local_coord, ds.shape)):
                raise KeyError(key)
            info = ds.id.get_chunk_info_by_coord(local_coord)

        if info is None or info.byte_offset is None:
            raise KeyError(key)  # unallocated chunk → zarr client uses fill_value
        resolved = (fpath, int(info.byte_offset), int(info.size), int(info.filter_mask))
        self._offset_cache[key] = resolved
        return resolved

    def _get_fd(self, path: str) -> int:
        with self._h5_lock:
            fd = self._fds.get(path)
            if fd is None:
                fd = os.open(path, os.O_RDONLY)
                self._fds[path] = fd
            return fd

    def __getitem__(self, key: str) -> bytes:
        meta = self._meta.get(key)
        if meta is not None:
            return meta
        path, offset, length, filter_mask = self._resolve(key)
        data = os.pread(self._get_fd(path), length, offset)
        if filter_mask:
            data = self._normalize(key, data)
        return data

    def _normalize(self, key: str, data: bytes) -> bytes:
        """Re-encode a filter-skipped chunk so the wire matches the .zarray codec.

        HDF5 compression filters can be optional: a chunk that didn't compress is 
        stored raw with a nonzero per-chunk filter_mask. Zarr has no per-chunk
        codec concept, so serving those bytes as-is makes the client's decoder
        fail. Compress them here instead. (Our _hdf5_compressor only maps single-filter 
        pipelines — blosc or gzip — so any nonzero mask means "the one compressor was skipped".)
        """
        level = self._levels[int(key.partition("/")[0])]
        if level.compressor is None:
            return data
        codec = self._codec_cache.get(level.ds_key)
        if codec is None:
            import numcodecs
            codec = numcodecs.get_codec(level.compressor)
            self._codec_cache[level.ds_key] = codec
        return bytes(codec.encode(data))

    def close(self) -> None:
        with self._h5_lock:
            for f in self._h5_files.values():
                try:
                    f.close()
                except Exception:
                    pass
            self._h5_files.clear()
            self._dsets.clear()
            for fd in self._fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fds.clear()


def annotate_hdf5(h5_path: str, multiscales: list, omero: Optional[dict] = None) -> None:
    """Write the OME-NGFF metadata attributes onto an HDF5 file's root group.

    ``multiscales`` is the OME-NGFF v0.4 list whose dataset paths are HDF5
    dataset paths (voxel size lives in its coordinateTransformations).
    ``omero`` is the optional OME-NGFF display-metadata dict (channel window).
    Both are stored as JSON string attributes so sidecar generators and the
    lazy mapper can copy them verbatim.
    """
    with h5py.File(h5_path, "r+") as f:
        f.attrs[_MULTISCALES_ATTR] = json.dumps(multiscales)
        if omero is not None:
            f.attrs[_OMERO_ATTR] = json.dumps(omero)
