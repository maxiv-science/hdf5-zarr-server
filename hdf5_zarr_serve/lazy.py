"""Serve an HDF5 reconstruction directly as Zarr — no pre-built index required.

``LazyHdf5Mapper`` is a dict-like map (zarr key -> bytes) that resolves chunk
byte offsets on demand from the HDF5 chunk index: one B-tree probe per chunk
via ``get_chunk_info_by_coord``. Opening is therefore instant regardless of
file size; the first request for each chunk pays one cheap index lookup,
cached thereafter.

Pyramid structure and voxel size are auto-detected via the config heuristics
(hdf5.data_paths / hdf5.pixel_size_sources in defaults.yaml): the main 3-D
dataset plus its <data_path>_NN siblings, with pixel size read from common
HDF5 attribute/dataset conventions.

A candidate level with no chunk index (contiguous, not virtual — common in
files that predate a chunked-output pipeline, e.g. an unchunked legacy
full-res `exchange/data` with only its downscales chunked) is silently
skipped: the remaining chunked levels still form a usable pyramid. Only
raises if every candidate level is contiguous.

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
from .h5meta import (
    _downscale_factor_from_key,
    _hdf5_compressor,
    _physical_sources,
    find_data_path,
    resolve_pixel_size,
)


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


def _is_contiguous(h5_path: str, ds_key: str) -> bool:
    """A level is unservable (no chunk index) if its dataset — or, for a VDS
    pyramid, every one of its physical subfile leaves — is stored contiguous."""
    with h5py.File(h5_path, "r") as f:
        ds = f[ds_key]
        if ds.chunks is not None:
            return False
        if not ds.is_virtual:
            return True  # contiguous, not virtual: definitely unservable
    # VDS: only unservable if ALL physical leaves are contiguous.
    return all(
        h5py.File(p, "r")[d].chunks is None
        for _, p, d in _physical_sources(h5_path, ds_key)
    )


def _discover_candidates(
    h5_path: str, data_path: Optional[str], config: dict
) -> tuple[list[tuple[int, str]], float, list[str]]:
    """Return ([(factor, ds_key), ...] ascending, pixel_um, warnings).

    Pyramid level candidates come from the naming convention (<data_path>_NN
    siblings); voxel size from auto-detected pixel-size heuristics. If no
    pixel size can be determined the volume is still served with a 1 µm
    placeholder (viewable, but measurements/scale bars are not physical) and
    a warning is recorded — shown in the /open response and server log.
    """
    warnings: list[str] = []
    if data_path is None:
        data_path = find_data_path(h5_path, config["hdf5"]["data_paths"])
        print(f"[lazy] auto-detected data_path: {data_path}", flush=True)
    pixel_size = resolve_pixel_size(h5_path, None, config)
    if pixel_size is None:
        warnings.append(
            "Pixel size could not be determined — using a 1 µm placeholder. Add a " \
            "matching entry to hdf5.pixel_size_sources in the config to fix."
        )
        pixel_um = 1.0
    else:
        pixel_um = pixel_size * 1e6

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
    return factors, pixel_um, warnings


def _make_zattrs(kept: list[tuple[int, str]], pixel_um: float) -> dict:
    """OME-NGFF multiscales for the levels that survived building (renumbered)."""
    return {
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
                    for idx, (factor, _) in enumerate(kept)
                ],
            }
        ]
    }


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
                "there is no chunk index to serve. Rechunk the data."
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

        candidates, pixel_um, warnings = _discover_candidates(self._h5_path, data_path, config)
        self.warnings: list[str] = warnings

        # Build each candidate level, skipping any that can't be byte-served (contiguous/unchunked
        self._levels: list[_Level] = []
        kept: list[tuple[int, str]] = []
        for factor, ds_key in candidates:
            try:
                if _is_contiguous(self._h5_path, ds_key):
                    raise ValueError("contiguous (unchunked) — no chunk index to serve")
                self._levels.append(_build_level(self._h5_path, ds_key))
                kept.append((factor, ds_key))
            except ValueError as exc:
                msg = f"Skipped pyramid level {ds_key}: {exc}"
                self.warnings.append(msg)
        for w in self.warnings:
            print(f"[lazy] WARNING: {w}", flush=True)
        if not self._levels:
            raise ValueError(
                f"No servable pyramid level in {self._h5_path}: "
                + "; ".join(self.warnings)
            )
        zattrs = _make_zattrs(kept, pixel_um)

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
