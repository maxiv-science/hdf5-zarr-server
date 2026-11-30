"""Serve an HDF5 reconstruction directly as a Zarr v3 store, no conversion.

``Hdf5Store`` is a dict-like map (zarr key -> bytes): the ``zarr.json``
documents (built once at open time by ``ome_zarr``) and the chunks, whose byte
offsets come from the HDF5 chunk index. The first request touching a physical
subfile reads that subfile's *whole* chunk index in one pass (``chunk_index``:
``chunk_iter``, cached on disk); every lookup after that is an array index with
no HDF5 call and no lock. Opening is instant regardless of file size.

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
import re
import threading
from typing import Optional

import h5py
import numpy as np

from . import chunk_index, ome_zarr
from .config import load_config
from .h5meta import (
    chunk_factor_for_target,
    downscale_factor_from_key,
    find_data_path,
    first_physical_source,
    hdf5_compressor,
    physical_sources,
    read_display_metadata,
    resolve_pixel_size,
)


class _Level:
    """One pyramid level: zarr metadata + the physical-subfile lookup table.

    ``chunk_shape`` is always the *physical* HDF5 chunk shape (used by
    ``_resolve`` for byte-offset lookups). ``factor`` is the per-axis chunk
    aggregation applied when serving: factor > 1 means the served ("logical")
    chunk is ``chunk_shape x factor`` physical chunks, assembled on the fly.
    ``verbatim`` says whether a served chunk is the stored bytes as they are;
    otherwise it is assembled and served raw (``zarr.json`` lists only the
    ``bytes`` codec) — when aggregating, or when the stored codec has no Zarr v3
    equivalent.
    """

    __slots__ = (
        "ds_key", "array_json", "chunk_shape", "z_starts", "sources",
        "compressor", "factor", "shape", "dtype", "verbatim",
    )

    def __init__(self, ds_key: str, array_json: str, chunk_shape: tuple,
                 z_starts: list[int], sources: list[tuple[int, str, str]],
                 compressor: Optional[dict] = None,
                 factor: tuple[int, int, int] = (1, 1, 1),
                 shape: Optional[tuple[int, int, int]] = None,
                 dtype: Optional[np.dtype] = None,
                 verbatim: bool = True):
        self.ds_key = ds_key
        self.array_json = array_json  # the level's zarr.json
        self.chunk_shape = chunk_shape   # physical HDF5 chunk shape
        self.z_starts = z_starts    # sorted global z element offsets, for bisect
        self.sources = sources      # [(z_start, abs_path, dset_name), ...] same order
        self.compressor = compressor  # stored-chunk codec, numcodecs config (decoding)
        self.factor = factor        # per-axis chunk aggregation (1,1,1) = none
        self.shape = shape          # global array shape (for ragged-edge clamping)
        self.dtype = dtype          # numpy dtype (for assembling aggregated blocks)
        self.verbatim = verbatim    # served chunk == stored chunk bytes


class _SkipLevel(Exception):
    """A candidate pyramid level that cannot be served: contiguous (no chunk
    index), or compressed in a way the server cannot pass on correctly. Carries
    the shape/chunks resolved so far so the status page can list it as a
    non-servable row."""

    def __init__(self, reason: str, shape=None, chunks=None):
        super().__init__(reason)
        self.reason = reason
        self.shape = list(shape) if shape is not None else None
        self.chunks = list(chunks) if chunks is not None else None


def _discover_candidates(
    h5_path: str, data_path: Optional[str], config: dict,
    pixel_size_override: Optional[float] = None,
) -> tuple[list[tuple[int, str]], float, list[str], str]:
    """Return ([(factor, ds_key), ...] ascending, pixel_um, warnings, base_key).

    ``base_key`` is the pyramid's factor-1 base dataset (e.g. 'exchange/data') —
    the value that means "which pyramid", distinct from whichever level ends up
    served as level 0.

    Pyramid level candidates come from the naming convention (<data_path>_NN
    siblings); voxel size from *pixel_size_override* (metres) when given, else
    auto-detected pixel-size heuristics. If no pixel size can be determined the
    volume is still served with a 1 µm placeholder (viewable, but
    measurements/scale bars are not physical) and a warning is recorded —
    shown in the /open response and server log.
    """
    warnings: list[str] = []
    if data_path is None:
        data_path = find_data_path(h5_path, config["hdf5"]["data_paths"])
        print(f"[hdf5] auto-detected data_path: {data_path}", flush=True)
    pixel_size = resolve_pixel_size(h5_path, pixel_size_override, config)
    if pixel_size is None:
        warnings.append(
            "Pixel size could not be determined — using a 1 µm placeholder. Add a " \
            "matching entry to hdf5.pixel_size_sources in the config to fix."
        )
        pixel_um = 1.0
    else:
        pixel_um = pixel_size * 1e6

    group_path = os.path.dirname(data_path)
    ds_leaf = os.path.basename(data_path)
    # If data_path itself points at a downscale level (e.g. 'exchange/data_02'),
    # strip the trailing _NN so the pyramid siblings — data, data_02, data_04, …
    # — are all discovered relative to the *base* name, not 'data_02_NN' (which
    # doesn't exist). Otherwise only that one level would be served and viewers
    # would try to load a single huge volume.
    base_factor = downscale_factor_from_key(ds_leaf)
    ds_base = re.sub(r"_\d+$", "", ds_leaf) if base_factor > 1 else ds_leaf
    base_key = f"{group_path}/{ds_base}" if group_path else ds_base

    factors = []
    with h5py.File(h5_path, "r") as f:
        group = f[group_path] if group_path else f
        # The base (factor-1) dataset, if present in the file.
        if ds_base in group and isinstance(group[ds_base], h5py.Dataset):
            factors.append((1, base_key))
        for k in group.keys():
            if not k.startswith(ds_base + "_"):
                continue
            obj = group[k]
            if not isinstance(obj, h5py.Dataset):
                continue
            factor = downscale_factor_from_key(k)
            if factor > 1:
                factors.append((factor, f"{group_path}/{k}" if group_path else k))
    if not factors:  # data_path pointed at something with no pyramid siblings
        factors.append((1, data_path))
        base_key = data_path
    factors.sort()
    return factors, pixel_um, warnings, base_key


def _build_level(h5_path: str, ds_key: str, target_chunk_bytes: int = 0) -> _Level:
    """Resolve one level's physical sources and build its zarr array metadata.

    ``target_chunk_bytes`` > 0 enables chunk aggregation: the served grid is the
    physical grid coarsened so each logical chunk is ~target_chunk_bytes. When
    it kicks in (factor > 1) the served chunks are assembled on the fly and
    served raw, so ``zarr.json`` lists only the ``bytes`` codec; when it doesn't
    (factor == 1) chunks are served verbatim with their stored codec — unless
    that codec has no v3 equivalent (DEFLATE), when they are decoded and served
    raw the same way.
    """
    with h5py.File(h5_path, "r") as f:
        ds = f[ds_key]
        global_shape = list(ds.shape)
        if ds.ndim != 3:
            raise ValueError(f"{ds_key} in {h5_path} is {ds.ndim}-D; only 3-D volumes are supported")
        if ds.chunks is None and not ds.is_virtual:
            raise _SkipLevel(
                "contiguous (unchunked) — no chunk index to serve", shape=global_shape
            )

    # Servability checks look at one leaf only, *before* the full VDS walk: the
    # walk opens every subfile, and a skipped level would otherwise cost one
    # remote open per subfile just to be thrown away.
    _, fpath0, dset0 = first_physical_source(h5_path, ds_key)
    with h5py.File(fpath0, "r") as f:
        leaf = f[dset0]
        leaf_chunks = leaf.chunks
        if leaf_chunks is None:
            raise _SkipLevel("contiguous (unchunked) — no chunk index to serve", shape=global_shape)
        chunk_shape = tuple(leaf_chunks)
        dtype = leaf.dtype
        try:
            compressor = hdf5_compressor(leaf)
        except ValueError as exc:  # a filter pipeline that cannot be served correctly
            raise _SkipLevel(str(exc), shape=global_shape, chunks=chunk_shape)
    # A level stored as whole z-slices (chunks like 1×Y×X) is served as it is, one
    # slice per chunk: cheap for z-slice views, and viewers pick a coarser,
    # block-chunked level for 3-D.

    # One VDS walk per level (opens the master + each subfile once).
    sources = sorted(physical_sources(h5_path, ds_key), key=lambda s: s[0])
    chunk_z = chunk_shape[0]
    for z_start, fpath, _ in sources:
        if z_start % chunk_z != 0:
            raise ValueError(
                f"{ds_key}: subfile {os.path.basename(fpath)} starts at z={z_start}, "
                f"not a multiple of chunk_z={chunk_z} — chunks would straddle subfiles"
            )

    factor = chunk_factor_for_target(chunk_shape, np.dtype(dtype).itemsize, target_chunk_bytes)
    # Cap per axis at the number of physical chunks on that axis (can only shrink
    # the factor, so it stays within the byte ceiling chunk_factor_for_target set).
    caps = [max(1, -(-g // c)) for g, c in zip(global_shape, chunk_shape)]  # ceil(g/c)
    factor = (min(factor[0], caps[0]), min(factor[1], caps[1]), min(factor[2], caps[2]))
    # An aggregated chunk is an integer multiple of the physical chunk; the
    # ragged last chunk on each axis is served at full chunk shape, padded with
    # fill_value beyond the array (zarr edge-chunk semantics).
    served_chunks = [c * f for c, f in zip(chunk_shape, factor)]
    stored_codecs = ome_zarr.codecs(dtype, compressor)
    verbatim = factor == (1, 1, 1) and stored_codecs is not None
    # Assembled blocks are raw, in the stored dtype (so the stored byte order).
    array = ome_zarr.array_metadata(
        global_shape, dtype, served_chunks,
        stored_codecs if verbatim else ome_zarr.codecs(dtype, None),
    )
    return _Level(
        ds_key=ds_key,
        array_json=json.dumps(array),
        chunk_shape=chunk_shape,
        z_starts=[s[0] for s in sources],
        sources=sources,
        compressor=compressor,
        factor=factor,
        shape=tuple(global_shape),
        dtype=np.dtype(dtype),
        verbatim=verbatim,
    )


class Hdf5Store:
    """Dict-like zarr-key -> bytes mapper backed directly by an HDF5 file."""

    def __init__(self, h5_path: str, data_path: Optional[str] = None,
                 config: Optional[dict] = None, pixel_size: Optional[float] = None,
                 target_chunk_bytes: int = 0):
        if config is None:
            config = load_config()
        self._h5_path = os.path.abspath(h5_path)

        candidates, pixel_um, warnings, base_key = _discover_candidates(
            self._h5_path, data_path, config, pixel_size_override=pixel_size
        )
        self.warnings: list[str] = warnings
        self.pixel_um: float = pixel_um  # voxel size at level 0 (µm), for the status UI
        # The pyramid's base (factor-1) dataset — what "data path" means, distinct
        # from the served level-0 key (a coarser sibling if the base is skipped).
        self._base_data_path: str = base_key

        # Build each candidate level, skipping any that can't be byte-served
        # (contiguous/unchunked). Skipped levels are
        # recorded (with reason + shape/chunks when known) so the status page
        # can list them as non-servable rows.
        self._levels: list[_Level] = []
        self._skipped: list[dict] = []
        kept_factors: list[int] = []
        for factor, ds_key in candidates:
            try:
                # single VDS walk and raises _SkipLevel for non-servable (contiguous) levels,
                # carrying the shape/chunks it already resolved for the status table.
                level = _build_level(self._h5_path, ds_key, target_chunk_bytes)
                self._levels.append(level)
                kept_factors.append(factor)
            except _SkipLevel as skip:
                self._skipped.append({
                    "ds_key": ds_key,
                    "shape": skip.shape,
                    "physical_chunks": skip.chunks,
                    "reason": skip.reason,
                })
                print(f"[hdf5] skipped level {ds_key}: {skip.reason}", flush=True)
        for w in self.warnings:
            print(f"[hdf5] WARNING: {w}", flush=True)
        if not self._levels:
            reasons = [f"{s['ds_key']}: {s['reason']}" for s in self._skipped]
            raise ValueError(
                f"No servable pyramid level in {self._h5_path}: "
                + "; ".join(reasons + self.warnings)
            )
        file_meta, rejected = read_display_metadata(self._h5_path)
        group, meta_warnings = ome_zarr.group_metadata(
            kept_factors,
            pixel_um,
            file_meta,
            [level.dtype for level in self._levels],
            name=os.path.splitext(os.path.basename(self._h5_path))[0],
        )
        for w in rejected + meta_warnings:
            print(f"[hdf5] WARNING: {w}", flush=True)
        self.warnings.extend(rejected + meta_warnings)

        self._meta: dict[str, bytes] = {"zarr.json": json.dumps(group).encode()}
        for idx, level in enumerate(self._levels):
            self._meta[f"{idx}/zarr.json"] = level.array_json.encode()

        # Raw file descriptors per subfile, opened on first chunk request, for
        # lock-free positional reads (os.pread); the lock only guards opening.
        self._fds: dict[str, int] = {}
        self._fd_lock = threading.Lock()
        self._codec_cache: dict[str, object] = {}  # per-level numcodecs codec (filter-mask normalization)

        # Whole-subfile chunk indexes, keyed (abs_path, dset_name). One Future
        # per subfile so concurrent first requests (and the background
        # prefetch) share a single build.
        self._indexes: dict[tuple[str, str], chunk_index.ChunkIndex] = {}
        self._index_futures: dict[tuple[str, str], object] = {}
        self._index_guard = threading.Lock()
        self._closed = threading.Event()

        for idx, level in enumerate(self._levels):
            arr = json.loads(level.array_json)
            print(
                f"[hdf5]   level {idx} ({level.ds_key}): shape={arr['shape']} "
                f"chunks={arr['chunk_grid']['configuration']['chunk_shape']} "
                f"dtype={arr['data_type']} subfiles={len(level.sources)}",
                flush=True,
            )

    # ── chunk resolution ─────────────────────────────────────────────────────

    def _get_index(self, fpath: str, dset_name: str) -> chunk_index.ChunkIndex:
        """The subfile's whole chunk index, building it on first use (blocks the
        caller until ready)."""
        key = (fpath, dset_name)
        idx = self._indexes.get(key)
        if idx is not None:
            return idx
        with self._index_guard:
            fut = self._index_futures.get(key)
            if fut is None:
                fut = chunk_index.submit(fpath, dset_name)
                self._index_futures[key] = fut
        try:
            idx, seconds, from_cache = fut.result()
        except BaseException:
            # Transient (e.g. network) failure: forget the Future so the next
            # request retries instead of failing forever.
            with self._index_guard:
                if self._index_futures.get(key) is fut:
                    del self._index_futures[key]
            raise
        with self._index_guard:
            if key not in self._indexes:
                self._indexes[key] = idx
                print(f"[index] {os.path.basename(fpath)}:{dset_name} "
                      f"{idx.n_allocated} chunks {'loaded from cache' if from_cache else 'built'} "
                      f"in {seconds:.1f}s", flush=True)
        return idx

    def start_index_prefetch(self) -> threading.Thread:
        """Build every level's subfile indexes in the background, coarsest level
        first (viewers open at the coarsest level and zoom in, so this tends to
        finish a level before it is first needed).

        One subfile at a time, so prefetch occupies at most one index worker and
        on-demand builds for whatever the viewer is looking at right now never
        queue behind it. Stops early when the mapper is closed (evicted).
        """
        def _run() -> None:
            for level in reversed(self._levels):
                for _, fpath, dset_name in level.sources:
                    if self._closed.is_set():
                        return
                    try:
                        self._get_index(fpath, dset_name)
                    except Exception as exc:
                        print(f"[index] prefetch {os.path.basename(fpath)} failed: {exc}",
                              flush=True)
        t = threading.Thread(target=_run, name="chunk-index-prefetch", daemon=True)
        t.start()
        return t

    def _resolve(self, level_idx: int, cz: int, cy: int, cx: int) -> tuple[str, int, int, int]:
        """Physical chunk (cz, cy, cx) of a level -> (abs_path, byte_offset, length,
        filter_mask); KeyError if it is not stored."""
        level = self._levels[level_idx]
        chunk_z = level.chunk_shape[0]
        gz = cz * chunk_z  # global z element offset of the chunk
        i = bisect.bisect_right(level.z_starts, gz) - 1
        if i < 0:
            raise KeyError((level_idx, cz, cy, cx))
        z_start, fpath, dset_name = level.sources[i]
        hit = self._get_index(fpath, dset_name).lookup((gz - z_start) // chunk_z, cy, cx)
        if hit is None:
            raise KeyError((level_idx, cz, cy, cx))  # unallocated / out of range -> fill_value
        return (fpath, *hit)

    def _get_fd(self, path: str) -> int:
        with self._fd_lock:
            fd = self._fds.get(path)
            if fd is None:
                fd = os.open(path, os.O_RDONLY)
                self._fds[path] = fd
            return fd

    def __getitem__(self, key: str) -> bytes:
        """``zarr.json`` / ``<level>/zarr.json`` metadata, or the chunk at
        ``<level>/c/<z>/<y>/<x>``. KeyError for anything else, or a chunk that
        is not stored (the client then uses fill_value)."""
        meta = self._meta.get(key)
        if meta is not None:
            return meta
        parts = key.split("/")
        try:
            if len(parts) != 5 or parts[1] != "c":
                raise ValueError
            level_idx, cz, cy, cx = (int(p) for p in (parts[0], *parts[2:]))
            if min(level_idx, cz, cy, cx) < 0:
                raise ValueError
            level = self._levels[level_idx]
        except (ValueError, IndexError):
            raise KeyError(key)

        if level.verbatim:
            # Serve the stored chunk bytes (possibly still compressed); the
            # client decodes using the codecs in the level's zarr.json.
            path, offset, length, filter_mask = self._resolve(level_idx, cz, cy, cx)
            data = os.pread(self._get_fd(path), length, offset)
            if filter_mask:
                data = self._normalize(level, data)
            return data
        # Aggregated, or a stored codec v3 cannot name: decode and assemble.
        return self._assemble(level, level_idx, cz, cy, cx)

    def _codec(self, level: _Level):
        """Cached numcodecs codec for a level's stored compressor."""
        codec = self._codec_cache.get(level.ds_key)
        if codec is None:
            import numcodecs
            codec = numcodecs.get_codec(level.compressor)
            self._codec_cache[level.ds_key] = codec
        return codec

    def _normalize(self, level: _Level, data: bytes) -> bytes:
        """Re-encode a filter-skipped chunk so the wire matches the zarr.json codecs.

        HDF5 compression filters can be optional: a chunk that didn't compress is
        stored raw with a nonzero per-chunk filter_mask. Zarr has no per-chunk
        codec concept, so serving those bytes as-is makes the client's decoder
        fail. Compress them here instead. (Our hdf5_compressor only maps
        single-filter pipelines — blosc or deflate — so any nonzero mask means "the
        one compressor was skipped".)
        """
        if level.compressor is None:
            return data
        return bytes(self._codec(level).encode(data))

    def _read_physical_chunk(self, level: _Level, level_idx: int,
                             cz: int, cy: int, cx: int) -> "Optional[np.ndarray]":
        """Decoded array for one *physical* chunk, or None if unallocated (sparse)."""
        try:
            path, offset, length, filter_mask = self._resolve(level_idx, cz, cy, cx)
        except KeyError:
            return None  # unallocated -> caller leaves the fill_value (0)
        raw = os.pread(self._get_fd(path), length, offset)
        if level.compressor is None or filter_mask:
            buf = raw  # uncompressed dataset, or a filter-skipped raw chunk
        else:
            buf = self._codec(level).decode(raw)
        return np.frombuffer(buf, dtype=level.dtype).reshape(level.chunk_shape)

    def _assemble(self, level: _Level, level_idx: int, Lz: int, Ly: int, Lx: int) -> bytes:
        """Build one aggregated (logical) chunk by reading + placing the
        physical chunks that tile it; serve raw (zarr.json lists only ``bytes``).
        Also serves single chunks (factor 1) whose stored codec v3 cannot name.

        The aggregated chunk is exactly ``factor`` physical chunks per axis, so
        it tiles cleanly. It is emitted at **full** chunk shape (physical ×
        factor) — including any part beyond the array edge, left as fill_value —
        because zarr clients decode a present chunk to the full chunk shape and
        trim it themselves. Physical chunks beyond the array simply don't exist
        (``_resolve`` -> KeyError -> ``None`` -> stay fill). Each physical chunk is
        resolved independently, which also makes VDS-subfile boundaries a
        non-issue (a block may span two subfiles).
        """
        pz, py, px = level.chunk_shape
        fz, fy, fx = level.factor
        gz, gy, gx = level.shape
        if min(Lz, Ly, Lx) < 0 or Lz * pz * fz >= gz or Ly * py * fy >= gy or Lx * px * fx >= gx:
            raise KeyError(f"{level_idx}/c/{Lz}/{Ly}/{Lx}")
        block = np.zeros((pz * fz, py * fy, px * fx), dtype=level.dtype)
        base_z, base_y, base_x = Lz * fz, Ly * fy, Lx * fx  # first physical chunk index

        for i in range(fz):
            for j in range(fy):
                for k in range(fx):
                    arr = self._read_physical_chunk(
                        level, level_idx, base_z + i, base_y + j, base_x + k
                    )
                    if arr is None:
                        continue  # unallocated / beyond array -> leave fill (0)
                    block[i * pz:(i + 1) * pz, j * py:(j + 1) * py, k * px:(k + 1) * px] = arr
        return block.tobytes()

    @staticmethod
    def _compression_label(compressor: Optional[dict]) -> str:
        """Human-readable codec summary for the status UI ('none', 'blosc/zstd', 'zlib')."""
        if not compressor:
            return "none"
        cid = compressor.get("id", "?")
        if cid == "blosc":
            return f"blosc/{compressor.get('cname', '?')}"
        return cid

    def level_summary(self) -> list[dict]:
        """Per-level shape, chunk layout, dtype and compression — for the status UI.

        ``physical_chunks`` is the stored HDF5 chunk shape; ``served_chunks`` is
        what the client sees (physical x aggregation factor). ``compression`` is
        the *stored* codec — note that when aggregation is on (factor != 1,1,1)
        the served chunks are re-assembled raw, so the served zarr.json lists no
        compressor even though the stored chunks use this one.
        """
        out = []
        for idx, lvl in enumerate(self._levels):
            out.append({
                "level": idx,
                "ds_key": lvl.ds_key,
                "shape": list(lvl.shape) if lvl.shape else None,
                "physical_chunks": list(lvl.chunk_shape),
                "served_chunks": [c * f for c, f in zip(lvl.chunk_shape, lvl.factor)],
                "factor": list(lvl.factor),
                "dtype": np.dtype(lvl.dtype).str if lvl.dtype is not None else None,
                "compression": self._compression_label(lvl.compressor),
                "servable": True,
            })
        # Non-servable (contiguous) candidate levels, so the UI can
        # show them greyed-out with a reason instead of silently omitting them.
        for sk in self._skipped:
            out.append({
                "level": None,
                "ds_key": sk["ds_key"],
                "shape": sk["shape"],
                "physical_chunks": sk["physical_chunks"],
                "served_chunks": None,
                "factor": None,
                "dtype": None,
                "compression": None,
                "servable": False,
                "reason": sk["reason"],
            })
        return out

    def info(self) -> dict:
        """Whole-file summary for the status UI: the pyramid base data path,
        dtype, level-0 voxel size (µm), number of served levels.

        ``data_path`` is the *base* dataset the pyramid was discovered from
        (e.g. 'exchange/data'), not always the served level-0 key — those differ if
        the base is contiguous (skipped) and a coarser sibling becomes level 0.
        """
        lvl0 = self._levels[0] if self._levels else None
        return {
            "data_path": self._base_data_path,
            "dtype": np.dtype(lvl0.dtype).str if lvl0 and lvl0.dtype is not None else None,
            "pixel_size_um": self.pixel_um,
            "n_levels": len(self._levels),
        }

    def close(self) -> None:
        self._closed.set()  # stops a running index prefetch
        with self._fd_lock:
            for fd in self._fds.values():
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._fds.clear()
