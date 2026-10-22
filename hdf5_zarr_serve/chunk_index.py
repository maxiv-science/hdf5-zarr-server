"""Whole-dataset HDF5 chunk index: one pass over the B-tree, O(1) lookups after.

Why this exists
---------------
``DatasetID.get_chunk_info_by_coord`` (H5Dget_chunk_info_by_coord) does not
search the chunk B-tree — it *iterates* the chunk index in storage order until
it reaches the requested coordinate. Each probe is therefore O(n_chunks), not
O(log n). Measured on local disk (HDF5 2.0, v1 B-tree, tiny chunks), probing
the last chunk:

    n_chunks   by_coord(last)   by_coord(first)   chunk_iter(all)
    1,000      0.04 ms          0.00 ms           0.3 ms
    10,648     0.72 ms          0.01 ms           3.3 ms
    103,823    4.40 ms          0.01 ms           31.4 ms

Locally that hides in the OS page cache. On a cold large file every index node
visited is a real read: over a WebDAV mount (~150 ms per read) the *first*
random probe on a 101k-chunk subfile took 522 s and pulled ~170 MB of index
nodes; on GPFS it is what made 32³-chunked volumes look "unservable". Later
probes are fast only because HDF5's metadata cache then holds the nodes.

``chunk_iter`` (H5Dchunk_iter) walks the same index exactly once and reports
every allocated chunk, so building the whole table costs about what one bad
probe costs — after that every lookup is a numpy index, with no HDF5 call and
no lock, so concurrent chunk requests really run in parallel.

Built indexes are cached on disk keyed by (path, dataset, size, mtime), so a
file is walked once per change rather than once per server session.
``HDF5_ZARR_INDEX_CACHE`` sets the directory (``off`` disables caching).

Builds run in a small process pool (``HDF5_ZARR_INDEX_WORKERS``, default 4;
0 builds in-process). Separate processes matter: h5py holds one global lock
for the whole of a ``chunk_iter`` call, so in-process walks serialise against
each other *and* against every other h5py call in the server, while separate
processes walk different subfiles concurrently — which is what you want when
each walk is latency-bound on a network filesystem.
"""

from __future__ import annotations

import hashlib
import multiprocessing
import os
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor
from typing import Optional

import h5py
import numpy as np

# Bump when the on-disk layout changes so stale cache files are ignored.
_CACHE_VERSION = "1"


class ChunkIndex:
    """Byte offset / stored size / filter mask of every chunk of one dataset,
    as dense arrays over the chunk grid. ``offsets == -1`` marks an
    unallocated chunk (the zarr client then uses fill_value)."""

    __slots__ = ("grid", "offsets", "sizes", "masks")

    def __init__(self, offsets: np.ndarray, sizes: np.ndarray, masks: np.ndarray):
        self.grid = tuple(offsets.shape)
        self.offsets = offsets  # int64, -1 = unallocated
        self.sizes = sizes      # uint32 stored (possibly compressed) bytes
        self.masks = masks      # uint32 HDF5 per-chunk filter mask

    @property
    def n_allocated(self) -> int:
        return int(np.count_nonzero(self.offsets >= 0))

    def lookup(self, iz: int, iy: int, ix: int) -> Optional[tuple[int, int, int]]:
        """(byte_offset, size, filter_mask) for chunk grid coord, or None."""
        gz, gy, gx = self.grid
        if not (0 <= iz < gz and 0 <= iy < gy and 0 <= ix < gx):
            return None
        off = int(self.offsets[iz, iy, ix])
        if off < 0:
            return None
        return off, int(self.sizes[iz, iy, ix]), int(self.masks[iz, iy, ix])


def build(path: str, dset: str) -> ChunkIndex:
    """Walk the dataset's chunk index once with ``chunk_iter``.

    Raises NotImplementedError when the installed h5py/HDF5 has no
    ``chunk_iter`` (needs HDF5 >= 1.12.3) so the caller can fall back to
    per-chunk probes.
    """
    with h5py.File(path, "r") as f:
        ds = f[dset]
        if ds.chunks is None:
            raise ValueError(f"{dset} in {path} is not chunked")
        if not hasattr(ds.id, "chunk_iter"):
            raise NotImplementedError("h5py/HDF5 without chunk_iter")
        chunks = ds.chunks
        grid = tuple(-(-s // c) for s, c in zip(ds.shape, chunks))
        coords: list[tuple] = []
        offs: list[int] = []
        sizes: list[int] = []
        masks: list[int] = []

        def _visit(info) -> None:
            coords.append(info.chunk_offset)
            offs.append(info.byte_offset)
            sizes.append(info.size)
            masks.append(info.filter_mask)

        try:
            ds.id.chunk_iter(_visit)
        except (AttributeError, NotImplementedError) as exc:
            raise NotImplementedError(str(exc)) from exc

    offsets = np.full(grid, -1, dtype=np.int64)
    size_arr = np.zeros(grid, dtype=np.uint32)
    mask_arr = np.zeros(grid, dtype=np.uint32)
    if coords:
        idx = tuple((np.asarray(coords, dtype=np.int64) // np.asarray(chunks)).T)
        offsets[idx] = offs
        size_arr[idx] = sizes
        mask_arr[idx] = masks
    return ChunkIndex(offsets, size_arr, mask_arr)


# ── on-disk cache ────────────────────────────────────────────────────────────

def cache_dir() -> Optional[str]:
    """Directory for cached indexes, or None if caching is disabled."""
    env = os.environ.get("HDF5_ZARR_INDEX_CACHE", "").strip()
    if env.lower() in ("off", "0", "none", "false"):
        return None
    if env:
        return os.path.expanduser(env)
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "hdf5-zarr-serve", "chunk-index")


def _cache_path(path: str, dset: str) -> Optional[str]:
    d = cache_dir()
    if d is None:
        return None
    st = os.stat(path)
    key = f"{_CACHE_VERSION}\0{os.path.abspath(path)}\0{dset}\0{st.st_size}\0{st.st_mtime_ns}"
    return os.path.join(d, hashlib.sha256(key.encode()).hexdigest()[:32] + ".npz")


def _load_cached(cpath: str) -> Optional[ChunkIndex]:
    try:
        with np.load(cpath, allow_pickle=False) as z:
            return ChunkIndex(z["offsets"], z["sizes"], z["masks"])
    except FileNotFoundError:
        return None
    except Exception as exc:  # corrupt / truncated — rebuild
        print(f"[index] ignoring unreadable cache {cpath}: {exc}", flush=True)
        return None


def _save_cached(cpath: str, index: ChunkIndex) -> None:
    """Atomic write (tmp + rename); a failure only costs a rebuild next time."""
    try:
        os.makedirs(os.path.dirname(cpath), exist_ok=True)
        tmp = f"{cpath}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
        np.savez(tmp, offsets=index.offsets, sizes=index.sizes, masks=index.masks)
        os.replace(tmp, cpath)
    except OSError as exc:
        print(f"[index] could not write cache {cpath}: {exc}", flush=True)


def load_or_build(path: str, dset: str) -> tuple[ChunkIndex, float, bool]:
    """(index, seconds, from_cache). Module-level so a process pool can run it."""
    t0 = time.perf_counter()
    cpath = _cache_path(path, dset)
    if cpath is not None:
        cached = _load_cached(cpath)
        if cached is not None:
            return cached, time.perf_counter() - t0, True
    index = build(path, dset)
    if cpath is not None:
        _save_cached(cpath, index)
    return index, time.perf_counter() - t0, False


# ── build scheduling ─────────────────────────────────────────────────────────

_pool: Optional[ProcessPoolExecutor] = None
_pool_lock = threading.Lock()
_ORPHAN_POLL_S = 2.0


def _init_worker(parent_pid: int) -> None:
    """Pool-worker initializer: exit as soon as the server process is gone.

    A worker never notices on its own when the server dies without a clean
    shutdown (killed, crashed, terminal closed). Each worker holds both ends of
    the job-queue pipe, so it waits for the next job forever even when idle;
    if busy, it finishes a remote index walk (minutes over WebDAV) first. A
    daemon thread polling getppid() catches both cases. It gets the GIL
    between chunk_iter callbacks, and os._exit skips cleanup, which is fine
    because cache writes are atomic (tmp + rename).
    """
    def _watch() -> None:
        while True:
            time.sleep(_ORPHAN_POLL_S)
            if os.getppid() != parent_pid:
                os._exit(0)

    threading.Thread(target=_watch, name="orphan-watch", daemon=True).start()
# In-process builds share h5py with request threads; keep them one at a time.
_inline_lock = threading.Lock()


def _workers() -> int:
    try:
        return max(0, int(os.environ.get("HDF5_ZARR_INDEX_WORKERS", "4")))
    except ValueError:
        return 4


def _get_pool() -> Optional[ProcessPoolExecutor]:
    global _pool
    n = _workers()
    if n == 0:
        return None
    with _pool_lock:
        if _pool is None:
            # spawn, not fork: the server process holds open HDF5 handles and
            # threads, neither of which survive a fork safely.
            _pool = ProcessPoolExecutor(
                n, mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_worker, initargs=(os.getpid(),),
            )
        return _pool


def submit(path: str, dset: str) -> Future:
    """Start building (or loading) the index for one dataset; returns a Future
    resolving to ``(ChunkIndex, seconds, from_cache)``."""
    pool = _get_pool()
    if pool is not None:
        return pool.submit(load_or_build, path, dset)
    fut: Future = Future()
    try:
        with _inline_lock:
            fut.set_result(load_or_build(path, dset))
    except BaseException as exc:  # surfaced via fut.result()
        fut.set_exception(exc)
    return fut


def shutdown() -> None:
    """Stop the worker pool (server shutdown).

    ``shutdown(cancel_futures=True)`` only drops *queued* builds; a worker
    already inside a remote ``chunk_iter`` would run to completion (minutes
    over WebDAV) after the server is gone, so terminate the workers too.
    """
    global _pool
    with _pool_lock:
        if _pool is None:
            return
        procs = list(getattr(_pool, "_processes", {}).values())  # no public API pre-3.14
        _pool.shutdown(wait=False, cancel_futures=True)
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass
        _pool = None
