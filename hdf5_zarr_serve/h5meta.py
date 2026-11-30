"""Shared HDF5 introspection helpers for serving HDF5 as OME-Zarr.

Dataset discovery, pixel-size resolution, HDF5-filter -> numcodecs mapping, and
virtual-dataset (VDS) resolution to physical chunked subfiles.
"""

from __future__ import annotations

import math
import os
import re
from typing import Optional

import h5py

from .config import load_config

# Unit conversion factors to metres
_UNIT_TO_M: dict[str, float] = {
    "m": 1.0, "metre": 1.0, "meter": 1.0, "metres": 1.0, "meters": 1.0,
    "cm": 1e-2, "centimetre": 1e-2, "centimeter": 1e-2,
    "mm": 1e-3, "millimetre": 1e-3, "millimeter": 1e-3,
    "um": 1e-6, "µm": 1e-6, "micrometer": 1e-6, "micrometre": 1e-6,
    "nm": 1e-9, "nanometer": 1e-9, "nanometre": 1e-9,
}


# Hard ceiling on an aggregated (logical) chunk, regardless of the requested target.
MAX_SERVED_CHUNK_BYTES = 512 * 1024 * 1024  # 512 MB


def chunk_factor_for_target(
    physical_shape: tuple[int, ...], itemsize: int, target_bytes: int
) -> tuple[int, int, int]:
    """Per-axis integer aggregation factor to reach ~target_bytes per served chunk.

    Data stored in small chunks forces thousands of tiny HTTP requests.
    Grouping N^3 physical chunks into one served ("logical") chunk amortizes the
    per-request latency.

    Returns (1,1,1) - the no-op, verbatim-serving case — when aggregation is
    disabled (``target_bytes <= 0``) or the physical chunk already meets the
    target. Otherwise a *uniform* cube-root factor, so the logical grid is the
    physical grid coarsened by that factor (aggregated chunk = integer x
    physical chunk, which keeps assembly aligned). Anisotropic physical chunks
    (e.g. thin slabs) would over-aggregate in-plane — not handled here.

    The effective target is clamped to ``MAX_SERVED_CHUNK_BYTES`` and the factor
    is further shrunk (halving uniformly) until the aggregated chunk fits that
    ceiling, so a caller passing an absurd target can never make the server
    allocate an unbounded block per request.
    """
    if target_bytes <= 0:
        return (1, 1, 1)
    target_bytes = min(target_bytes, MAX_SERVED_CHUNK_BYTES)
    phys_bytes = itemsize
    for s in physical_shape:
        phys_bytes *= int(s)
    if phys_bytes <= 0 or phys_bytes >= target_bytes:
        return (1, 1, 1)
    f = max(1, round((target_bytes / phys_bytes) ** (1.0 / 3.0)))
    # Guarantee the aggregated chunk fits the ceiling even after rounding up.
    while f > 1 and phys_bytes * f ** 3 > MAX_SERVED_CHUNK_BYTES:
        f //= 2
    return (f, f, f)


def find_data_path(h5_path: str, data_paths: Optional[list[str]] = None) -> str:
    """Return the HDF5 path of the main 3-D volume dataset.

    Tries paths from *data_paths* (or the config default list) in order, then
    falls back to the largest 3-D dataset found by walking the file.
    Raises ValueError if nothing is found.
    """
    if data_paths is None:
        data_paths = load_config()["hdf5"]["data_paths"]

    with h5py.File(h5_path, "r") as f:
        for path in data_paths:
            try:
                obj = f[path]
                if isinstance(obj, h5py.Dataset) and obj.ndim == 3:
                    return path
            except KeyError:
                pass

        candidates: list[tuple[int, str]] = []

        def _visit(name: str, obj: h5py.HLObject) -> None:
            if isinstance(obj, h5py.Dataset) and obj.ndim == 3:
                candidates.append((obj.size, name))

        f.visititems(_visit)
        if candidates:
            return sorted(candidates)[-1][1]

    raise ValueError(
        f"No 3-D dataset found in {h5_path}.\n"
        "Add the correct path to the [hdf5.data_paths] list in your config, "
        "or pass --data_path explicitly."
    )


def read_pixel_size(
    h5_path: str,
    sources: Optional[list[dict]] = None,
) -> Optional[float]:
    """Try to read isotropic voxel size in metres from HDF5 file.

    Each source in *sources* (loaded from config if None) is tried in order:
      - If ``attribute`` is set, reads that attribute on the HDF5 object at
        ``hdf5_path``.
      - Otherwise, reads the scalar value of the dataset at ``hdf5_path``.
    The ``unit`` key converts the stored value to metres.

    Returns None if no source resolves to a finite, positive number.
    """
    if sources is None:
        sources = load_config()["hdf5"]["pixel_size_sources"]

    with h5py.File(h5_path, "r") as f:
        for src in sources:
            hdf5_path = src["hdf5_path"]
            attribute = src.get("attribute")
            unit = src.get("unit", "m").lower()
            scale = _UNIT_TO_M.get(unit)
            if scale is None:
                print(f"[h5meta] unknown unit {unit!r} in config source, skipping", flush=True)
                continue

            try:
                obj = f[hdf5_path]
            except KeyError:
                continue

            try:
                if attribute:
                    if attribute not in obj.attrs:
                        continue
                    raw = float(obj.attrs[attribute])
                else:
                    # Read scalar dataset value
                    if not isinstance(obj, h5py.Dataset):
                        continue
                    raw = float(obj[()])
            except (TypeError, ValueError):
                continue

            value = raw * scale
            if math.isfinite(value) and value > 0:
                return value

    return None


def resolve_pixel_size(
    h5_path: str,
    explicit: Optional[float] = None,
    config: Optional[dict] = None,
) -> Optional[float]:
    """Return *explicit* if given, else auto-read from *h5_path* via the config
    sources. None when neither yields a value."""
    if explicit is not None:
        return explicit
    if config is None:
        config = load_config()
    pixel_size = read_pixel_size(h5_path, config["hdf5"]["pixel_size_sources"])
    if pixel_size is not None:
        print(f"[h5meta] auto-detected pixel_size: {pixel_size:.4e} m")
    return pixel_size


def _attr_text(attrs, name: str) -> Optional[str]:
    """A string attribute (h5py hands back str or bytes), or None."""
    if name not in attrs:
        return None
    v = attrs[name]
    if isinstance(v, bytes):
        v = v.decode("utf-8", "replace")
    if not isinstance(v, str):
        return None
    return v.strip() or None


def _attr_pair(attrs, name: str) -> Optional[list[float]]:
    """A [low, high] attribute with low < high, both finite, or None."""
    if name not in attrs:
        return None
    try:
        lo, hi = (float(v) for v in attrs[name])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        return None
    return [lo, hi]


def _attr_color(attrs, name: str) -> Optional[str]:
    """A bare RRGGBB attribute, upper-cased, or None. omero takes exactly that —
    no leading '#', no colour names."""
    v = _attr_text(attrs, name)
    if v is None or not re.fullmatch(r"[0-9A-Fa-f]{6}", v):
        return None
    return v.upper()


def _rejected(attrs, parsed: dict) -> list[str]:
    """One line per root attribute that is present but was dropped as malformed."""
    out = []
    for k, v in parsed.items():
        if v is None and k in attrs:
            raw = attrs[k]
            raw = raw.tolist() if hasattr(raw, "tolist") else raw
            out.append(f"Ignored malformed attribute /@{k} = {raw!r}.")
    return out


def read_display_metadata(h5_path: str) -> tuple[dict, list[str]]:
    """Root-group attributes that enrich the served OME-NGFF metadata, and
    one line per attribute dropped as malformed.

    All optional - the layout multiscale-snake writes. A file without them
    (every file predating them, reconblazer's VDS masters) yields all-None and
    serves exactly as before:

      downscale_method   how the levels were reduced ('box', 'nearest', …)
      display_label      channel name
      display_color      RRGGBB
      display_window     [start, end] initial contrast, in STORED units
      display_range      [min, max] the window may span, in stored units

    A malformed value is dropped rather than failing the open — these only
    decorate a volume that is servable without them — and reported, which the
    mapper turns into warnings, so a writer learns why its colour or window did
    not appear.
    """
    with h5py.File(h5_path, "r") as f:
        a = f.attrs
        meta = {
            "downscale_method": _attr_text(a, "downscale_method"),
            "display_label": _attr_text(a, "display_label"),
            "display_color": _attr_color(a, "display_color"),
            "display_window": _attr_pair(a, "display_window"),
            "display_range": _attr_pair(a, "display_range"),
        }
        return meta, _rejected(a, meta)


_BLOSC_CNAMES = ["blosclz", "lz4", "lz4hc", "snappy", "zlib", "zstd"]

# HDF5 filter ids, for naming a pipeline that cannot be served
_FILTER_NAMES = {
    1: "deflate", 2: "shuffle", 3: "fletcher32", 4: "szip", 5: "nbit", 6: "scaleoffset",
    32000: "lzf", 32001: "blosc", 32004: "lz4", 32008: "bitshuffle", 32015: "zstd",
}


def hdf5_compressor(ds) -> Optional[dict]:
    """numcodecs config of a dataset's compression: None (uncompressed), blosc, or
    zlib (HDF5 DEFLATE stores zlib-format streams, not gzip-framed ones).

    Only those, alone, are understood. Any other pipeline raises ValueError: serving
    it as one of these would give the reader wrong values without an error. That
    includes h5py's common ``compression="gzip", shuffle=True``, which is the
    filters shuffle + deflate.
    """
    props = ds.id.get_create_plist()
    filters = [props.get_filter(i) for i in range(props.get_nfilters())]
    if not filters:
        return None
    if len(filters) == 1:
        fid, _flags, cd_values, _name = filters[0]
        if fid == 32001:  # Blosc
            clevel = cd_values[4] if len(cd_values) > 4 else 1
            shuffle = cd_values[5] if len(cd_values) > 5 else 1
            cname_i = cd_values[6] if len(cd_values) > 6 else 1
            cname = _BLOSC_CNAMES[cname_i] if cname_i < len(_BLOSC_CNAMES) else "lz4"
            return {"id": "blosc", "cname": cname, "clevel": int(clevel),
                    "shuffle": int(shuffle), "blocksize": 0}
        if fid == 1:
            level = cd_values[0] if cd_values else 4
            return {"id": "zlib", "level": int(level)}
    names = " + ".join(_FILTER_NAMES.get(f[0], f"filter {f[0]}") for f in filters)
    raise ValueError(
        f"unsupported HDF5 compression ({names}); only blosc or deflate on its own "
        "can be served"
    )


def downscale_factor_from_key(key: str) -> int:
    """Factor from a dataset key like 'exchange/data_02' -> 2 (0 if none)."""
    m = re.search(r"_(\d+)$", key)
    return int(m.group(1)) if m else 0


def first_physical_source(file_path: str, ds_key: str) -> tuple[int, str, str]:
    """Like ``physical_sources`` but follows only the first VDS mapping at each
    layer: one leaf, opening one file per nesting level instead of all of them.
    Enough to read the chunk shape / dtype / codec the subfiles share."""
    with h5py.File(file_path, "r") as hf:
        ds = hf[ds_key]
        if ds.chunks is not None or not ds.is_virtual:
            return (0, os.path.abspath(file_path), ds_key)
        vs = ds.virtual_sources()[0]
        child, child_dset = vs.file_name, vs.dset_name
    base = os.path.dirname(os.path.abspath(file_path))
    child_path = child if os.path.isabs(child) else os.path.normpath(os.path.join(base, child))
    return first_physical_source(child_path, child_dset)


def physical_sources(file_path: str, ds_key: str, z_offset: int = 0) -> list:
    """Recurse through (possibly nested) VDS to the physical chunked subfiles.

    Returns [(global_z_start, abs_path, dset_name), …], accumulating each VDS
    layer's z-start so chunk indices land in the global coordinate space.
    """
    with h5py.File(file_path, "r") as hf:
        ds = hf[ds_key]
        if ds.chunks is not None:  # physical leaf
            return [(z_offset, os.path.abspath(file_path), ds_key)]
        vsmaps = [
            (int(vs.vspace.get_select_bounds()[0][0]), vs.file_name, vs.dset_name)
            for vs in ds.virtual_sources()
        ]
    base = os.path.dirname(os.path.abspath(file_path))
    out = []
    for zs, child, child_dset in vsmaps:
        child_path = child if os.path.isabs(child) else os.path.normpath(os.path.join(base, child))
        out.extend(physical_sources(child_path, child_dset, z_offset + zs))
    return out
