"""Generate Kerchunk Parquet sidecars for HDF5 CT reconstruction pyramids.

A sidecar is a small Parquet file that maps HDF5 byte offsets to Zarr chunk keys,
plus OME-NGFF multiscales metadata.  No data is copied.

Naming conventions understood for pyramid level detection:
  *_recon.h5             -> factor 1  (full resolution, level 0)
  *_downscale_02.h5      -> factor 2  (level 1), may live in a sub-directory
  *_downscale_04.h5      -> factor 4  (level 2)
  ...

Data path and pixel size detection are driven by hdf5_zarr_serve/defaults.yaml
(or a user-supplied override config).  Pass --config to point at a custom file.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
from typing import Optional

import h5py
import kerchunk.hdf
import pandas as pd

from .config import load_config


# Reserved (non-zarr) sidecar key holding the source-file staleness manifest:
# a JSON list of {"path", "size", "mtime_ns"} recorded at generation time.
# Zarr clients never request it; the server validates it on /open.
SOURCES_KEY = ".zsources"


class StaleSidecarError(Exception):
    """The sidecar's source HDF5 files changed since it was generated."""


def validate_sources(manifest_json: str | bytes, sidecar_dir: str) -> None:
    """Check the .zsources manifest against the files on disk.

    Byte offsets in a sidecar are only valid for the exact file contents they
    were scanned from — a rewritten or truncated HDF5 silently serves garbage.
    Raises StaleSidecarError listing every missing/changed source file.
    """
    problems: list[str] = []
    for entry in json.loads(manifest_json):
        path = entry["path"]
        if not os.path.isabs(path):
            path = os.path.normpath(os.path.join(sidecar_dir, path))
        try:
            st = os.stat(path)
        except FileNotFoundError:
            problems.append(f"{path}: missing")
            continue
        if st.st_size != entry["size"]:
            problems.append(f"{path}: size changed ({entry['size']} -> {st.st_size} bytes)")
        elif st.st_mtime_ns != entry["mtime_ns"]:
            problems.append(f"{path}: modified since sidecar generation")
    if problems:
        raise StaleSidecarError(
            "Sidecar is stale — source HDF5 files changed since it was generated. "
            "Regenerate it (hdf5-zarr-sidecar ... --force):\n  " + "\n  ".join(problems)
        )


# Unit conversion factors to metres
_UNIT_TO_M: dict[str, float] = {
    "m": 1.0, "metre": 1.0, "meter": 1.0, "metres": 1.0, "meters": 1.0,
    "cm": 1e-2, "centimetre": 1e-2, "centimeter": 1e-2,
    "mm": 1e-3, "millimetre": 1e-3, "millimeter": 1e-3,
    "um": 1e-6, "µm": 1e-6, "micrometer": 1e-6, "micrometre": 1e-6,
    "nm": 1e-9, "nanometer": 1e-9, "nanometre": 1e-9,
}


def find_data_path(h5_path: str, data_paths: Optional[list[str]] = None) -> str:
    """Return the HDF5 path of the main 3-D volume dataset.

    Tries paths from *data_paths* (or the config default list) in order, then
    falls back to the largest 3-D dataset found by walking the file.
    Raises ValueError if nothing is found.
    """
    if data_paths is None:
        data_paths = load_config()["sidecar"]["data_paths"]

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
        "Add the correct path to the [sidecar.data_paths] list in your config, "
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
        sources = load_config()["sidecar"]["pixel_size_sources"]

    with h5py.File(h5_path, "r") as f:
        for src in sources:
            hdf5_path = src["hdf5_path"]
            attribute = src.get("attribute")
            unit = src.get("unit", "m").lower()
            scale = _UNIT_TO_M.get(unit)
            if scale is None:
                print(f"[sidecar] unknown unit {unit!r} in config source, skipping", flush=True)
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
    pixel_size = read_pixel_size(h5_path, config["sidecar"]["pixel_size_sources"])
    if pixel_size is not None:
        print(f"[sidecar] auto-detected pixel_size: {pixel_size:.4e} m")
    return pixel_size


def discover_pyramid(scan_dir: str) -> list[tuple[int, str]]:
    """Find all HDF5 files forming a multi-scale pyramid.

    Searches scan_dir and one level of sub-directories.  Recognises:
      - *_recon.h5         (full resolution, factor 1)
      - *_downscale_NN.h5  (downscaled, factor NN)

    Returns a list of (factor, absolute_path) sorted by factor ascending.
    """
    scan_dir = os.path.abspath(scan_dir)
    h5_files = glob.glob(os.path.join(scan_dir, "*.h5"))
    h5_files += glob.glob(os.path.join(scan_dir, "*", "*.h5"))

    levels: list[tuple[int, str]] = []
    for path in h5_files:
        fname = os.path.basename(path)
        m = re.search(r"_downscale_(\d+)\.h5$", fname)
        if m:
            levels.append((int(m.group(1)), os.path.abspath(path)))
        elif fname.endswith("_recon.h5"):
            levels.append((1, os.path.abspath(path)))

    return sorted(levels, key=lambda x: x[0])


def _kerchunk_refs(h5_path: str) -> dict:
    with open(h5_path, "rb") as f:
        return kerchunk.hdf.SingleHdf5ToZarr(f, h5_path).translate()["refs"]


def _extract_level_refs(refs: dict, data_path: str, level_idx: int) -> dict:
    """Remap refs for data_path into the '{level_idx}/' namespace."""
    out = {}
    array_prefix = data_path + "/"
    zarray_key = data_path + "/.zarray"
    prefix = f"{level_idx}/"
    for key, val in refs.items():
        if key == zarray_key:
            out[prefix + ".zarray"] = val
        elif key.startswith(array_prefix):
            out[prefix + key[len(array_prefix):]] = val
    return out


def make_sidecar(
    files: list[str],
    output_path: str,
    pixel_size_m: float,
    data_path: Optional[str] = None,
    config: Optional[dict] = None,
) -> None:
    """Build a multi-scale Kerchunk Parquet sidecar.

    Parameters
    ----------
    files:
        HDF5 files in the pyramid.  Classified by filename pattern.
    output_path:
        Destination .zr.parquet path.
    pixel_size_m:
        Isotropic voxel size in metres.
    data_path:
        HDF5 internal path to the volume dataset.  Auto-detected if None.
    config:
        Pre-loaded config dict.  Loaded from defaults + CWD if None.
    """
    if config is None:
        config = load_config()

    levels: list[tuple[int, str]] = []
    for fpath in files:
        fname = os.path.basename(fpath)
        m = re.search(r"_downscale_(\d+)\.h5$", fname)
        if m:
            levels.append((int(m.group(1)), os.path.abspath(fpath)))
        elif fname.endswith("_recon.h5"):
            levels.append((1, os.path.abspath(fpath)))
        else:
            raise ValueError(
                f"Cannot determine pyramid factor from filename: {fname}\n"
                "Expected *_recon.h5 or *_downscale_NN.h5"
            )
    levels.sort(key=lambda x: x[0])
    print(f"[sidecar] pyramid: {[(f, os.path.basename(p)) for f, p in levels]}")

    if data_path is None:
        data_path = find_data_path(levels[0][1], config["sidecar"]["data_paths"])
        print(f"[sidecar] auto-detected data_path: {data_path}")

    combined_refs: dict = {".zgroup": json.dumps({"zarr_format": 2})}
    datasets = []
    pixel_um = pixel_size_m * 1e6

    for level_idx, (factor, h5_path) in enumerate(levels):
        print(f"  level {level_idx} (x{factor}): {os.path.basename(h5_path)}")
        refs = _kerchunk_refs(h5_path)
        level_refs = _extract_level_refs(refs, data_path, level_idx)
        combined_refs.update(level_refs)
        scale = pixel_um * factor
        datasets.append(
            {
                "path": str(level_idx),
                "coordinateTransformations": [
                    {"type": "scale", "scale": [scale, scale, scale]},
                ],
            }
        )

    combined_refs[".zattrs"] = json.dumps(
        {
            "multiscales": [
                {
                    "version": "0.4",
                    "axes": [
                        {"name": "z", "type": "space", "unit": "micrometer"},
                        {"name": "y", "type": "space", "unit": "micrometer"},
                        {"name": "x", "type": "space", "unit": "micrometer"},
                    ],
                    "datasets": datasets,
                }
            ]
        }
    )

    _write_refs_parquet(combined_refs, output_path, source_files=[p for _, p in levels])
    print(f"[sidecar] wrote {output_path} ({len(levels)} levels)")


# ── Recon / VDS mode ─────────────────────────────────────────────────────────
# The reconstruction pipeline emits a single VDS entry point (recon.h5) whose
# datasets (exchange/data, exchange/data_02, …) are virtual, backed by chunked
# subfiles. kerchunk can't scan a VDS wrapper (it presents chunks=None), so we
# descend to the physical leaf subfiles and stitch their chunk refs into the
# global grid. This is the input the reconblazer workflow produces.

_BLOSC_CNAMES = ["blosclz", "lz4", "lz4hc", "snappy", "zlib", "zstd"]


def _hdf5_compressor(ds) -> Optional[dict]:
    """numcodecs-compatible compressor dict from an h5py dataset's filter pipeline."""
    props = ds.id.get_create_plist()
    for i in range(props.get_nfilters()):
        fid, _flags, cd_values, _name = props.get_filter(i)
        if fid == 32001:  # Blosc
            clevel = cd_values[4] if len(cd_values) > 4 else 1
            shuffle = cd_values[5] if len(cd_values) > 5 else 1
            cname_i = cd_values[6] if len(cd_values) > 6 else 1
            cname = _BLOSC_CNAMES[cname_i] if cname_i < len(_BLOSC_CNAMES) else "lz4"
            return {"id": "blosc", "cname": cname, "clevel": int(clevel), "shuffle": int(shuffle), "blocksize": 0}
        if fid == 1:
            level = cd_values[0] if cd_values else 4
            return {"id": "zlib", "level": int(level)}
    return None


def _downscale_factor_from_key(key: str) -> int:
    """Factor from a dataset key like 'exchange/data_02' → 2 (0 if none)."""
    m = re.search(r"_(\d+)$", key)
    return int(m.group(1)) if m else 0


def _physical_sources(file_path: str, ds_key: str, z_offset: int = 0) -> list:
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
        out.extend(_physical_sources(child_path, child_dset, z_offset + zs))
    return out


def _h5_chunk_refs(fpath: str, dset_name: str, compressor: Optional[dict] = None) -> dict:
    """Enumerate a chunked dataset's stored chunks via h5py's B-tree walk.

    {(cz, cy, cx): [abs_path, byte_offset, nbytes]}. Uses chunk_iter (µs/chunk)
    rather than a full kerchunk translate (ms/chunk). Chunk bytes are served
    verbatim, so they must match the codec advertised in .zarray — with one
    exception handled here: HDF5 compression filters can be optional, storing
    an incompressible chunk raw with a nonzero per-chunk filter_mask. Zarr has
    no per-chunk codec, so such chunks are re-encoded with `compressor` at
    generation time and returned as inline bytes instead of a file ref.
    """
    abspath = os.path.abspath(fpath)
    refs: dict = {}
    masked: list = []
    with h5py.File(fpath, "r") as f:
        ds = f[dset_name]
        cz, cy, cx = ds.chunks

        def _cb(info):
            o = info.chunk_offset
            coord = (o[0] // cz, o[1] // cy, o[2] // cx)
            if info.filter_mask and compressor is not None:
                masked.append((coord, int(info.byte_offset), int(info.size)))
            else:
                refs[coord] = [abspath, int(info.byte_offset), int(info.size)]

        ds.id.chunk_iter(_cb)

        if masked:
            import numcodecs
            codec = numcodecs.get_codec(compressor)
            with open(fpath, "rb") as rawf:
                for coord, offset, size in masked:
                    rawf.seek(offset)
                    refs[coord] = bytes(codec.encode(rawf.read(size)))
            print(
                f"[sidecar] {os.path.basename(fpath)}:{dset_name}: normalized "
                f"{len(masked)} filter-skipped chunk(s) (re-encoded inline)"
            )
    return refs


def _scan_vds_level(recon_file: str, ds_key: str, level_idx: int) -> dict:
    """Stitch one pyramid level's chunk refs from its physical leaf subfiles.

    Handles any VDS nesting depth (full-res scatter subfiles, scattered factor-2
    slabs, single-file higher factors — N=1 is just one source at z_start=0).
    """
    import numpy as np

    with h5py.File(recon_file, "r") as hf:
        global_shape = list(hf[ds_key].shape)

    sources = sorted(_physical_sources(recon_file, ds_key), key=lambda x: x[0])
    z0, fpath0, dset0 = sources[0]
    with h5py.File(fpath0, "r") as hf:
        ds = hf[dset0]
        chunk_z, chunk_y, chunk_x = ds.chunks
        dtype = ds.dtype
        compressor = _hdf5_compressor(ds)

    zarray = {
        "zarr_format": 2,
        "shape": global_shape,
        "chunks": [chunk_z, chunk_y, chunk_x],
        "dtype": np.dtype(dtype).str,
        "compressor": compressor,
        "fill_value": 0,
        "order": "C",
        "filters": None,
    }
    out: dict = {f"{level_idx}/.zarray": json.dumps(zarray)}
    n_refs = 0
    for z_start, fpath, dset_name in sources:
        z_chunk_offset = z_start // chunk_z
        for (cz, cy, cx), ref in _h5_chunk_refs(fpath, dset_name, compressor).items():
            out[f"{level_idx}/{cz + z_chunk_offset}.{cy}.{cx}"] = ref
            n_refs += 1
    print(f"[sidecar] level {level_idx}: {len(sources)} subfile(s) shape={global_shape} → {n_refs} refs")
    return out


def make_sidecar_from_recon(
    output_path: str,
    recon_file: str,
    pixel_size_m: float,
    data_path: str = "exchange/data",
) -> None:
    """Build a sidecar from a reconstruction VDS entry point (recon.h5).

    Level 0 is ``data_path``; downscale levels are auto-discovered from sibling
    virtual datasets named ``<data_path>_NN`` (e.g. exchange/data_02, data_04).
    """
    combined_refs: dict = {".zgroup": json.dumps({"zarr_format": 2})}
    all_datasets: list[tuple[int, int]] = []  # (factor, level_idx)

    group_path = os.path.dirname(data_path)
    ds_base = os.path.basename(data_path)
    with h5py.File(recon_file, "r") as hf:
        group = hf[group_path]
        downscale_keys = sorted(
            [
                f"{group_path}/{k}"
                for k in group.keys()
                if k.startswith(ds_base + "_") and group[k].is_virtual
            ],
            key=_downscale_factor_from_key,
        )

    combined_refs.update(_scan_vds_level(recon_file, data_path, level_idx=0))
    all_datasets.append((1, 0))
    for level_offset, ds_key in enumerate(downscale_keys):
        level_idx = 1 + level_offset
        combined_refs.update(_scan_vds_level(recon_file, ds_key, level_idx))
        all_datasets.append((_downscale_factor_from_key(ds_key), level_idx))

    pixel_um = pixel_size_m * 1e6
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
                        "path": str(level_idx),
                        "coordinateTransformations": [
                            {"type": "scale", "scale": [pixel_um * factor] * 3},
                        ],
                    }
                    for factor, level_idx in all_datasets
                ],
            }
        ]
    }
    # Copy embedded OME-NGFF display metadata (channel window) when present,
    # so viewers open sidecar-served data with the same contrast as lazy mode.
    with h5py.File(recon_file, "r") as hf:
        raw_omero = hf.attrs.get("omero")
    if raw_omero is not None:
        if isinstance(raw_omero, bytes):
            raw_omero = raw_omero.decode("utf-8")
        try:
            zattrs["omero"] = json.loads(raw_omero)
        except (TypeError, ValueError):
            print("[sidecar] WARNING: malformed 'omero' root attribute — skipped", flush=True)
    combined_refs[".zattrs"] = json.dumps(zattrs)
    _write_refs_parquet(combined_refs, output_path)


def _write_refs_parquet(refs: dict, output_path: str, source_files: Optional[list[str]] = None) -> None:
    """Write a {zarr_key -> ref} mapping to a .zr.parquet sidecar.

    A ref is either a str (inline metadata like .zgroup/.zattrs/.zarray) or a
    [path, offset, length] list (a chunk stored in an HDF5 file).

    Also records a SOURCES_KEY manifest (size + mtime of every source HDF5) so
    the server can detect a stale sidecar at /open instead of serving garbage.
    Sources are the files the refs point into, plus *source_files* — needed
    because kerchunk inlines small chunks, leaving no file refs to derive from.
    """
    source_paths = {val[0] for val in refs.values() if isinstance(val, list)}
    source_paths.update(os.path.abspath(p) for p in (source_files or []))
    manifest = []
    for p in sorted(source_paths):
        st = os.stat(p)
        manifest.append({"path": p, "size": st.st_size, "mtime_ns": st.st_mtime_ns})
    refs = {**refs, SOURCES_KEY: json.dumps(manifest)}

    rows = []
    for key, val in refs.items():
        if isinstance(val, list):
            rows.append({"key": key, "path": val[0], "offset": int(val[1]), "length": int(val[2]), "raw": None})
        else:
            # raw column is uniformly bytes (a str/bytes mix breaks pyarrow type
            # inference): inline metadata is utf-8 text, and filter-mask-normalized
            # chunks are already bytes. ParquetMapper serves bytes verbatim.
            raw = val if isinstance(val, bytes) else str(val).encode("utf-8")
            rows.append({"key": key, "path": None, "offset": None, "length": None, "raw": raw})

    df = pd.DataFrame(rows, columns=["key", "path", "offset", "length", "raw"])
    df["path"] = df["path"].astype("category")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    df.to_parquet(output_path, engine="pyarrow", compression="zstd", index=False)
    size_mb = os.path.getsize(output_path) / 1024**2
    print(f"[sidecar] {output_path} ({size_mb:.1f} MB, {len(rows)} refs)")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Generate a multi-scale Kerchunk Parquet sidecar for an HDF5 CT pyramid.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--scan_dir",
        metavar="DIR",
        help="Scan directory to auto-discover pyramid HDF5 files.",
    )
    mode.add_argument(
        "--files",
        nargs="+",
        metavar="H5",
        help="Explicit list of HDF5 files (*_recon.h5 and *_downscale_NN.h5).",
    )
    mode.add_argument(
        "--recon_file",
        metavar="H5",
        help="Reconstruction VDS entry point (recon.h5): level 0 is --data_path "
             "and downscale levels are auto-discovered from <data_path>_NN virtual "
             "datasets. Use this for the reconblazer pipeline's output.",
    )

    p.add_argument("output_path", help="Output sidecar path (.zr.parquet).")
    p.add_argument(
        "--pixel_size",
        type=float,
        default=None,
        help="Isotropic voxel size in metres (e.g. 5.5e-5). "
             "Auto-read from HDF5 file via config sources if omitted.",
    )
    p.add_argument(
        "--data_path",
        default=None,
        help="HDF5 internal path to the volume dataset (e.g. exchange/data). "
             "Auto-detected from config list if omitted.",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing sidecar.",
    )
    p.add_argument(
        "--config",
        default=None,
        metavar="FILE",
        help="Path to a YAML config override file. "
             "Defaults are searched for in the current directory.",
    )
    args = p.parse_args()

    config = load_config(args.config)

    if os.path.exists(args.output_path) and not args.force:
        p.error(
            f"Sidecar already exists: {args.output_path}\n"
            "Use --force to regenerate."
        )

    if args.scan_dir:
        levels = discover_pyramid(args.scan_dir)
        if not levels:
            p.error(f"No HDF5 pyramid files found in: {args.scan_dir}")
        files = [path for _, path in levels]
        print(f"[sidecar] discovered {len(files)} files in {args.scan_dir}")
    else:
        files = args.files  # None in --recon_file mode

    # Pixel size: --pixel_size wins, else auto-read from the source HDF5 file.
    source_h5 = args.recon_file or files[0]
    pixel_size = resolve_pixel_size(source_h5, args.pixel_size, config)
    if pixel_size is None:
        p.error(
            "Could not read pixel_size from the HDF5 file.\n"
            "Pass --pixel_size explicitly, or add the correct source to "
            "sidecar.pixel_size_sources in your config file."
        )

    if args.recon_file:
        make_sidecar_from_recon(
            output_path=args.output_path,
            recon_file=args.recon_file,
            pixel_size_m=pixel_size,
            data_path=args.data_path or "exchange/data",
        )
    else:
        make_sidecar(
            files=files,
            output_path=args.output_path,
            pixel_size_m=pixel_size,
            data_path=args.data_path,
            config=config,
        )


if __name__ == "__main__":
    main()
