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
    relative_paths: bool = False,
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
    relative_paths:
        Store HDF5 paths relative to the sidecar for portability.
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

    sidecar_dir = os.path.dirname(os.path.abspath(output_path))
    combined_refs: dict = {".zgroup": json.dumps({"zarr_format": 2})}
    datasets = []
    pixel_um = pixel_size_m * 1e6

    for level_idx, (factor, h5_path) in enumerate(levels):
        print(f"  level {level_idx} (x{factor}): {os.path.basename(h5_path)}")
        refs = _kerchunk_refs(h5_path)
        level_refs = _extract_level_refs(refs, data_path, level_idx)

        if relative_paths:
            rel = os.path.relpath(h5_path, sidecar_dir)
            level_refs = {
                k: ([rel, v[1], v[2]] if isinstance(v, list) and v[0] == h5_path else v)
                for k, v in level_refs.items()
            }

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

    rows = []
    for key, val in combined_refs.items():
        if isinstance(val, str):
            rows.append({"key": key, "path": None, "offset": None, "length": None, "raw": val})
        elif isinstance(val, list):
            path, offset, length = val[0], val[1], val[2]
            rows.append({"key": key, "path": path, "offset": int(offset), "length": int(length), "raw": None})
        else:
            rows.append({"key": key, "path": None, "offset": None, "length": None, "raw": str(val)})

    df = pd.DataFrame(rows, columns=["key", "path", "offset", "length", "raw"])
    df["path"] = df["path"].astype("category")
    df.to_parquet(output_path, engine="pyarrow", compression="zstd", index=False)

    size_mb = os.path.getsize(output_path) / 1024**2
    print(f"[sidecar] wrote {output_path} ({size_mb:.1f} MB, {len(levels)} levels)")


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
        "--relative_paths",
        action="store_true",
        help="Store HDF5 file paths relative to the sidecar (more portable).",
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
        files = args.files

    pixel_size = args.pixel_size
    if pixel_size is None:
        full_res = files[0]
        pixel_size = read_pixel_size(full_res, config["sidecar"]["pixel_size_sources"])
        if pixel_size is None:
            p.error(
                "Could not read pixel_size from HDF5 file.\n"
                "Pass --pixel_size explicitly, or add the correct source to "
                "sidecar.pixel_size_sources in your config file."
            )
        print(f"[sidecar] auto-detected pixel_size: {pixel_size:.4e} m")

    make_sidecar(
        files=files,
        output_path=args.output_path,
        pixel_size_m=pixel_size,
        data_path=args.data_path,
        relative_paths=args.relative_paths,
        config=config,
    )


if __name__ == "__main__":
    main()
