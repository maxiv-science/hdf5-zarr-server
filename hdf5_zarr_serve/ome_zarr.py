"""Zarr v3 / OME-Zarr 0.5 metadata: the ``zarr.json`` documents the store serves.

Pure functions of numbers, dtypes and codec configs; nothing here touches HDF5.
The store is a root ``zarr.json`` group whose ``attributes.ome`` holds the
multiscales, one ``<level>/zarr.json`` array per pyramid level, and chunks at
``<level>/c/<z>/<y>/<x>`` (the default v3 chunk key encoding).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

# HDF5 blosc filter shuffle code -> Zarr v3 blosc codec "shuffle" name.
_BLOSC_SHUFFLE = {0: "noshuffle", 1: "shuffle", 2: "bitshuffle"}


def level_offset(factor: int, method: Optional[str]) -> float:
    """Where a level's voxel 0 sits, in full-resolution voxels.

    A block mean of factor f, and a centre-aligned resize (what reconblazer's
    cv2 cascade does), centres output voxel 0 on input voxels 0...f-1, i.e. at
    (f-1)/2. Nearest-neighbour subsampling (block[::f]) keeps input voxel 0
    itself, so it does not move. Unknown methods get the centred convention: it
    is what nearly every downscaler produces.
    """
    if method == "nearest":
        return 0.0
    return (factor - 1) / 2


def group_metadata(
    factors: list[int],
    pixel_um: float,
    file_meta: Optional[dict] = None,
    dtypes: Optional[list[np.dtype]] = None,
    name: Optional[str] = None,
) -> tuple[dict, list[str]]:
    """The root group's ``zarr.json`` for the served levels (downscale factor of
    each, level 0 first), and any warnings about it.

    OME-Zarr 0.5 puts everything OME under ``attributes.ome`` (with the
    version there, not on each multiscale).
    ``file_meta`` is ``h5meta.read_display_metadata``'s dict; ``dtypes`` the
    stored dtype of each level. Each optional part appears only when the file
    supplies what it needs, so a file without those attributes gets plain
    multiscales plus the translations:

    * ``translation`` per level (NGFF: one scale, then one translation),
      so levels overlay the full-resolution grid instead of drifting by half a
      coarse voxel; ``type`` and ``metadata.method`` from ``downscale_method``;
      ``name`` (the file stem), which the strict NGFF schema requires.
    * ``omero`` (the transitional NGFF display block) from
      ``display_window``, in stored units. Without ``display_range`` the slider
      spans an integer dtype's range: falling back to the window would pin the
      slider to it. The window is file-wide, so it needs every served level in
      one dtype. A pyramid that mixes them (float32 full resolution over uint16
      downscales) gets none, and a warning; no writer produces one today.
    """
    file_meta = file_meta or {}
    warnings: list[str] = []
    method = file_meta.get("downscale_method")
    multiscale = {
        "name": name or "image",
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
                    {
                        "type": "translation",
                        "translation": [pixel_um * level_offset(factor, method)] * 3,
                    },
                ],
            }
            for idx, factor in enumerate(factors)
        ],
    }
    # The strict NGFF schema requires type and metadata. A file that does not
    # record its method gets "unknown" rather than a guess.
    multiscale["type"] = method or "unknown"
    multiscale["metadata"] = {"method": method} if method else {}
    ome: dict = {"version": "0.5", "multiscales": [multiscale]}

    window = file_meta.get("display_window")
    distinct = sorted({np.dtype(d).name for d in dtypes or ()})
    dtype = np.dtype(distinct[0]) if len(distinct) == 1 else None
    if len(distinct) > 1 and window:
        warnings.append(
            f"Levels have different dtypes ({', '.join(distinct)}) — one display window "
            "cannot fit them all, so none is served."
        )
    integer = dtype is not None and np.issubdtype(dtype, np.integer)
    dtype_range = [int(np.iinfo(dtype).min), int(np.iinfo(dtype).max)] if integer else None

    if window and dtype is not None:
        lo, hi = file_meta.get("display_range") or dtype_range or window
        ome["omero"] = {
            "channels": [
                {
                    "label": file_meta.get("display_label") or "intensity",
                    "color": file_meta.get("display_color") or "FFFFFF",
                    "active": True,
                    "coefficient": 1,
                    "family": "linear",
                    "inverted": False,
                    "window": {"start": window[0], "end": window[1], "min": lo, "max": hi},
                }
            ],
            "rdefs": {"model": "greyscale"},
        }
    group = {"zarr_format": 3, "node_type": "group", "attributes": {"ome": ome}}
    return group, warnings


def codecs(dtype: np.dtype, compressor: Optional[dict]) -> Optional[list[dict]]:
    """The Zarr v3 codec pipeline that decodes chunks stored with *compressor*
    (a numcodecs config, or None for uncompressed), or None if v3 has no codec
    for it.

    ``bytes`` (array -> bytes, with the stored endianness) always comes first; a
    blosc frame is self-describing, so blosc-compressed chunks pass through
    untouched. HDF5 DEFLATE is a zlib stream, and Zarr v3 only standardises
    gzip (the same compressed data in a different wrapper), so it has none.
    """
    dtype = np.dtype(dtype)
    pipeline: list[dict] = [{"name": "bytes"}]
    if dtype.itemsize > 1:
        pipeline[0]["configuration"] = {"endian": "big" if dtype.str[0] == ">" else "little"}
    if compressor is None:
        return pipeline
    if compressor["id"] != "blosc":
        return None
    pipeline.append({
        "name": "blosc",
        "configuration": {
            "cname": compressor["cname"],
            "clevel": compressor["clevel"],
            "shuffle": _BLOSC_SHUFFLE[compressor["shuffle"]],
            "typesize": dtype.itemsize,
            "blocksize": compressor["blocksize"],
        },
    })
    return pipeline


def array_metadata(shape: list[int], dtype: np.dtype, chunk_shape: list[int],
                   codec_pipeline: list[dict]) -> dict:
    """One level's ``<level>/zarr.json``: a 3-D z/y/x array, fill value 0."""
    return {
        "zarr_format": 3,
        "node_type": "array",
        "shape": list(shape),
        "data_type": np.dtype(dtype).name,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(chunk_shape)}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": 0,
        "codecs": codec_pipeline,
        "dimension_names": ["z", "y", "x"],
    }
