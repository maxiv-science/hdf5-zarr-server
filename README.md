# hdf5-zarr-serve

Serve HDF5 CT reconstruction pyramids as [OME-Zarr](https://ngff.openmicroscopy.org/) over HTTP — **no data copy, no conversion**. 

CT pipelines produce large HDF5 reconstruction pyramids (full-resolution plus downscaled levels). 3-D viewers like [volume-explorer](https://github.com/qim3d/volume-explorer) and [Neuroglancer](https://neuroglancer-demo.appspot.com) expect OME-Zarr over HTTP.

`hdf5-zarr-serve` creates a small [Kerchunk](https://fsspec.github.io/kerchunk/) **sidecar** (a few MB `.zr.parquet` file for ~ TB datasets) recording where each chunk lives inside the original HDF5 files. A lightweight [FastAPI](https://fastapi.tiangolo.com/) server reads that sidecar and serves the data as a virtual Zarr v2 HTTP store on the fly. Viewers stream only the chunks they need. 

For this to work effectively the HDF5 data must be chunked/tiled efficiently for 3D rendering (we currently use blocks of [64, 64, 64] at uint16).

## Quick start

```bash
# Install
pip install git+https://gitlab.maxiv.lu.se/danwhi/hdf5-zarr-server.git

# Generate a sidecar (auto-discovers pyramid files and pixel size)
hdf5-zarr-sidecar scan.zr.parquet --scan_dir /data/scan-0470/

# Start the server (opens sidecars at runtime via POST /open)
hdf5-zarr-serve --token mytoken
```

**Open in QIM volume-explorer**

```bash
# install volume-explorer
volume-explorer

copy url from hdf5-zarr-serve into volume-explorer
```

Inside MAX IV JupyterHub **right-click "Open in Volume Explorer"** on sidecar file (e.g. `.zr.parquet` extension)


**Open in Neuroglancer** — add an Image layer and paste:
```bash
zarr://http://localhost:8000/mytoken/<handle>/data.ome.zarr
```

## Supported HDF5 layouts

| Layout | Supported |
|--------|-----------|
| Single-file: `scan_recon.h5` | ✓ |
| Downscales alongside full-res: `scan_downscale_04.h5` | ✓ |
| Downscales in a sub-directory | ✓ (searched automatically) |
| Auto-detected HDF5 data path | ✓ (tries common paths, falls back to largest 3-D dataset) |
| Auto-detected pixel size | ✓ (reads from HDF5 attributes) |
| Configurable data path | ✓ (`--data_path exchange/data`) |

Pyramid levels are detected by filename:
- `*_recon.h5` -> level 0 (full resolution)
- `*_downscale_04.h5` -> 4× downscaled level
- etc.

---

## CLI reference

### `hdf5-zarr-sidecar`

Three input modes (mutually exclusive):

```
hdf5-zarr-sidecar OUTPUT.zr.parquet --scan_dir DIR [OPTIONS]
hdf5-zarr-sidecar OUTPUT.zr.parquet --files a_recon.h5 a_downscale_04.h5 ... [OPTIONS]
hdf5-zarr-sidecar OUTPUT.zr.parquet --recon_file scan_recon.h5 [OPTIONS]

Modes:
  --scan_dir    DIR    Auto-discover a pyramid of separate HDF5 files from a dir
  --files       H5...  Explicit list of separate pyramid files (finest → coarsest)
  --recon_file  H5     A reconstruction VDS entry point (recon.h5): level 0 is
                       --data_path, downscale levels auto-discovered from the
                       <data_path>_NN virtual datasets. (reconblazer output.)
Options:
  --pixel_size  FLOAT  Voxel size in metres (auto-read from HDF5 attrs if omitted)
  --data_path   STR    HDF5 dataset path (auto-detected / defaults to exchange/data)
  --force              Overwrite existing sidecar
```

### `hdf5-zarr-serve`

```
hdf5-zarr-serve [OPTIONS]          # sidecars are opened at runtime via POST /open

Options:
  --host         STR   Bind host (default: 0.0.0.0)
  --port         INT   TCP port (default: 8000)
  --token        STR   Access token prepended to data-URL paths (also: $ZARR_TOKEN)
  --cors_origins STR   Comma-separated allowed CORS origins (default: *)

POST /open  {"path": "/abs/scan.zr.parquet"}  → {"handle", "scan_url"}
GET  /<token>/<handle>/data.ome.zarr/…        → zarr v2 chunks/metadata
```

## Jupyterlab

There is a jupyterlab extension that will allow for easier deployment

```bash
conda create -n zarr-viewer python=3.12 -y
conda activate zarr-viewer

conda install -c conda-forge jupyterlab jupyter-server-proxy nodejs -y

# 1. hdf5-zarr-serve (zarr server), sidecar CLI, the `zarr` server-proxy entry.
git clone https://gitlab.maxiv.lu.se/danwhi/hdf5-zarr-server.git
pip install "./hdf5-zarr-server[jupyterhub]"

# 2. hdf5-zarr-viewer-jupyterlab - the right-click "Volume Explorer" labextension.
git clone https://gitlab.maxiv.lu.se/danwhi/hdf5-zarr-viewer-jupyterlab.git
pip install ./hdf5-zarr-viewer-jupyterlab

# 3. volume-explorer-serve — the volume-explorer web app as a static build (pulls volume-explorer as a git SUBMODULE)
git clone --recurse-submodules https://gitlab.maxiv.lu.se/danwhi/volume-explorer-serve.git
pip install ./volume-explorer-serve

jupyter lab
```

## License

MIT © MAX IV Laboratory
