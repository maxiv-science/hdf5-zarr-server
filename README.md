# HDF5-Zarr-Serve

Serve HDF5 CT reconstruction pyramids as [OME-Zarr](https://ngff.openmicroscopy.org/) over HTTP - **no data copy, no conversion**. 

CT pipelines produce large HDF5 reconstruction datasets, though many 3-D viewers expect local [OME-Zarr](https://ngff.openmicroscopy.org/) stores or over HTTP.

`hdf5-zarr-serve` creates a small [Kerchunk](https://fsspec.github.io/kerchunk/) **sidecar** (~ MB for TB datasets) recording where each chunk lives inside the original HDF5 files. A lightweight [FastAPI](https://fastapi.tiangolo.com/) server reads that sidecar and serves the data as a virtual Zarr v2 HTTP store on the fly. Viewers stream only the chunks they need. 

For this to work effectively the HDF5 data must be chunked/tiled efficiently for 3D rendering (we currently use blocks of [64, 64, 64] at uint16) and have pyramidal form (i.e. downscale levels).

## Quick start

### 1. Install and generate a sidecar

```bash
pip install git+https://gitlab.maxiv.lu.se/danwhi/hdf5-zarr-server.git

hdf5-zarr-sidecar scan.zr.parquet --scan_dir /data/scan-0470/
```

### 2. Start the server

The server holds **no fixed dataset** — register sidecars at runtime by path (`POST /open`)

```bash
hdf5-zarr-serve --token mytoken
```

### 3. Open a sidecar & get its zarr URL

In another terminal, register the sidecar. The `hdf5-zarr-open` helper POSTs to the running server and prints the zarr URL:

```bash
hdf5-zarr-open /data/scan-0470/scan.zr.parquet --token mytoken

# http://localhost:8000/mytoken/89f0adbeb…/data.ome.zarr
```

The server logs `[server] opened scan.zr.parquet: <url>` so you can grab the URL there too.

Alternatively use `curl`:

```bash
curl -X POST 'http://localhost:8000/open?token=mytoken' \
     -H 'Content-Type: application/json' \
     -d '{"path": "/data/scan-0470/scan.zr.parquet"}'
```

### 4. View it

**QIM volume-explorer** (standalone, separate npm tool):

```bash
npm install -g @qim3d/volume-explorer
volume-explorer --src 'http://localhost:8000/mytoken/89f0adbeb…/data.ome.zarr'
# or run `volume-explorer` and paste the zarr URL into the app
```

**Neuroglancer** — add an Image layer and paste:

```
zarr://http://localhost:8000/mytoken/89f0adbeb…/data.ome.zarr
```

**Inside MAX IV JupyterHub** right-clicking a `.zr.parquet` sidecar will show a range of viewers to use, see [Jupyterlab extension](https://gitlab.maxiv.lu.se/danwhi/hdf5-zarr-viewer-jupyterlab).

## Supported HDF5 layouts

| Layout | Supported |
|--------|-----------|
| Single-file: `scan_recon.h5` | ✅ |
| Downscales alongside full-res: `scan_downscale_04.h5` | ✅ |
| Downscales in a sub-directory | ✅ (searched automatically) |
| Auto-detected HDF5 data path | ✅ (tries common paths, falls back to largest 3-D dataset) |
| Auto-detected pixel size | ✅ (reads from HDF5 attributes) |
| Configurable data path | ✅ (`--data_path exchange/data`) |

Pyramid levels are detected by filename:
- `*_recon.h5` -> level 0 (full resolution)
- `*_downscale_04.h5` -> 4× downscaled level
- etc.

---

## CLI reference

### `hdf5-zarr-sidecar`

```
hdf5-zarr-sidecar OUTPUT.zr.parquet --scan_dir DIR [OPTIONS]
hdf5-zarr-sidecar OUTPUT.zr.parquet --files a_recon.h5 a_downscale_04.h5 ... [OPTIONS]
hdf5-zarr-sidecar OUTPUT.zr.parquet --recon_file scan_recon.h5 [OPTIONS]

Modes:
  --scan_dir    DIR    Auto-discover a pyramid of separate HDF5 files from a dir
  --files       H5...  Explicit list of separate pyramid files (finest -> coarsest)
  --recon_file  H5     A reconstruction VDS entry point (recon.h5): level 0 is
                       --data_path, downscale levels auto-discovered from the
                       <data_path>_NN virtual datasets. (reconblazer output.)
Options:
  --pixel_size  FLOAT  Voxel size in metres (auto-read from HDF5 attrs if omitted)
  --data_path   STR    HDF5 dataset path (auto-detected / defaults to `exchange/data`)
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

POST /open  {"path": "/abs/scan.zr.parquet"}  -> {"handle", "scan_url"}
GET  /<token>/<handle>/data.ome.zarr/…        -> zarr v2 chunks/metadata
```

## Configuration (`defaults.yaml`)

Sidecar generation and the server are driven by a small YAML config. The built-in
defaults live in [`hdf5_zarr_serve/defaults.yaml`](hdf5_zarr_serve/defaults.yaml).

- **`sidecar.data_paths`** — HDF5 internal paths tried (in order) to find the 3-D
  volume dataset; falls back to the largest 3-D dataset if none match.
- **`sidecar.pixel_size_sources`** — where to read the isotropic voxel size
  (dataset/attribute + unit), tried in order; first finite positive value wins.
- **`server`** — `default_host`, `default_port`, `cors_origins`.

**Override**: pass `--config /path/to/config.yaml`. 
Only the keys you set are overridden everything else falls back to the defaults.

## License

MIT © MAX IV Laboratory
