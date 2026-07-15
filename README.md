# HDF5-Zarr-Serve

Serve HDF5 CT reconstruction pyramids as [OME-Zarr](https://ngff.openmicroscopy.org/) over HTTP - **no data copy, no conversion**.

CT pipelines produce large HDF5 reconstruction datasets, though many 3-D viewers expect local [OME-Zarr](https://ngff.openmicroscopy.org/) stores or over HTTP.

`hdf5-zarr-serve` serves HDF5 data as a virtual Zarr v2 HTTP store on the fly via a lightweight [FastAPI](https://fastapi.tiangolo.com/) server. Viewers stream only the chunks they need. `POST /open` an `.h5` file and serve it immediately, no preprocessing: chunk byte offsets are resolved on demand from the HDF5 chunk index (one B-tree probe per chunk, cached), so opening is instant at any file size.

For this to work effectively the HDF5 data must be chunked/tiled efficiently for 3D rendering (we currently use blocks of [128, 128, 128] at uint16 ~ 4 MB) and have pyramidal form (i.e. downscale levels).

Compression is supported however make sure to use a codec that browser Zarr clients can decode (we use blosc-zstd; the standalone HDF5 bitshuffle filter is not browser-decodable).

## Metadata Requirements

In the root `_recon.h5` file

**`multiscales`** (JSON, OME-NGFF v0.4)

This is the standard description of a resolution pyramid and what lets Zarr tools interpret the file. It handles the
axes and list the pyramid levels, each with a scale transform:

```json
{"version": "0.4",
 "axes": [{"name": "z", "type": "space", "unit": "micrometer"}, ... y, x ...],
 "datasets": [
   {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [0.65, 0.65, 0.65]}]},
   {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": [1.3, 1.3, 1.3]}]},
   ...]}
```

The scale values are each pyramid level's physical voxel size - we use the effective detector pixel size and scale it down by the level's downscale factor.

**`omera`** OPTIONAL (JSON, NGFF display metadata)

Default viewer rendering settings; for our single-channel reconstruction, this primarily defines the initial contrast window. Optional since many viewers do not support this.

```JSON
{
  "channels": [
    {
      "active": true,
      "color": "FFFFFF",
      "label": "scan-0470_dxchange_recon",
      "window": {
        "min": 0.0,
        "max": 65535.0,
        "start": 0.0,
        "end": 52019.0
      }
    }
  ],
  "rdefs": {
    "model": "greyscale"
  }
}
```

`window.start/end` as the data min/max of the coarsest pyramid level
`window.min/max` as the dtype bounds

## Quick start

### 1. Install

```bash
pip install git+https://gitlab.maxiv.lu.se/danwhi/hdf5-zarr-server.git
```

### 2. Start the server

The server holds **no fixed dataset** — sources are registered at runtime by path (`POST /open`)

```bash
hdf5-zarr-serve --token mytoken
```

### 3. Open a file & get its zarr URL

In another terminal, register a HDF5 file. The `hdf5-zarr-open` helper POSTs to the running server and prints the zarr URL:

```bash
hdf5-zarr-open /data/scan-0470/scan-0470_dxchange_recon.h5 --token mytoken

# http://localhost:8000/mytoken/89f0adbeb…/data.ome.zarr
```

The pyramid structure and voxel size are read from an embedded `multiscales` root attribute when present 
(see `hdf5_zarr_serve.lazy.annotate_hdf5`), falling back to the config auto-detection heuristics (set in `defaults.yaml`).

The server logs `[server] opened scan-0470_dxchange_recon.h5: <url>` so you can grab the URL there too.

Alternatively use `curl`:

```bash
curl -X POST 'http://localhost:8000/open?token=mytoken' \
     -H 'Content-Type: application/json' \
     -d '{"path": "/data/scan-0470/scan-0470_dxchange_recon.h5"}'
```

### 4. View it

**QIM volume-explorer** (standalone, separate npm tool):

```bash
npm install -g @qim3d/volume-explorer
volume-explorer --src 'http://localhost:8000/mytoken/89f0adbeb…/data.ome.zarr'
# or run `volume-explorer` and paste the zarr URL into the app
```

**Neuroglancer**:

Using your own deployment or the [online demo](https://neuroglancer-demo.appspot.com/), add an Image layer and 
paste the zarr URL into the app:

```
zarr2://http://localhost:8000/mytoken/89f0adbeb…/data.ome.zarr
```

**Inside JupyterLab / MAX IV JupyterHub** — right-click a recon master file
(`*_recon.h5`) and pick a viewer (Volume Explorer, Neuroglancer, ITK/VTK Viewer) — see the
[Jupyterlab extension](https://gitlab.maxiv.lu.se/danwhi/hdf5-zarr-viewer-jupyterlab).
The viewers themselves are served via jupyter-server-proxy entries registered by this package 
(install `volume-explorer-serve` for the volume-explorer app; see `hdf5_zarr_serve/jupyter_proxy.py`).

## Supported HDF5 layouts

Everything is resolved from the **single `.h5` file** you open. Its pyramid
levels are found either from an embedded `multiscales` root attribute (which
lists the level dataset paths directly), or by the naming convention: the main
3-D dataset plus `<data_path>_NN` sibling datasets in the same group
(`exchange/data`, `exchange/data_02`, `exchange/data_04`, …). Those levels may
live inside the one file, or be virtual datasets (VDS) that link out to
physical subfiles — either way the server stitches them, at any nesting depth
(the reconblazer `recon.h5` layout).

| Requirement | Notes |
|-------------|-------|
| Datasets are **chunked** | Required — the server serves the stored HDF5 chunks as zarr chunks. Contiguous (unchunked) datasets have no chunk index to serve and are rejected; you must **re-save them chunked** (the server never rewrites your data). |
| 3-D volume dataset | Auto-detected from common paths (`exchange/data`, …), else the largest 3-D dataset; override with `hdf5.data_paths` in the config. |
| Pixel size | From the embedded `multiscales` attribute, else auto-read from HDF5 attributes via `hdf5.pixel_size_sources`. |

---

## CLI reference

### `hdf5-zarr-serve`

```
hdf5-zarr-serve [OPTIONS]          # sources are opened at runtime via POST /open

Options:
  --host         STR   Bind host (default: 0.0.0.0)
  --port         INT   TCP port (default: 8000)
  --token        STR   Access token prepended to data-URL paths (also: $ZARR_TOKEN)
  --cors_origins STR   Comma-separated allowed CORS origins (default: *)
  --config       FILE  YAML config override file

POST /open   {"path": "/abs/scan_recon.h5"}   -> {"handle", "scan_url"}
GET  /<token>/<handle>/data.ome.zarr/…        -> zarr v2 chunks/metadata
```

## Configuration (`defaults.yaml`)

The server is driven by a small YAML config. The built-in
defaults live in [`hdf5_zarr_serve/defaults.yaml`](hdf5_zarr_serve/defaults.yaml).

- **`hdf5.data_paths`** — HDF5 internal paths tried (in order) to find the 3-D
  volume dataset; falls back to the largest 3-D dataset if none match.
- **`hdf5.pixel_size_sources`** — where to read the isotropic voxel size
  (dataset/attribute + unit), tried in order; first finite positive value wins.
- **`server`** — `default_host`, `default_port`, `cors_origins`.

**Override**: pass `--config /path/to/config.yaml`.
Only the keys you set are overridden everything else falls back to the defaults.

## License

MIT © MAX IV Laboratory
