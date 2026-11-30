# HDF5-Zarr-Serve

Serve HDF5 CT reconstruction pyramids as [OME-Zarr](https://ngff.openmicroscopy.org/) over HTTP - **no data copy, no conversion**.

CT pipelines produce large HDF5 reconstruction datasets, though many 3-D viewers expect local [OME-Zarr](https://ngff.openmicroscopy.org/) stores or over HTTP.

`hdf5-zarr-serve` serves HDF5 data as a virtual Zarr v3 / OME-Zarr 0.5 HTTP store on the fly via a lightweight [FastAPI](https://fastapi.tiangolo.com/) server. Viewers stream only the chunks they need. `POST /open` an `.h5` file and serve it immediately, no preprocessing: chunk byte offsets come from the HDF5 chunk index, which is read once per subfile in a background worker and cached on disk (`~/.cache/hdf5-zarr-serve/chunk-index`, or `$HDF5_ZARR_INDEX_CACHE`).

For this to work effectively the HDF5 data must be chunked/tiled efficiently for 3D rendering (we currently use blocks of [128, 128, 128] at uint16 ~ 4 MB) and have pyramidal form (i.e. downscale levels).

Compression is supported however make sure to use a codec that browser Zarr clients can decode (we use blosc-zstd; the standalone HDF5 bitshuffle filter is not browser-decodable).


The server derives the OME-NGFF pyramid description on the fly using various conventions (Tomopy, DXChange, ReconBlazer supported), the only requirements are a chunked 3-D dataset (`exchange/data`) with `<data_path>_NN` downscale datasets and a pixel size somewhere the server can find.


## Quick start

### 1. Install

```bash
pip install git+https://gitlab.maxiv.lu.se/danwhi/hdf5-zarr-server.git
```

### 2. Start the server

The server holds **no fixed dataset**. A file's zarr URL is its absolute path (symlinks resolved) plus `.ome.zarr`, and the
server opens the file on the first request for it, so the URL keeps working after a restart:

```
http://localhost:8000/mytoken/data/scan-0470/scan-0470_dxchange_recon.h5.ome.zarr
```

```bash
hdf5-zarr-serve --token mytoken
```

### 3. Open a file & get its zarr URL

Opening a file first is optional, but reports any problems with it straight away. In another terminal, the
`hdf5-zarr-open` helper POSTs to the running server and prints the zarr URL:

```bash
hdf5-zarr-open /data/scan-0470/scan-0470_dxchange_recon.h5 --token mytoken

# http://localhost:8000/mytoken/data/scan-0470/scan-0470_dxchange_recon.h5.ome.zarr
```

The pyramid structure and voxel size are auto-detected from the file's own layout and config heuristics (set in `defaults.yaml`).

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
volume-explorer --src 'http://localhost:8000/mytoken/data/scan-0470/scan-0470_dxchange_recon.h5.ome.zarr'
# or run `volume-explorer` and paste the zarr URL into the app
```

**Neuroglancer**:

Using your own deployment or the [online demo](https://neuroglancer-demo.appspot.com/), add an Image layer and 
paste the zarr URL into the app:

```
zarr3://http://localhost:8000/mytoken/data/scan-0470/scan-0470_dxchange_recon.h5.ome.zarr
```

The store is Zarr v3 only, so viewers need Zarr v3 / OME-Zarr 0.5 support
(volume-explorer, Neuroglancer).

**Inside JupyterLab / MAX IV JupyterHub** — right-click a recon master file
(`*_recon.h5`) and pick a viewer (Volume Explorer, Neuroglancer) — see the
[Jupyterlab extension](https://gitlab.maxiv.lu.se/danwhi/hdf5-zarr-viewer-jupyterlab).
The viewers themselves are served via jupyter-server-proxy entries registered by this package 
(the built [volume-explorer](https://github.com/qim-center/volume-explorer) app is found via
`$VOLUME_EXPLORER_DIST`; see `hdf5_zarr_serve/jupyter_proxy.py`).

---

## CLI reference

### `hdf5-zarr-serve`

```
hdf5-zarr-serve [OPTIONS]          # sources are opened at runtime via POST /open

Options:
  --host         STR   Bind host (default: 127.0.0.1, this machine only; use 0.0.0.0
                       to accept connections from other machines, with a --token)
  --port         INT   TCP port (default: 8000)
  --token        STR   Access token prepended to data-URL paths (also: $ZARR_TOKEN)
  --cors_origins STR   Comma-separated allowed CORS origins (default: *)
  --config       FILE  YAML file overriding the HDF5 detection rules (see below)
  --no-index-prefetch  Don't build every level's chunk index in the background after
                       a file opens (for slow storage such as a WebDAV mount)

POST /open    {"path": "/abs/scan_recon.h5"}           -> {"handle", "scan_url"}
POST /update  {"path"|"handle", target_chunk_mb?,      -> {"handle", "scan_url", "warnings"}
               pixel_size_um?, data_path?}
POST /close   {"path"|"handle"}                        -> frees the file's handles until it's requested again
GET   /<token>/abs/scan_recon.h5.ome.zarr/zarr.json       -> group metadata (OME-Zarr 0.5 under "ome")
GET   /<token>/abs/scan_recon.h5.ome.zarr/<L>/zarr.json   -> level L array metadata
GET   /<token>/abs/scan_recon.h5.ome.zarr/<L>/c/<z>/<y>/<x> -> chunk bytes
GET   /<token>/abs/volume.zarr/<file>                     -> a file of a Zarr store on disk, with byte ranges
      (a source that isn't open is opened by the first such request)
GET   /status                                         -> management page (served files, viewers, settings)
GET   /docs                                           -> interactive API docs (Swagger UI; its JS/CSS come from cdn.jsdelivr.net)
```

## Zarr stores on disk

The server also serves Zarr stores that already exist as `.zarr` folders, such as InSegt3D's masks and
predictions, so the viewers can open them the same way. `POST /open {"path": "/abs/volume.zarr"}` (or
right-click → HDF5-Zarr in JupyterLab) lists the store on the status page, with its viewer links; its URL is
the folder's real path, `/<token>/abs/volume.zarr`. The store's files are served as they are, with byte
ranges, so readers can fetch single chunks out of shard files. The settings below apply to HDF5 files only.

## Per-file settings (`/update` and the status page)

A file is registered once, its tunables are changed in place with `POST /update`. 
The `/status` page exposes these per file next to "stop serving":

- **`target_chunk_mb`** — **chunk aggregation** for data stored with small
  chunks viewers send many tiny HTTP requests which is very inefficient. 
  The server groups whole physical chunks (i.e. the chunks saved on disk) into one 
  served chunk of ~this size, assembled on the fly (**off** by default; a server-wide 
  default can be set with `HDF5_ZARR_TARGET_CHUNK_MB`). Data already at or above target 
  are left uneffected.
- **`pixel_size_um`** — override the voxel size when auto-detection is wrong or
  missing (a file with no detectable pixel size still opens, with a 1 µm placeholder).
- **`data_path`** — override which HDF5 dataset is served as the volume.

## Served metadata

The store is Zarr v3. The root `zarr.json` is a group whose `attributes.ome`
holds the OME-Zarr 0.5 metadata; each level `<L>/zarr.json` is an array with
`dimension_names` `z, y, x` and chunks at `<L>/c/<z>/<y>/<x>`. Stored chunks are
served as they are when their codec has a Zarr v3 equivalent (none, or blosc);
aggregated chunks and HDF5 DEFLATE chunks are decoded and served raw (Zarr v3
has no zlib codec, only gzip).

`ome.multiscales` has one `scale` and one `translation` per level. The translation puts each coarse level's voxel 0 at the centre of the full-resolution block it summarises (`(f−1)/2` voxels). The exception is levels a file marks as nearest-neighbour (`downscale_method ="nearest"`), which keep offset 0. `name` (the file stem), `type` and `metadata` are always present, as the strict NGFF schema requires. Optional root attributes add more; files without them serve as before:

- `downscale_method` -> `ome.multiscales[0].type` and `metadata.method` (`type` is
  `"unknown"` without it)
- `display_window` (+ `display_range`, `display_label`, `display_color`) -> the
  transitional `ome.omero` block, so viewers that read it open with a usable contrast. The
  window is in stored units. Without `display_range`, the slider spans an
  integer dtype's full range. `display_color` must be bare `RRGGBB` (no `#`).

The window is file-wide, so it needs every served level in one dtype. A
pyramid that mixes them (e.g. float32 full resolution over uint16 downscales)
gets none, and `/open` returns a warning saying why. A malformed
attribute is likewise dropped with a warning naming it; it never stops the file
serving.

The multiscale-snake workflow writes all of them.

## Configuration (`defaults.yaml`)

A small YAML file holds the rules for finding the volume and its voxel size in
an HDF5 file. The built-in defaults live in [`hdf5_zarr_serve/defaults.yaml`](hdf5_zarr_serve/defaults.yaml).

- **`hdf5.data_paths`** — HDF5 internal paths tried (in order) to find the 3-D
  volume dataset; falls back to the largest 3-D dataset if none match.
- **`hdf5.pixel_size_sources`** — where to read the isotropic voxel size
  (dataset/attribute + unit), tried in order; first finite positive value wins.

**Override**: start the server with `--config /path/to/config.yaml`. Only the keys
you set change; everything else falls back to the defaults. Server options
(host, port, token, CORS) are command-line flags, not config.

## License

MIT © MAX IV Laboratory
