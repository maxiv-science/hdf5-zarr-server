# hdf5-zarr-serve

Serve HDF5 CT reconstruction pyramids as [OME-Zarr](https://ngff.openmicroscopy.org/) over HTTP — **no data copy, no conversion**.

CT pipelines at synchrotron facilities produce large HDF5 reconstruction pyramids (full-resolution plus downscaled levels). Modern 3-D viewers like [volume-explorer](https://github.com/qim3d/volume-explorer) and [Neuroglancer](https://neuroglancer-demo.appspot.com) expect OME-Zarr over HTTP. Normally bridging the two requires a full format conversion — slow and doubles storage.

`hdf5-zarr-serve` takes a different approach: a small [Kerchunk](https://fsspec.github.io/kerchunk/) **sidecar** (a few MB `.zr.parquet` file) records where each chunk lives inside the original HDF5 files. A lightweight [FastAPI](https://fastapi.tiangolo.com/) server reads that sidecar and serves the data as a virtual Zarr v2 HTTP store on the fly. Viewers stream only the chunks they need.

---

## Quick start

```bash
# Install
pip install hdf5-zarr-serve

# Generate sidecar (auto-discovers pyramid files and pixel size)
hdf5-zarr-sidecar scan.zr.parquet --scan_dir /data/scan-0470/

# Start server
hdf5-zarr-serve scan.zr.parquet --token mytoken
```

The server prints the Zarr URL and ready-to-use viewer URLs on startup.

**Open in volume-explorer** — paste the printed URL into your browser:
```
http://<volume-explorer-host>/?src=http%3A%2F%2Flocalhost%3A8000%2Fmytoken%2Fdata.ome.zarr
```

**Open in Neuroglancer** — add an Image layer and paste:
```
zarr://http://localhost:8000/mytoken/data.ome.zarr
```

---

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
- `*_recon.h5` → level 0 (full resolution)
- `*_downscale_04.h5` → 4× downscaled level
- etc.

---

## CLI reference

### `hdf5-zarr-sidecar`

```
hdf5-zarr-sidecar OUTPUT.zr.parquet --scan_dir DIR [OPTIONS]
hdf5-zarr-sidecar OUTPUT.zr.parquet --files a_recon.h5 a_downscale_04.h5 ... [OPTIONS]

Options:
  --scan_dir    DIR    Auto-discover pyramid from this directory
  --files       H5...  Explicit list of HDF5 files (ordered finest → coarsest)
  --pixel_size  FLOAT  Voxel size in metres (auto-read from HDF5 attrs if omitted)
  --data_path   STR    HDF5 dataset path (auto-detected if omitted)
  --relative_paths     Store HDF5 paths relative to the sidecar (more portable)
  --force              Overwrite existing sidecar
```

### `hdf5-zarr-serve`

```
hdf5-zarr-serve SIDECAR.zr.parquet [OPTIONS]

Options:
  --host        STR    Bind host (default: 0.0.0.0)
  --port        INT    TCP port (default: 8000)
  --token       STR    Access token prepended to URL path (also: $ZARR_TOKEN)
  --remap       OLD:NEW  Rewrite HDF5 paths (useful if data was remounted)
  --cors_origins STR   Comma-separated allowed CORS origins (default: *)
```

---

## Deployment

### Single-user (SSH tunnel)

No proxy needed. Generate a token and tunnel the port:

```bash
# On HPC node
hdf5-zarr-serve scan.zr.parquet --token $(python -c "import secrets; print(secrets.token_urlsafe(16))")

# On laptop — forward both the server and viewer ports
ssh -L 8000:localhost:8000 -L 4173:localhost:4173 user@hpc-node
```

### Shared / multi-user (MAX IV JupyterHub)

`hdf5-zarr-serve` is auth-agnostic — it serves bytes; an upstream layer handles
HTTPS + auth. At MAX IV it's hosted **inside JupyterHub** via jupyter-server-proxy,
with a right-click **"Open in Volume Explorer"** on `.zr.parquet` sidecars. See
**[docs/JUPYTERHUB_DEPLOYMENT.md](docs/JUPYTERHUB_DEPLOYMENT.md)** for the design and
**[deploy/review/](deploy/review/)** for the image build + spawn-profile snippet.

---

## Viewers

| Viewer | Connection |
|--------|-----------|
| [volume-explorer](https://github.com/qim3d/volume-explorer) | `?src=http://localhost:8000/<token>/data.ome.zarr` |
| [Neuroglancer](https://neuroglancer-demo.appspot.com) | Add layer → paste `zarr://http://localhost:8000/<token>/data.ome.zarr` |
| Neuroglancer (Python launcher) | `python examples/neuroglancer_serve.py http://localhost:8000/<token>/data.ome.zarr` |

---

## Development

```bash
git clone https://github.com/maxiv-science/hdf5-zarr-serve
cd hdf5-zarr-serve
pip install -e ".[dev]"
pytest
```

---

## License

MIT © MAX IV Laboratory
