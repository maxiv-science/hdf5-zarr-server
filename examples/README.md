# Viewer examples

## Generate and serve sidecar

```bash
# Build the sidecar
hdf5-zarr-sidecar example.zr.parquet --scan_dir ./example_data --pixel_size 5.5e-5

# Start the server which will return served zarr URL
hdf5-zarr-serve example.zr.parquet --token mytoken
```

## volume-explorer (browser)

[volume-explorer](https://github.com/qim3d/volume-explorer) is a browser-based 3-D volume renderer.

With the server running, open your volume-explorer instance and add `?src=` pointing at the **zarr URL**:

```
http://<your-volume-explorer>/?src=http%3A%2F%2Flocalhost%3A8000%2Fmytoken%2Fdata.ome.zarr
```

The server prints this exact URL on startup.

## Neuroglancer (browser)

**Option A — web UI (no install required):**

Open [neuroglancer-demo.appspot.com](https://neuroglancer-demo.appspot.com), add an Image layer, and paste the **zarr URL**:
```
zarr://http://localhost:8000/mytoken/data.ome.zarr
```

**Option B — Python launcher:**

```bash
# install
pip install "hdf5-zarr-serve[neuroglancer]"

# run neuroglancer passing zarr URL
python examples/neuroglancer_serve.py http://localhost:8000/mytoken/data.ome.zarr
```

This opens the neuroglancer browser UI with the zarr file loaded as a data Source.
