# Viewer examples

## Quick start with synthetic data

```bash
# Generate a small synthetic pyramid (no real data needed)
python examples/create_example_data.py --small

# Build the sidecar
hdf5-zarr-sidecar example.zr.parquet --scan_dir ./example_data --pixel_size 5.5e-5

# Start the server
hdf5-zarr-serve example.zr.parquet --token mytoken
```

The server prints a Zarr URL and viewer URLs on startup.

---

## volume-explorer (browser)

[volume-explorer](https://github.com/qim3d/volume-explorer) is a browser-based 3-D volume renderer.

With the server running, open your volume-explorer instance and add `?src=` pointing at the Zarr URL:

```
http://<your-volume-explorer>/?src=http%3A%2F%2Flocalhost%3A8000%2Fmytoken%2Fdata.ome.zarr
```

The server prints this exact URL on startup.

---

## Neuroglancer (browser)

Two options:

**Option A — web UI (no Python needed):**

Open [neuroglancer-demo.appspot.com](https://neuroglancer-demo.appspot.com), add an Image layer, and paste:
```
zarr://http://localhost:8000/mytoken/data.ome.zarr
```

**Option B — Python launcher:**

```bash
pip install "hdf5-zarr-serve[neuroglancer]"

# In terminal 1: start zarr server
hdf5-zarr-serve example.zr.parquet --token mytoken

# In terminal 2: launch neuroglancer
python examples/neuroglancer_serve.py http://localhost:8000/mytoken/data.ome.zarr
```

This opens the neuroglancer browser UI automatically.
