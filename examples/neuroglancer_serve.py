"""Launch neuroglancer pointing at a running hdf5-zarr-serve endpoint.

Neuroglancer is a browser-based viewer.  This script starts a local neuroglancer
Python server, adds the zarr store as a layer, and opens the browser URL.

Requirements
------------
    pip install "hdf5-zarr-serve[neuroglancer]"

Usage
-----
    # 1. Start zarr server (in another terminal)
    hdf5-zarr-serve scan.zr.parquet --token mytoken

    # 2. Launch neuroglancer pointing at it
    python neuroglancer_serve.py http://localhost:8000/mytoken/data.ome.zarr

    # Or paste this into the neuroglancer web UI directly (no script needed):
    #   https://neuroglancer-demo.appspot.com -> Add layer -> Zarr
    #   zarr://http://localhost:8000/mytoken/data.ome.zarr
"""

from __future__ import annotations

import argparse
import sys
import webbrowser

try:
    import neuroglancer
except ModuleNotFoundError:
    sys.exit(
        "neuroglancer is not installed.\n"
        "Run:  pip install \"hdf5-zarr-serve[neuroglancer]\""
    )


def launch_from_url(zarr_url: str, port: int = 9001) -> str:
    """Point neuroglancer at an existing zarr HTTP server URL."""
    neuroglancer.set_server_bind_address("127.0.0.1", bind_port=port)
    viewer = neuroglancer.Viewer()

    with viewer.txn() as s:
        s.layers["volume"] = neuroglancer.ImageLayer(
            source=f"zarr://{zarr_url}",
        )

    url = viewer.get_viewer_url()
    print(f"\n  Neuroglancer: {url}\n")
    webbrowser.open(url)
    return url


def main() -> None:
    p = argparse.ArgumentParser(description="Launch neuroglancer for a zarr store.")
    p.add_argument(
        "zarr_url",
        help="Zarr HTTP URL, e.g. http://localhost:8000/mytoken/data.ome.zarr",
    )
    p.add_argument("--port", type=int, default=9001, help="Neuroglancer server port (default: 9001).")
    args = p.parse_args()

    url = launch_from_url(args.zarr_url, port=args.port)
    print("Press Enter to exit.")
    input()


if __name__ == "__main__":
    main()
