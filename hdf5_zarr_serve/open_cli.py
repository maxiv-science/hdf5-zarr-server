"""hdf5-zarr-open — register a sidecar or HDF5 file with a running
hdf5-zarr-serve and print the ready-to-use zarr URL.

    hdf5-zarr-open /abs/path/scan.zr.parquet --token mytoken   # sidecar
    hdf5-zarr-open /abs/path/scan_recon.h5   --token mytoken   # direct, no sidecar

It POSTs to the server's /open, then prints the full zarr URL.
Defaults to the local server on port 8000.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request


def main() -> int:
    p = argparse.ArgumentParser(
        description="Open a .zr.parquet sidecar or .h5 file on a running hdf5-zarr-serve and print its zarr URL.",
    )
    p.add_argument("path", help="Absolute path to a .zr.parquet sidecar or an HDF5 file (served directly, no sidecar).")
    p.add_argument("--server", default="http://localhost:8000", help="hdf5-zarr-serve base URL (default: http://localhost:8000).")
    p.add_argument("--token", default=os.environ.get("ZARR_TOKEN", ""), help="Server token (also read from $ZARR_TOKEN).")
    a = p.parse_args()

    server = a.server.rstrip("/")
    open_url = f"{server}/open" + (f"?token={a.token}" if a.token else "")
    body = json.dumps({"path": os.path.abspath(os.path.expanduser(a.path))}).encode()
    req = urllib.request.Request(open_url, data=body, headers={"Content-Type": "application/json"}, method="POST")

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.load(resp)
    except urllib.error.HTTPError as e:
        print(f"error: server returned {e.code}: {e.read().decode(errors='replace')}", file=sys.stderr)
        return 1
    except urllib.error.URLError as e:
        print(f"error: could not reach {server} — is `hdf5-zarr-serve` running there? ({e.reason})", file=sys.stderr)
        return 1

    zarr_url = f"{server}{data['scan_url']}"
    print(zarr_url)
    print(f"\n  volume-explorer:  volume-explorer --src '{zarr_url}'", file=sys.stderr)
    print(f"  neuroglancer:     zarr://{zarr_url}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
