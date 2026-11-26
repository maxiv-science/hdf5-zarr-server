"""zarr-session — launch hdf5-zarr-serve for a JupyterHub session.

jupyter-server-proxy runs this as the managed process for the zarr server entry.
It starts ``hdf5-zarr-serve`` on loopback with no token: every request reaches it
through the proxy, which has already checked the Jupyter login, so served URLs
are just ``.../zarr/<absolute file path>.ome.zarr`` and stay the same across restarts.
HDF5 files are opened at runtime by path via ``POST /open``.

Run standalone for debugging:
    zarr-session --port 8200
"""
import argparse
import os
import signal
import subprocess


def _default_port() -> int:
    # UID-derived so co-tenants on a node don't collide (mirrors SnakePit).
    try:
        return 8200 + (os.getuid() % 500)
    except AttributeError:
        return 8200


def main() -> int:
    p = argparse.ArgumentParser(description="Launch hdf5-zarr-serve (registry mode) for a session.")
    p.add_argument("--port", type=int, default=_default_port(), help="Port the zarr server serves on (proxy-facing).")
    a = p.parse_args()

    proc = subprocess.Popen(
        # HDF5 files are opened by path at runtime via POST /open (e.g. the right-click "open in viewer" action).
        ["hdf5-zarr-serve", "--host", "127.0.0.1", "--port", str(a.port)],
    )

    def _terminate(*_):
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    signal.signal(signal.SIGTERM, _terminate)
    signal.signal(signal.SIGINT, _terminate)

    try:
        return proc.wait()
    except KeyboardInterrupt:
        _terminate()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
