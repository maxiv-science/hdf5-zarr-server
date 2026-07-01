"""zarr-session — launch hdf5-zarr-serve for a JupyterHub session.

jupyter-server-proxy runs this as the managed process for the zarr server entry.
It starts ``hdf5-zarr-serve`` on a UID-derived port with a per-session token
(minted here, not pasted). The token is internal — volume-explorer URLs include
it, but the user never types it. Sidecars are opened at runtime by path via
``POST /open``.

Run standalone for debugging:
    zarr-session --port 8200
"""
import argparse
import os
import secrets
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

    env = dict(os.environ)
    # Per-session token shared into the served URLs; mint one unless pinned.
    # Set ZARR_TOKEN="" (explicitly empty) to disable auth — handy for local
    # testing, where token-free URLs are much easier to use by hand.
    if "ZARR_TOKEN" not in env:
        env["ZARR_TOKEN"] = secrets.token_urlsafe(16)

    proc = subprocess.Popen(
        # Sidecars are opened by path at runtime via POST /open (e.g. the
        # right-click "Open in Volume Explorer" action). 0.0.0.0 so the in-session
        # Jupyter Server proxy can reach it.
        ["hdf5-zarr-serve", "--host", "0.0.0.0", "--port", str(a.port)],
        env=env,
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
