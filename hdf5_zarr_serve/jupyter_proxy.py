"""jupyter-server-proxy registration for hdf5-zarr-serve + volume-explorer.

Two independent proxied apps, exposed via the ``jupyter_serverproxy_servers``
entry points (see pyproject.toml). Inside a JupyterHub session they appear at:

  /user/<name>/zarr/             -> hdf5-zarr-serve, OME-Zarr over HTTP
  /user/<name>/volume-explorer/  -> the QIM volume-explorer static web app

"Opening" a dataset is just building a volume-explorer URL whose ``?src`` points
at the zarr server (a labextension or the launcher does this); no per-file server.
"""
import os
import sys


def _icon_path() -> str:
    candidate = os.path.join(os.path.dirname(os.path.abspath(__file__)), "zarr-icon.svg")
    return candidate if os.path.exists(candidate) else ""


def setup_zarr():
    """hdf5-zarr-serve in registry mode, launched on demand by `zarr-session`.

    No launcher tile: the zarr server is a backend the labextension / viewer drive
    (it has no UI of its own), so it should not appear as a clickable app. Omitting
    `launcher_entry` keeps it out of the JupyterLab launcher; jupyter-server-proxy
    still starts it on first request to `/zarr/…`.
    """
    return {
        "command": ["zarr-session", "--port", "{port}"],
        "timeout": 60,
        "new_browser_tab": False,
    }


def _volume_explorer_dist() -> str:
    """Locate the built volume-explorer static app (the dir containing index.html).

    Order: 
    1: $VOLUME_EXPLORER_DIST (explicit override)
    2: the installed volume-explorer-serve package (the normal case — `pip install volume-explorer-serve` ships the built app) 
    3: the in-image bake path.
    Returns a path that contains index.html
    """
    candidates = [os.environ.get("VOLUME_EXPLORER_DIST", "")]
    try:
        import volume_explorer_serve  # provided by the volume-explorer-serve package

        candidates.append(volume_explorer_serve.dist_path())
    except Exception:
        pass
    candidates += ["/opt/volume-explorer/dist/app", "/opt/volume-explorer/dist-app"]

    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "index.html")):
            return c
    # Fall back to a named path
    return os.environ.get("VOLUME_EXPLORER_DIST") or "/opt/volume-explorer/dist/app"


def setup_volume_explorer():
    """Serve the prebuilt volume-explorer static app (dist/app) over HTTP.

    volume-explorer is a Vite build (base: "./" -> relative asset paths, so it works
    under the proxy prefix unchanged). We serve the built directory with a stdlib
    static server — no Node needed at runtime. The dir is found via
    `_volume_explorer_dist()` (VOLUME_EXPLORER_DIST, else the image bake path, else a
    local-dev checkout).
    """
    dist = _volume_explorer_dist()
    entry = {
        # Python stdlib static file server bound to the proxy-assigned port.
        "command": [
            sys.executable, "-m", "http.server", "{port}",
            "--bind", "127.0.0.1",
            "--directory", dist,
        ],
        "timeout": 30,
        "new_browser_tab": False,
        "launcher_entry": {"enabled": True, "title": "Volume Explorer"},
    }
    icon = _icon_path()
    if icon:
        entry["launcher_entry"]["icon_path"] = icon
    return entry
