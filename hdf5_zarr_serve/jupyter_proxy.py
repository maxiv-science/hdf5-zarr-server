"""jupyter-server-proxy registration for hdf5-zarr-serve + viewers.

Independent proxied apps, exposed via the ``jupyter_serverproxy_servers``
entry points (see pyproject.toml). Inside a JupyterHub session they appear at:

  /user/<name>/zarr/             -> hdf5-zarr-serve, OME-Zarr over HTTP
  /user/<name>/volume-explorer/  -> the QIM volume-explorer static web app
  /user/<name>/neuroglancer/     -> the neuroglancer static client
  /user/<name>/itk-vtk-viewer/   -> the ITK/VTK Viewer web app

"Opening" a dataset is just building a viewer URL that points at the zarr
server (a labextension or the launcher does this).
"""
import os
import sys


_ICON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "status_page", "icons")


def _pkg_icon(name: str) -> str:
    candidate = os.path.join(_ICON_DIR, name)
    return candidate if os.path.exists(candidate) else ""


def _icon_path() -> str:
    return _pkg_icon("zarr.svg")


def setup_zarr():
    """hdf5-zarr-serve in registry mode, launched on demand by `zarr-session`.

    The launcher tile opens the server root, which serves the management page
    (list of currently served files + stop-serving buttons; same page as
    /zarr/status). Note jupyter-server-proxy shows a tile even when
    launcher_entry is omitted (enabled defaults to True, titled by entry name),
    so we configure it deliberately rather than getting a bare "zarr" tile
    that lands on a 401.
    """
    entry = {
        "command": ["zarr-session", "--port", "{port}"],
        "timeout": 60,
        "new_browser_tab": False,
        "launcher_entry": {"enabled": True, "title": "HDF5-Zarr Server"},
    }
    icon = _icon_path()
    if icon:
        entry["launcher_entry"]["icon_path"] = icon
    return entry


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
    icon = _pkg_icon("volume-explorer.svg") or _icon_path()
    if icon:
        entry["launcher_entry"]["icon_path"] = icon
    return entry


def _neuroglancer_dist() -> str:
    """Locate the neuroglancer standalone static client (dir with index.html).

    Order:
    1: $NEUROGLANCER_DIST (explicit override; the image build sets it)
    2: the in-image bake path (`npm run build` of google/neuroglancer -> dist/client)

    NOT a fallback: the client bundled in the `neuroglancer` pip wheel. 
    That is the *python-integration* build (main_python.ts) — it expects
    the `neuroglancer.Viewer()` websocket server and a /v/<token>/ URL.
    """
    candidates = [
        os.environ.get("NEUROGLANCER_DIST", ""),
        "/opt/neuroglancer/dist/client",
    ]
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "index.html")):
            return c
    return os.environ.get("NEUROGLANCER_DIST") or "/opt/neuroglancer/dist/client"


def setup_neuroglancer():
    """Serve the neuroglancer static client over HTTP.

    Pure static app: all state (data source, camera, shader) lives in the
    ``#!<url-encoded json>`` URL fragment, so no server-side viewer process is
    needed — the labextension builds a fragment whose image layer source is
    ``zarr://<the session's /zarr/ URL>`` (same-origin, so the Hub auth cookie
    flows with every chunk fetch).
    """
    dist = _neuroglancer_dist()
    entry = {
        "command": [
            sys.executable, "-m", "http.server", "{port}",
            "--bind", "127.0.0.1",
            "--directory", dist,
        ],
        "timeout": 30,
        "new_browser_tab": False,
        "launcher_entry": {"enabled": True, "title": "Neuroglancer"},
    }
    icon = _pkg_icon("neuroglancer.svg")
    if icon:
        entry["launcher_entry"]["icon_path"] = icon
    return entry


def setup_itk_vtk_viewer():
    """Run the ITK/VTK Viewer web app via its npm CLI.

    The CLI's express server serves the app at the port root (main bundle is a
    relative src, so it works behind the proxy prefix) plus the process cwd at
    ``/data/``. The labextension's right-click command opens
    ``/itk-vtk-viewer/?image=<zarr-url>`` — the app loads remote OME-Zarr via
    its ``image`` query parameter.

    itk-vtk-viewer switches to ImJoy-plugin mode inside any iframe (window.self !== window.top) 
    and ignores URL params, hence open in new_browser_tab.
    """
    entry = {
        "command": [
            "itk-vtk-viewer",
            "--port", "{port}",
            "--server-only",
        ],
        "timeout": 30,
        "new_browser_tab": True,
        "launcher_entry": {"enabled": True, "title": "ITK/VTK Viewer"},
    }
    icon = _pkg_icon("itk-vtk-viewer.svg")
    if icon:
        entry["launcher_entry"]["icon_path"] = icon
    return entry

