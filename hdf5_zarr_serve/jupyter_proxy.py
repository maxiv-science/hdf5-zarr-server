"""jupyter-server-proxy registration for hdf5-zarr-serve and the viewers.

Independent proxied apps, exposed via the ``jupyter_serverproxy_servers`` entry
points (see pyproject.toml). Inside a JupyterHub session they appear at:

  /user/<name>/zarr/             -> hdf5-zarr-serve, OME-Zarr over HTTP
  /user/<name>/volume-explorer/  -> the QIM volume-explorer static web app
  /user/<name>/neuroglancer/     -> the neuroglancer static client

"Opening" a dataset is just building a viewer URL that points at the zarr server
(the labextension or the status page does this).
"""
import os
import sys

_ICON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "status_page", "icons")


def default_port() -> int:
    """The session's zarr server port: fixed per user, so programs in the same session
    can read it directly on loopback instead of through the proxy. UID-derived so
    co-tenants on a node don't collide."""
    return 8200 + os.getuid() % 500


def setup_zarr():
    """hdf5-zarr-serve on loopback with no token: browser requests reach it through
    the proxy, which has already checked the Jupyter login.

    The launcher tile opens the server root, which serves the management page.
    jupyter-server-proxy starts and stops the process itself.
    """
    return {
        "command": ["hdf5-zarr-serve", "--host", "127.0.0.1", "--port", "{port}"],
        "port": default_port(),
        "timeout": 60,
        "new_browser_tab": False,
        "launcher_entry": {
            "enabled": True,
            "title": "HDF5-Zarr Server",
            "icon_path": os.path.join(_ICON_DIR, "zarr.svg"),
        },
    }


def _static_app(title: str, dist: str, icon: str) -> dict:
    """A prebuilt static web app (a directory with index.html), served by Python's
    stdlib HTTP server. Both viewers are built with relative asset paths, so they
    work under the proxy prefix unchanged; no Node is needed at runtime."""
    return {
        "command": [
            sys.executable, "-m", "http.server", "{port}",
            "--bind", "127.0.0.1",
            "--directory", dist,
        ],
        "timeout": 30,
        "new_browser_tab": False,
        "launcher_entry": {
            "enabled": True,
            "title": title,
            "icon_path": os.path.join(_ICON_DIR, icon),
        },
    }


def setup_volume_explorer():
    """The volume-explorer build (`npm run build-app` -> dist/app), baked into the image."""
    dist = os.environ.get("VOLUME_EXPLORER_DIST", "/opt/volume-explorer/dist/app")
    return _static_app("Volume Explorer", dist, "volume-explorer.svg")


def setup_neuroglancer():
    """The standalone neuroglancer client (`npm run build` -> dist/client).

    Not the client bundled in the `neuroglancer` pip wheel: that is the Python
    integration build, which expects the `neuroglancer.Viewer()` websocket server.
    All viewer state (data source, camera, shader) lives in the URL fragment.
    """
    dist = os.environ.get("NEUROGLANCER_DIST", "/opt/neuroglancer/dist/client")
    return _static_app("Neuroglancer", dist, "neuroglancer.svg")
