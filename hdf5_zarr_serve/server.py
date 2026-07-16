"""Serve HDF5 CT reconstructions as Zarr-compatible HTTP endpoints.

The server holds no fixed source. Sources are registered at runtime by absolute
path via ``POST /open``, which returns an opaque handle used in the zarr URL:

    POST /open  {"path": "/abs/path/scan_recon.h5"}
      -> {"handle": "89f0adbeb…", "scan_url": "/<token>/<handle>/data.ome.zarr"}

    GET  /<token>/<handle>/data.ome.zarr/…   -> zarr v2 chunks/metadata

Chunk byte offsets are resolved on demand from the HDF5 chunk index (one
B-tree probe per chunk, cached) — nothing is pre-generated or copied.
Pyramid structure and pixel size are auto-detected from the HDF5 layout and
config heuristics (see hdf5_zarr_serve.lazy).


Deployment
----------
Authentication-agnostic — serves bytes, upstream layer handles HTTPS + auth:

    user -> auth layer (HTTPS + auth) -> hdf5-zarr-serve (bytes only)

hosted inside JupyterHub via jupyter-server-proxy;
"""

from __future__ import annotations

import argparse
import hashlib
import json as _json
import os
import threading
import traceback
from collections import OrderedDict

import anyio.to_thread
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from .config import load_config
from .lazy import LazyHdf5Mapper

_HDF5_EXTENSIONS = (".h5", ".hdf5", ".nxs")


# ── App factory ────────────────────────────────────────────────────────────────

def create_app(
    token: str = "",
    cors_origins: list[str] | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    Sources are registered at runtime via ``POST /open`` (by absolute path) and
    addressed thereafter by the opaque handle it returns. ``cors_origins`` of
    ``["*"]`` (default) permits any origin.
    """
    if cors_origins is None:
        cors_origins = ["*"]

    # Registry: LRU cache of handle -> mapper. Each open source keeps (lazily)
    # open HDF5 file handles, so cap it and evict the least-recently-used.
    _REGISTRY_MAX = int(os.environ.get("ZARR_REGISTRY_MAX", "4"))
    _registry: "OrderedDict[str, object]" = OrderedDict()
    _registry_paths: dict[str, str] = {}
    _registry_lock = threading.Lock()

    def register_source(source_path: str) -> str:
        """Load (if needed) and register an HDF5 file by absolute path; return its handle.

        Chunk offsets are resolved on demand from the HDF5 chunk index — no
        pre-built index of any kind.
        """
        abspath = os.path.abspath(os.path.expanduser(source_path))
        if not os.path.isfile(abspath):
            raise FileNotFoundError(abspath)
        if not abspath.lower().endswith(_HDF5_EXTENSIONS):
            raise ValueError(
                f"Unsupported file type: {os.path.basename(abspath)} — expected an HDF5 file "
                f"({', '.join(_HDF5_EXTENSIONS)})."
            )
        handle = hashlib.sha256(abspath.encode()).hexdigest()[:16]
        with _registry_lock:
            if handle in _registry:
                _registry.move_to_end(handle)  # mark most-recently-used
            else:
                mapper = LazyHdf5Mapper(abspath)
                print(f"[server] loaded {abspath} (lazy HDF5 mode)", flush=True)
                _registry[handle] = mapper
                _registry_paths[handle] = abspath
                # Evict least-recently-used beyond the cap; close its handles.
                while len(_registry) > _REGISTRY_MAX:
                    old_handle, old_mapper = _registry.popitem(last=False)
                    _registry_paths.pop(old_handle, None)
                    close = getattr(old_mapper, "close", None)
                    if callable(close):
                        close()
                    print(f"[server] evicted {old_handle} (registry cap {_REGISTRY_MAX})", flush=True)
        return handle

    def get_mapper(handle: str):
        with _registry_lock:
            mapper = _registry.get(handle)
            if mapper is not None:
                _registry.move_to_end(handle)  # a served request refreshes LRU order
            return mapper

    print("[server] sources are registered at runtime via POST /open", flush=True)

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _lifespan(_app):
        yield
        # Close every registered mapper's HDF5/file handles on shutdown.
        # Dangling h5py handles left to the GC can deadlock against h5py's
        # global lock when other threads (e.g. zarr's sync loop) trigger
        # collection — close deterministically instead.
        with _registry_lock:
            for mapper in _registry.values():
                close = getattr(mapper, "close", None)
                if callable(close):
                    close()
            _registry.clear()
            _registry_paths.clear()

    app = FastAPI(title="hdf5-zarr-serve", docs_url=None, redoc_url=None, lifespan=_lifespan)
    app.add_middleware(ProxyHeadersMiddleware, trusted_hosts="*")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_methods=["GET", "HEAD", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict:
        """Liveness probe — no auth required."""
        return {"status": "ok"}

    @app.post("/open")
    async def open_source(request: Request) -> dict:
        """Register a data source by absolute path; return an opaque handle + zarr URL.

        Body: {"path": "/abs/path/scan_recon.h5"} — chunk offsets are resolved
        lazily from the HDF5 chunk index. The server reads any file the
        invoking user can read (it runs as that user). Used by the viewer /
        the JupyterLab right-click action.

        No token is required to call /open: it's reachable only through the
        authenticated Jupyter proxy, and the returned ``scan_url`` already embeds
        the token, so the caller learns it transitively (the data routes still
        enforce it). This lets a browser extension open a source without knowing
        the per-session token in advance.
        """
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        path = (payload or {}).get("path", "")
        if not path:
            raise HTTPException(400, "Missing 'path'.")
        try:
            handle = await anyio.to_thread.run_sync(register_source, path)
        except FileNotFoundError:
            print(f"[server] REJECTED open {path}: file not found", flush=True)
            raise HTTPException(404, f"File not found: {path}")
        except ValueError as exc:  # unresolvable metadata, contiguous dataset, ...
            print(f"[server] REJECTED open {path}: {exc}", flush=True)
            raise HTTPException(400, str(exc))
        except Exception as exc:  # malformed HDF5, etc.
            print(f"[server] REJECTED open {path}: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            raise HTTPException(400, f"Could not open {os.path.basename(path)}: {exc}")
        tok = f"{token}/" if token else ""
        scan_url = f"/{tok}{handle}/data.ome.zarr"
        # Echo the ready-to-use URL to the server console so a CLI user sees the result
        host = request.headers.get("host", "")
        full = f"{request.url.scheme}://{host}{scan_url}" if host else scan_url
        print(f"[server] opened {os.path.basename(path)}: {full}", flush=True)
        return {"handle": handle, "scan_url": scan_url}

    @app.get("/{full_path:path}")
    def read_chunk(full_path: str) -> Response:
        if full_path in ("health", "open"):
            # belt-and-suspenders — FastAPI should route these before the catch-all
            return Response(status_code=404)

        # ── Auth ──────────────────────────────────────────────────────────────
        if token:
            prefix = token + "/"
            if not full_path.startswith(prefix):
                return Response(status_code=401)
            full_path = full_path[len(prefix):]

        # ── Handle (first segment) + zarr key ─────────────────────────────────
        parts = full_path.split("/", 1)
        handle = parts[0]
        remainder = parts[1] if len(parts) > 1 else ""

        if ".zarr/" in remainder:
            zarr_key = remainder.split(".zarr/", 1)[1]
        elif remainder.endswith(".zarr"):
            zarr_key = ""
        else:
            zarr_key = remainder

        if zarr_key in ("", "/"):
            zarr_key = ".zgroup"

        # ── Look up mapper ────────────────────────────────────────────────────
        m = get_mapper(handle)
        if m is None:
            return Response(
                status_code=404,
                content=f"Unknown handle: {handle!r}. Register the source via POST /open first.",
                media_type="text/plain",
            )

        # ── Serve chunk or metadata ───────────────────────────────────────────
        try:
            data = m[zarr_key]
        except KeyError:
            if zarr_key.endswith(".zattrs"):
                return Response(content=b"{}", media_type="application/json")
            read_chunk._miss_count = getattr(read_chunk, "_miss_count", 0) + 1
            if read_chunk._miss_count <= 20:
                print(f"[server] 404 {zarr_key!r}", flush=True)
            return Response(status_code=404)
        except Exception as exc:
            print(f"[server] ERROR serving {zarr_key!r}: {exc}", flush=True)
            traceback.print_exc()
            return Response(status_code=500, content=str(exc), media_type="text/plain")

        if isinstance(data, str):
            data = data.encode("utf-8")

        content_type = "application/json" if zarr_key.startswith(".z") else "application/octet-stream"
        return Response(content=data, media_type=content_type)

    return app


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(
        description="Serve chunked HDF5 files as a Zarr v2 HTTP endpoint. "
                    "Sources are opened at runtime by path via POST /open.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--host", default=None, help="Bind host (default: 0.0.0.0).")
    p.add_argument("--port", type=int, default=None, help="TCP port (default: 8000).")
    p.add_argument(
        "--token", default=os.environ.get("ZARR_TOKEN", ""),
        help="Access token prepended to every data-URL path. Also read from $ZARR_TOKEN.",
    )
    p.add_argument(
        "--cors_origins", default=None, metavar="ORIGINS",
        help="Comma-separated allowed CORS origins (default: *). Also read from $ZARR_CORS_ORIGINS.",
    )
    p.add_argument("--config", default=None, metavar="FILE", help="YAML config override file.")
    args = p.parse_args()

    config = load_config(args.config)
    server_cfg = config.get("server", {})

    host = args.host or server_cfg.get("default_host", "0.0.0.0")
    port = args.port or server_cfg.get("default_port", 8000)

    cors_str = args.cors_origins or os.environ.get("ZARR_CORS_ORIGINS", "")
    cors_origins = (
        [o.strip() for o in cors_str.split(",") if o.strip()]
        if cors_str else server_cfg.get("cors_origins", ["*"])
    )

    app = create_app(token=args.token, cors_origins=cors_origins)

    display_host = "localhost" if host in ("0.0.0.0", "::") else host
    open_url = f"http://{display_host}:{port}/open"
    if args.token:
        open_url += f"?token={args.token}"

    print(f"\n  health:  http://{display_host}:{port}/health", flush=True)
    print(f"\nPress Ctrl+C to stop.\n", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
