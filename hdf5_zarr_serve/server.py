"""Serve Kerchunk Parquet sidecars as Zarr-compatible HTTP endpoints.

The server holds no fixed source. Sidecars are registered at runtime by absolute
path via ``POST /open``, which returns an opaque handle used in the zarr URL:

    POST /open  {"path": "/abs/path/scan.zr.parquet"}
      -> {"handle": "89f0adbeb…", "scan_url": "/<token>/<handle>/data.ome.zarr"}

    GET  /<token>/<handle>/data.ome.zarr/…   -> zarr v2 chunks/metadata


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

import fsspec
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from .config import load_config


# ── Parquet mapper ─────────────────────────────────────────────────────────────

def _load_mapper(parquet_path: str, target_protocol: str):
    """Build a dict-like mapper from a Parquet Kerchunk sidecar."""
    df = pd.read_parquet(parquet_path, engine="pyarrow")
    sidecar_dir = os.path.dirname(os.path.abspath(parquet_path))

    if "path" in df.columns and target_protocol == "file":
        cats = df["path"].cat.categories if hasattr(df["path"], "cat") else df["path"].dropna().unique()
        new_cats: list[str] = []
        for p in (cats.categories if hasattr(cats, "categories") else cats):
            if p is None:
                new_cats.append(p)
                continue
            resolved = p if os.path.isabs(p) else os.path.normpath(os.path.join(sidecar_dir, p))
            new_cats.append(resolved)
        if hasattr(df["path"], "cat"):
            mapping = dict(zip(df["path"].cat.categories, new_cats))
            df["path"] = df["path"].map(mapping).astype("category")

    target_fs = fsspec.filesystem(target_protocol)

    class ParquetMapper:
        def __init__(self) -> None:
            self._index = df.set_index("key")
            self._fds: dict[str, int] = {}          # local files: raw fd, os.pread
            self._handles: dict[str, object] = {}   # remote protocols: fsspec + lock
            self._locks: dict[str, threading.Lock] = {}
            self._meta_lock = threading.Lock()
            self._local = target_protocol == "file"

        def _get_fd(self, path: str) -> int:
            with self._meta_lock:
                fd = self._fds.get(path)
                if fd is None:
                    fd = os.open(path, os.O_RDONLY)
                    self._fds[path] = fd
                return fd

        def _get_handle_and_lock(self, path: str):
            with self._meta_lock:
                if path not in self._handles:
                    self._handles[path] = target_fs.open(path, "rb")
                    self._locks[path] = threading.Lock()
                return self._handles[path], self._locks[path]

        def __getitem__(self, key: str) -> bytes:
            try:
                row = self._index.loc[key]
            except KeyError:
                raise KeyError(key)
            raw = row["raw"]
            if pd.notna(raw):
                return raw.encode("utf-8") if isinstance(raw, str) else raw
            path, offset, length = row["path"], int(row["offset"]), int(row["length"])
            if self._local:
                # pread is a positional read on a shared fd — thread-safe with no
                # lock and no seek, so concurrent chunk requests hit the filesystem
                # in parallel instead of serializing on one handle.
                return os.pread(self._get_fd(path), length, offset)
            fh, lock = self._get_handle_and_lock(path)
            with lock:
                fh.seek(offset)
                return fh.read(length)

        def close(self) -> None:
            """Close all open HDF5 file handles."""
            with self._meta_lock:
                for fd in self._fds.values():
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                self._fds.clear()
                for fh in self._handles.values():
                    try:
                        fh.close()
                    except Exception:
                        pass
                self._handles.clear()

    return ParquetMapper()


def _log_mapper(mapper, parquet_path: str, target_protocol: str) -> None:
    """Print startup diagnostics for a loaded mapper."""
    df_paths = (
        mapper._index["path"].cat.categories
        if hasattr(mapper._index["path"], "cat")
        else mapper._index["path"].dropna().unique()
    )
    for p in df_paths:
        exists = os.path.isfile(p) if target_protocol == "file" else True
        print(f"[server] {'OK  ' if exists else 'MISS'} {p}", flush=True)
    print(f"[server] loaded {parquet_path}  refs={len(mapper._index)}", flush=True)
    for key in sorted(k for k in mapper._index.index if k.endswith("/.zarray")):
        try:
            za = _json.loads(mapper[key])
            print(
                f"[server]   {key}: shape={za.get('shape')} chunks={za.get('chunks')} dtype={za.get('dtype')}",
                flush=True,
            )
        except Exception:
            pass


# ── App factory ────────────────────────────────────────────────────────────────

def create_app(
    target_protocol: str = "file",
    token: str = "",
    cors_origins: list[str] | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    Sidecars are registered at runtime via ``POST /open`` (by absolute path) and
    addressed thereafter by the opaque handle it returns. ``cors_origins`` of
    ``["*"]`` (default) permits any origin.
    """
    if cors_origins is None:
        cors_origins = ["*"]

    # Registry: LRU cache of handle -> mapper. Each open sidecar keeps its ref-table
    # in RAM and (lazily) open HDF5 file handles, so cap it and evict the least-recently-used.
    _REGISTRY_MAX = int(os.environ.get("ZARR_REGISTRY_MAX", "4"))
    _registry: "OrderedDict[str, object]" = OrderedDict()
    _registry_paths: dict[str, str] = {}
    _registry_lock = threading.Lock()

    def register_sidecar(parquet_path: str) -> str:
        """Load (if needed) and register a sidecar by absolute path; return its handle."""
        abspath = os.path.abspath(os.path.expanduser(parquet_path))
        if not os.path.isfile(abspath):
            raise FileNotFoundError(abspath)
        handle = hashlib.sha256(abspath.encode()).hexdigest()[:16]
        with _registry_lock:
            if handle in _registry:
                _registry.move_to_end(handle)  # mark most-recently-used
            else:
                mapper = _load_mapper(abspath, target_protocol)
                _log_mapper(mapper, abspath, target_protocol)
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

    print("[server] sidecars are registered at runtime via POST /open", flush=True)

    app = FastAPI(title="hdf5-zarr-serve", docs_url=None, redoc_url=None)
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
    async def open_sidecar(request: Request) -> dict:
        """Register a sidecar by absolute path; return an opaque handle + zarr URL.

        Body: {"path": "/abs/path/scan.zr.parquet"}. The server reads any file the
        invoking user can read (it runs as that user). Used by the viewer / the
        JupyterLab right-click action.

        No token is required to call /open: it's reachable only through the
        authenticated Jupyter proxy, and the returned ``scan_url`` already embeds
        the token, so the caller learns it transitively (the data routes still
        enforce it). This lets a browser extension open a sidecar without knowing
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
            handle = register_sidecar(path)
        except FileNotFoundError:
            raise HTTPException(404, f"Sidecar not found: {path}")
        except Exception as exc:  # malformed parquet, etc.
            raise HTTPException(400, f"Could not open sidecar: {exc}")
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
                content=f"Unknown handle: {handle!r}. Register the sidecar via POST /open first.",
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
        description="Serve Kerchunk Parquet sidecars as a Zarr v2 HTTP endpoint. "
                    "Sidecars are opened at runtime by path via POST /open.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--host", default=None, help="Bind host (default: 0.0.0.0).")
    p.add_argument("--port", type=int, default=None, help="TCP port (default: 8000).")
    p.add_argument(
        "--target_protocol", default="file",
        help="fsspec protocol for HDF5 files (default: file).",
    )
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

    app = create_app(args.target_protocol, token=args.token, cors_origins=cors_origins)

    display_host = "localhost" if host in ("0.0.0.0", "::") else host
    open_url = f"http://{display_host}:{port}/open"
    if args.token:
        open_url += f"?token={args.token}"

    print(f"\n  health:  http://{display_host}:{port}/health", flush=True)
    print(f"\nPress Ctrl+C to stop.\n", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
