"""Serve HDF5 CT reconstructions as Zarr-compatible HTTP endpoints, and Zarr stores
already on disk as they are.

The server holds no fixed source. A source's URL is its real absolute path (symlinks
resolved), plus ``.ome.zarr`` for an HDF5 file. A source is opened on the first request
for it, so the URL works whenever it is readable, also after a restart or a close:

    GET  /[<token>/]abs/path/scan_recon.h5.ome.zarr/…   -> Zarr v3 / OME-Zarr 0.5 metadata and chunks
    GET  /[<token>/]abs/path/volume.zarr/…              -> the store's files, with byte ranges

``POST /open`` opens a source ahead of time (and reports problems with it), returning
its URL and a handle, which the status page uses to address it:

    POST /open  {"path": "/abs/path/scan_recon.h5"}
      -> {"handle": "89f0adbeb…", "scan_url": "/<token>/abs/path/scan_recon.h5.ome.zarr"}

The server only serves bytes; an upstream layer (JupyterHub's proxy, or a reverse
proxy) handles HTTPS and authentication.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import os
import re
import threading
import traceback
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from urllib.parse import quote

import anyio.to_thread
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from . import chunk_index
from .config import load_config
from .hdf5_store import Hdf5Store

_HDF5_EXTENSIONS = (".h5", ".hdf5", ".nxs")
_STORE_SUFFIX = ".ome.zarr"  # appended to an HDF5 file's path to give its store URL
_ZARR_SUFFIX = ".zarr"  # a Zarr store on disk is a folder named like this
_ZARR_METADATA = ("zarr.json", ".zgroup", ".zarray")  # one of these marks a folder as a Zarr store
_STATUS_PAGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "status_page")

# Each open source holds file handles; beyond this many, the least recently used is closed.
_MAX_OPEN = 4
# Recent activity kept for the status page, which has no log file to read.
_MAX_EVENTS = 200
# Paths of the API routes; the data catch-all route answers 404 for other methods on them.
_API_PATHS = ("health", "open", "update", "files", "close", "status", "events")
_SETTING_KEYS = ("target_chunk_mb", "pixel_size_um", "data_path")


def _body_doc(schema: dict, example: dict) -> dict:
    """openapi_extra describing a route's JSON body, for the /docs page. The routes read
    and check their bodies themselves, so this documents without changing what they accept."""
    return {"requestBody": {"required": True, "content": {"application/json": {
        "schema": {"type": "object", **schema}, "example": example,
    }}}}


_PATH_DOC = {"type": "string", "description": "Absolute path of an HDF5 file or a .zarr folder."}
_HANDLE_DOC = {"type": "string", "description": "The handle /open returned (instead of path)."}
_OPEN_DOC = _body_doc({"properties": {"path": _PATH_DOC}, "required": ["path"]},
                      {"path": "/data/visitors/danmax/scan-0470/scan-0470_dxchange_recon.h5"})
_UPDATE_DOC = _body_doc({"properties": {
    "path": _PATH_DOC,
    "handle": _HANDLE_DOC,
    "target_chunk_mb": {"type": ["number", "null"],
                        "description": "Aggregate stored chunks into served chunks of about this "
                                       "size (MB); null turns it off."},
    "pixel_size_um": {"type": ["number", "null"],
                      "description": "Voxel size in µm; null auto-detects it."},
    "data_path": {"type": ["string", "null"],
                  "description": "HDF5 dataset to serve; null auto-detects it."},
}}, {"path": "/data/visitors/danmax/scan-0470/scan-0470_dxchange_recon.h5", "target_chunk_mb": 8})
_CLOSE_DOC = _body_doc({"properties": {"handle": _HANDLE_DOC, "path": _PATH_DOC}},
                       {"path": "/data/visitors/danmax/scan-0470/scan-0470_dxchange_recon.h5"})


# ── Sources ────────────────────────────────────────────────────────────────────

class ZarrDirectory:
    """A Zarr store already on disk, served file by file. It has no settings and holds no open files."""

    warnings: list = []

    def __init__(self, path: str):
        self.path = path

    def info(self) -> dict:
        return {}

    def level_summary(self) -> list:
        return []

    def close(self) -> None:
        pass


def _handle_for(abspath: str) -> str:
    return hashlib.sha256(abspath.encode()).hexdigest()[:16]


def _real_path(path: str) -> str:
    """Symlinks resolved, so a source has one path, handle and URL however it was reached."""
    return os.path.realpath(os.path.expanduser(path))


def _validate_path(source_path: str) -> str:
    abspath = _real_path(source_path)
    if os.path.isdir(abspath) and abspath.lower().endswith(_ZARR_SUFFIX):
        if not any(os.path.isfile(os.path.join(abspath, name)) for name in _ZARR_METADATA):
            raise ValueError(f"Not a Zarr store: {os.path.basename(abspath)} has no zarr.json.")
        return abspath
    if not os.path.isfile(abspath):
        raise FileNotFoundError(abspath)
    if not abspath.lower().endswith(_HDF5_EXTENSIONS):
        raise ValueError(
            f"Unsupported file type: {os.path.basename(abspath)} — expected an HDF5 file "
            f"({', '.join(_HDF5_EXTENSIONS)}) or a {_ZARR_SUFFIX} folder."
        )
    return abspath


def _split_store_path(path: str) -> tuple[str, str] | None:
    """Source path and key of a data URL path: 'abs/path/scan.h5.ome.zarr/<key>' ->
    ('/abs/path/scan.h5', '<key>'), 'abs/path/volume.zarr/<key>' -> ('/abs/path/volume.zarr',
    '<key>'). None if no path segment ends in .zarr."""
    hdf5_suffixes = tuple(ext + _STORE_SUFFIX for ext in _HDF5_EXTENSIONS)
    parts = path.split("/")
    for i, part in enumerate(parts):
        if part.lower().endswith(_ZARR_SUFFIX):
            store = "/" + "/".join(parts[: i + 1])
            key = "/".join(parts[i + 1:])
            if part.lower().endswith(hdf5_suffixes) and not os.path.isdir(store):
                return store[: -len(_STORE_SUFFIX)], key
            return store, key
    return None


class _Registry:
    """The open sources, keyed by handle (sha256 of the real path), least recently used
    first. A file has exactly one entry; its settings are changed in place by /update."""

    def __init__(self, log, prefetch_index: bool, default_target_mb: float):
        self._log = log
        self._prefetch_index = prefetch_index
        self._default_target_mb = default_target_mb
        # handle -> (source, settings)
        self._entries: OrderedDict[str, tuple[object, dict]] = OrderedDict()
        self._lock = threading.Lock()

    def _build(self, settings: dict):
        if os.path.isdir(settings["path"]):
            return ZarrDirectory(settings["path"])
        pixel_um = settings.get("pixel_size_um")
        store = Hdf5Store(
            settings["path"],
            data_path=settings.get("data_path") or None,
            pixel_size=pixel_um * 1e-6 if pixel_um else None,
            target_chunk_bytes=int(round((settings.get("target_chunk_mb") or 0) * 1024 * 1024)),
        )
        if self._prefetch_index:
            store.start_index_prefetch()
        return store

    def open(self, source_path: str, updates: dict | None = None) -> str:
        """Open a source by path and return its handle.

        ``updates is None`` (/open): open with default settings if not open yet,
        else just mark it recently used. ``updates`` a dict (/update): merge those
        keys into the current settings and rebuild the source in place (same handle,
        same URL).
        """
        abspath = _validate_path(source_path)
        if updates is not None and os.path.isdir(abspath):
            raise ValueError("Settings apply to HDF5 files only; a Zarr store is served as it is.")
        handle = _handle_for(abspath)
        with self._lock:
            entry = self._entries.get(handle)
            if updates is None and entry is not None:
                self._entries.move_to_end(handle)
                return handle

            settings = dict(entry[1]) if entry else {
                "target_chunk_mb": self._default_target_mb or None,
                "pixel_size_um": None,
                "data_path": None,
            }
            settings["path"] = abspath
            settings.update(updates or {})
            source = self._build(settings)  # may raise (bad file / no servable level)
            if entry is not None:
                entry[0].close()
            self._entries[handle] = (source, settings)
            self._entries.move_to_end(handle)
            # An /update rebuild is logged by the /update handler, with the changes
            if not (updates and entry is not None):
                kind = "Zarr store" if isinstance(source, ZarrDirectory) else "HDF5"
                self._log(f"{'reloaded' if entry else 'loaded'} {abspath} ({kind})")
            for w in source.warnings:
                self._log(f"{os.path.basename(abspath)}: {w}", level="warning")
            while len(self._entries) > _MAX_OPEN:
                _, (old, old_settings) = self._entries.popitem(last=False)
                old.close()
                self._log(f"evicted {old_settings['path']} (registry cap {_MAX_OPEN})")
        return handle

    def get(self, handle: str):
        """The open source for a handle (marking it recently used), or None."""
        with self._lock:
            entry = self._entries.get(handle)
            if entry is None:
                return None
            self._entries.move_to_end(handle)
            return entry[0]

    def settings(self, handle: str) -> dict | None:
        with self._lock:
            entry = self._entries.get(handle)
            return dict(entry[1]) if entry else None

    def items(self) -> list[tuple[str, object, dict]]:
        """(handle, source, settings) of every open source, least recently used first."""
        with self._lock:
            return [(h, src, dict(s)) for h, (src, s) in self._entries.items()]

    def close(self, handle: str) -> str | None:
        """Close a source; its path, or None if it was not open."""
        with self._lock:
            entry = self._entries.pop(handle, None)
        if entry is None:
            return None
        entry[0].close()
        return entry[1]["path"]

    def close_all(self) -> None:
        # Close deterministically: dangling h5py handles left to the GC can deadlock
        # against h5py's global lock when another thread triggers collection.
        with self._lock:
            for source, _ in self._entries.values():
                source.close()
            self._entries.clear()


# ── Responses ──────────────────────────────────────────────────────────────────

# "bytes=-N-<anything>": what zarrita sends for the last N bytes of a file whose size it read as 0
_ZERO_SIZE_SUFFIX_RANGE = re.compile(rb"bytes=-(\d+)-.*")


class _StoreFileResponse(FileResponse):
    """FileResponse that reads "bytes=-N-…" as the last N bytes ("bytes=-N").

    zarrita (used by Volume Explorer) reads a shard's index by asking HEAD for the
    file size, then requesting bytes=<size - N>-<…>. jupyter-server-proxy answers
    HEAD with Content-Length: 0, so the request arrives as e.g. bytes=-8196--8197.
    """

    async def __call__(self, scope, receive, send):
        headers = []
        for name, value in scope["headers"]:
            match = _ZERO_SIZE_SUFFIX_RANGE.fullmatch(value) if name == b"range" else None
            headers.append((name, b"bytes=-" + match.group(1) if match else value))
        await super().__call__({**scope, "headers": headers}, receive, send)


def _store_file(store: str, key: str) -> Response:
    """A file of a Zarr store on disk. FileResponse answers HEAD with the size and serves
    byte ranges, which readers use to fetch single chunks out of shard files."""
    parts = key.split("/")
    target = os.path.join(store, *parts)
    if any(part in ("", ".", "..") for part in parts) or not os.path.isfile(target):
        return Response(status_code=404)
    is_meta = parts[-1] in _ZARR_METADATA + (".zattrs",)
    return _StoreFileResponse(
        target,
        media_type="application/json" if is_meta else "application/octet-stream",
        # Stores such as InSegt3D's masks change while open, so a cached copy must be rechecked
        headers={"Cache-Control": "no-cache"},
    )


def _status_html() -> str:
    """The management page, with its CSS/JS hrefs pointing at the /status-assets mount.

    The page is served at /, /status and both again behind a proxy prefix, so the hrefs
    are "./status-assets/…" (relative, so a proxy prefix works). Each carries a hash of
    the file's content, so a changed asset gets a new URL that no cache has seen.
    """
    def versioned(name: str) -> str:
        with open(os.path.join(_STATUS_PAGE_DIR, name), "rb") as f:
            return f"./status-assets/{name}?v={hashlib.sha256(f.read()).hexdigest()[:8]}"

    with open(os.path.join(_STATUS_PAGE_DIR, "status.html")) as f:
        html = f.read()
    return (html.replace('href="status.css"', f'href="{versioned("status.css")}"')
                .replace('src="status.js"', f'src="{versioned("status.js")}"'))


async def _json_body(request: Request) -> dict:
    """The request's JSON object, or {} if it has none."""
    try:
        payload = await request.json()
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


# ── App ────────────────────────────────────────────────────────────────────────

def create_app(
    token: str = "",
    cors_origins: list[str] | None = None,
    prefetch_index: bool = True,
) -> FastAPI:
    """Build the FastAPI app.

    ``token`` (optional) must prefix every data URL path. ``cors_origins`` of
    ``["*"]`` (default) permits any origin. ``prefetch_index`` builds every level's
    chunk index in the background after a file opens, coarsest first, so zooming in
    rarely waits on a cold index; turn it off on slow storage such as a WebDAV mount.
    """
    events: deque = deque(maxlen=_MAX_EVENTS)

    def log(message: str, level: str = "info") -> None:
        print(f"[server] {message}", flush=True)
        events.append({
            "time": datetime.datetime.now().strftime("%H:%M:%S"),
            "level": level,
            "message": message,
        })

    registry = _Registry(
        log,
        prefetch_index=prefetch_index,
        # Deployment-wide default for chunk aggregation (MB); 0 = off. /update overrides per file.
        default_target_mb=float(os.environ.get("HDF5_ZARR_TARGET_CHUNK_MB", "0") or 0),
    )

    def scan_url(path: str) -> str:
        """Root URL of a source: /[<token>/]<absolute path>, plus .ome.zarr for an HDF5 file."""
        tok = f"{token}/" if token else ""
        suffix = "" if path.lower().endswith(_ZARR_SUFFIX) else _STORE_SUFFIX
        return f"/{tok}{quote(path.lstrip('/'))}{suffix}"

    async def open_or_400(verb: str, path: str, updates: dict | None = None) -> str:
        """Open (or update) a source in a worker thread; any failure becomes an HTTP error."""
        try:
            return await anyio.to_thread.run_sync(registry.open, path, updates)
        except FileNotFoundError:
            log(f"REJECTED {verb} {path}: file not found", level="error")
            raise HTTPException(404, f"File not found: {path}")
        except ValueError as exc:  # unsupported type, unresolvable metadata, bad setting, ...
            log(f"REJECTED {verb} {path}: {exc}", level="error")
            raise HTTPException(400, str(exc))
        except Exception as exc:  # malformed HDF5, etc.
            log(f"REJECTED {verb} {path}: {type(exc).__name__}: {exc}", level="error")
            traceback.print_exc()
            raise HTTPException(400, f"Could not {verb} {os.path.basename(path)}: {exc}")

    @asynccontextmanager
    async def lifespan(_app):
        yield
        registry.close_all()
        chunk_index.shutdown()

    app = FastAPI(
        title="hdf5-zarr-serve",
        # /docs is served below with relative URLs, so it also works behind a proxy prefix
        docs_url=None,
        redoc_url=None,
        servers=[{"url": "."}],  # "Try it out" calls the API next to openapi.json
        lifespan=lifespan,
    )
    app.add_middleware(ProxyHeadersMiddleware, trusted_hosts="*")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["*"],
        allow_methods=["GET", "HEAD", "OPTIONS"],
        allow_headers=["*"],
    )
    # The management page's CSS/JS, under a prefix the data catch-all route does not match.
    app.mount("/status-assets", StaticFiles(directory=_STATUS_PAGE_DIR), name="status-assets")
    status_html = _status_html()

    @app.get("/health")
    def health() -> dict:
        """Liveness probe — no auth required."""
        return {"status": "ok"}

    @app.get("/docs", include_in_schema=False)
    def api_docs() -> Response:
        return get_swagger_ui_html(openapi_url="openapi.json", title="hdf5-zarr-serve API")

    @app.post("/open", openapi_extra=_OPEN_DOC)
    async def open_source(request: Request) -> dict:
        """Open a source by absolute path: {"path": "/abs/path/scan_recon.h5"} or
        {"path": "/abs/path/volume.zarr"}. Returns its handle, URL and any warnings.

        Needs no token: it is reachable only through the authenticated proxy, and the
        returned ``scan_url`` carries the token, which the data routes check.
        """
        path = (await _json_body(request)).get("path", "")
        if not path:
            raise HTTPException(400, "Missing 'path'.")
        handle = await open_or_400("open", path)
        url = scan_url(registry.settings(handle)["path"])
        host = request.headers.get("host", "")
        log(f"opened {os.path.basename(path)}: "
            + (f"{request.url.scheme}://{host}{url}" if host else url))
        return {"handle": handle, "scan_url": url, "warnings": list(registry.get(handle).warnings)}

    @app.get("/files")
    def list_files() -> dict:
        """The open sources, least recently used first, with their settings and levels."""
        return {"files": [
            {
                "handle": handle,
                "kind": "zarr" if isinstance(source, ZarrDirectory) else "hdf5",
                "path": settings["path"],
                "scan_url": scan_url(settings["path"]),
                "warnings": list(source.warnings),
                "settings": {k: settings.get(k) for k in _SETTING_KEYS},
                "info": source.info(),
                "levels": source.level_summary(),
            }
            for handle, source, settings in registry.items()
        ]}

    @app.post("/update", openapi_extra=_UPDATE_DOC)
    async def update_source(request: Request) -> dict:
        """Change a file's settings in place (same handle and URL), opening it if needed.

        Body: {"path" | "handle", target_chunk_mb?, pixel_size_um?, data_path?}. Only
        the keys present change; null resets one to off / auto-detect.
        """
        payload = await _json_body(request)
        path = payload.get("path", "")
        if not path:
            path = (registry.settings(payload.get("handle", "")) or {}).get("path", "")
        if not path:
            raise HTTPException(400, "Missing 'path' (or a known 'handle').")
        updates = {k: payload[k] for k in _SETTING_KEYS if k in payload}
        for key, meaning in (("target_chunk_mb", "disable"), ("pixel_size_um", "auto-detect")):
            value = updates.get(key)
            if value is not None and (not isinstance(value, (int, float)) or value <= 0):
                raise HTTPException(400, f"{key} must be a positive number (or null to {meaning}).")
        handle = await open_or_400("update", path, updates)
        log(f"updated {os.path.basename(path)}: {updates or '(rebuild)'}")
        return {
            "handle": handle,
            "scan_url": scan_url(registry.settings(handle)["path"]),
            "warnings": list(registry.get(handle).warnings),
        }

    @app.get("/events")
    def list_events() -> dict:
        """Recent activity (opens, closes, warnings, rejections), oldest first: the
        status page's substitute for a log file."""
        return {"events": list(events)}

    @app.post("/close", openapi_extra=_CLOSE_DOC)
    async def close_source(request: Request) -> dict:
        """Close a source and free its file handles; a later request for its URL opens it
        again. Body: {"handle": "…"} or {"path": "/abs/…"}."""
        payload = await _json_body(request)
        handle = payload.get("handle", "")
        if not handle:
            path = payload.get("path", "")
            if not path:
                raise HTTPException(400, "Missing 'handle' or 'path'.")
            handle = _handle_for(_real_path(path))
        path = registry.close(handle)
        if path is None:
            raise HTTPException(404, f"Unknown handle: {handle}")
        log(f"closed {path}")
        return {"closed": True, "handle": handle, "path": path}

    @app.get("/status")
    def status_page() -> Response:
        """Management page: the open sources with links into the viewers, settings,
        a close button, and recent activity."""
        return Response(content=status_html, media_type="text/html",
                        headers={"Cache-Control": "no-store"})

    @app.api_route("/{full_path:path}", methods=["GET", "HEAD"], summary="Store data")
    def read_chunk(full_path: str) -> Response:
        """Zarr metadata and chunks of a source, opening it on first request:
        ``[<token>/]<absolute path of an HDF5 file>.ome.zarr/<key>`` or
        ``[<token>/]<absolute path of a Zarr store>.zarr/<key>``, where key is e.g.
        ``zarr.json``, ``0/zarr.json`` or ``0/c/1/2/3``."""
        if full_path == "":
            # The server root (the launcher tile at /user/<name>/zarr/) shows the status page
            return status_page()
        if full_path in _API_PATHS:  # e.g. GET /open: the API routes take other methods
            return Response(status_code=404)
        if token:
            if not full_path.startswith(token + "/"):
                return Response(status_code=401)
            full_path = full_path[len(token) + 1:]

        found = _split_store_path(full_path)
        if found is None:
            return Response(
                status_code=404,
                content=f"Not a store URL: expected /<absolute path of an HDF5 file>{_STORE_SUFFIX}/… "
                        f"or /<absolute path of a Zarr store>{_ZARR_SUFFIX}/…",
                media_type="text/plain",
            )
        source_path, key = found
        key = key or "zarr.json"

        # The source, opening it if it isn't open
        handle = _handle_for(os.path.realpath(source_path))
        source = registry.get(handle)
        if source is None:
            try:
                handle = registry.open(source_path)
            except FileNotFoundError:
                return Response(status_code=404, content=f"File not found: {source_path}",
                                media_type="text/plain")
            except Exception as exc:  # not HDF5, unresolvable metadata, malformed file, ...
                log(f"REJECTED open {source_path}: {type(exc).__name__}: {exc}", level="error")
                return Response(status_code=400, media_type="text/plain",
                                content=f"Could not open {os.path.basename(source_path)}: {exc}")
            source = registry.get(handle)
            if source is None:  # closed again by other files opening meanwhile
                return Response(status_code=503, content="Too many files open, retry.",
                                media_type="text/plain")

        if isinstance(source, ZarrDirectory):
            return _store_file(source.path, key)
        try:
            data = source[key]
        except KeyError:  # not stored: the reader uses the fill value
            return Response(status_code=404)
        except Exception as exc:
            print(f"[server] ERROR serving {key!r}: {exc}", flush=True)
            traceback.print_exc()
            return Response(status_code=500, content=str(exc), media_type="text/plain")
        is_meta = key.rsplit("/", 1)[-1] == "zarr.json"
        return Response(content=data,
                        media_type="application/json" if is_meta else "application/octet-stream")

    print("[server] sources are registered at runtime via POST /open", flush=True)
    return app


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(
        description="Serve chunked HDF5 files as a Zarr v3 HTTP endpoint. "
                    "Sources are opened at runtime by path via POST /open.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--host", default="127.0.0.1",
                   help="Bind host (default: 127.0.0.1, this machine only; 0.0.0.0 for all interfaces).")
    p.add_argument("--port", type=int, default=8000, help="TCP port (default: 8000).")
    p.add_argument(
        "--token", default=os.environ.get("ZARR_TOKEN", ""),
        help="Access token prepended to every data-URL path. Also read from $ZARR_TOKEN.",
    )
    p.add_argument(
        "--cors_origins", default="*", metavar="ORIGINS",
        help="Comma-separated allowed CORS origins (default: *).",
    )
    p.add_argument(
        "--no-index-prefetch", action="store_true",
        help="Don't build every level's chunk index in the background after a file opens "
             "(for slow storage such as a WebDAV mount).",
    )
    p.add_argument("--config", default=None, metavar="FILE",
                   help="YAML file overriding the HDF5 detection rules in defaults.yaml.")
    args = p.parse_args()

    if args.config:
        load_config(args.config)  # becomes the configuration every file is opened with
    app = create_app(
        token=args.token,
        cors_origins=[o.strip() for o in args.cors_origins.split(",") if o.strip()],
        prefetch_index=not args.no_index_prefetch,
    )
    display_host = "localhost" if args.host in ("0.0.0.0", "::") else args.host
    print(f"\n  health:  http://{display_host}:{args.port}/health", flush=True)
    print("\nPress Ctrl+C to stop.\n", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
