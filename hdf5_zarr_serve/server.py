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


Chunk byte offsets come from each subfile's HDF5 chunk index, read whole in
one pass on first use and cached on disk (see hdf5_zarr_serve.chunk_index) —
no data is pre-generated or copied.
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
import datetime
import hashlib
import json as _json
import os
import re
import threading
import traceback
from collections import OrderedDict, deque
from urllib.parse import quote

import anyio.to_thread
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from . import chunk_index
from .config import load_config
from .lazy import LazyHdf5Mapper

_HDF5_EXTENSIONS = (".h5", ".hdf5", ".nxs")
_STORE_SUFFIX = ".ome.zarr"  # appended to an HDF5 file's path to give its store URL
_ZARR_SUFFIX = ".zarr"  # a Zarr store on disk is a folder named like this
_ZARR_METADATA = ("zarr.json", ".zgroup", ".zarray")  # one of these marks a folder as a Zarr store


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


class ZarrDirectory:
    """A Zarr store already on disk, served file by file. It has no settings and holds no open files."""

    warnings: list = []

    def __init__(self, path: str):
        self.path = path

    def close(self) -> None:
        pass
_STATUS_PAGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "status_page")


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
    # Per-handle registration settings (path + tunables), same lifecycle as the
    # mapper (dropped on evict/close). The handle is sha256(path) only, so a file
    # has exactly one registration; its tunables are changed in place via /update.
    _registry_settings: dict[str, dict] = {}
    _registry_lock = threading.Lock()

    # Deployment-wide default chunk-aggregation target (MB); 0 = off (the default).
    # /open uses it; /update overrides per file. See LazyHdf5Mapper target_chunk_bytes.
    _DEFAULT_TARGET_MB = float(os.environ.get("HDF5_ZARR_TARGET_CHUNK_MB", "0") or 0)

    # Build every level's chunk index in the background right after /open
    # (coarsest first), so zooming in rarely waits on a cold index. See chunk_index.
    _PREFETCH_INDEX = os.environ.get("HDF5_ZARR_PREFETCH_INDEX", "1").lower() not in (
        "0", "off", "false", "no",
    )

    # Recent-activity ring buffer for the /status page — this process has no
    # log file of its own (stdout goes to the Jupyter server's log, which this
    # sibling process can't read back), so opens/closes/warnings/rejections
    # are also kept here for the page to poll via /events.
    _EVENTS_MAX = int(os.environ.get("ZARR_EVENTS_MAX", "200"))
    _events: deque = deque(maxlen=_EVENTS_MAX)

    def _log(message: str, level: str = "info") -> None:
        print(f"[server] {message}", flush=True)
        _events.append({
            "time": datetime.datetime.now().strftime("%H:%M:%S"),
            "level": level,
            "message": message,
        })

    def _handle_for(abspath: str) -> str:
        return hashlib.sha256(abspath.encode()).hexdigest()[:16]

    def _scan_url(handle: str) -> str:
        """Root URL of a registered source: /[<token>/]<absolute path>, plus .ome.zarr for an HDF5 file."""
        path = _registry_settings[handle]["path"]
        tok = f"{token}/" if token else ""
        suffix = "" if path.lower().endswith(_ZARR_SUFFIX) else _STORE_SUFFIX
        return f"/{tok}{quote(path.lstrip('/'))}{suffix}"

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

    def _validate_path(source_path: str) -> str:
        # Symlinks resolved, so a source has one path, handle and URL however it was reached
        abspath = os.path.realpath(os.path.expanduser(source_path))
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

    def _build_mapper(settings: dict):
        if os.path.isdir(settings["path"]):
            return ZarrDirectory(settings["path"])
        target_bytes = int(round((settings.get("target_chunk_mb") or 0) * 1024 * 1024))
        pixel_um = settings.get("pixel_size_um")
        pixel_m = pixel_um * 1e-6 if pixel_um else None
        mapper = LazyHdf5Mapper(
            settings["path"],
            data_path=settings.get("data_path") or None,
            pixel_size=pixel_m,
            target_chunk_bytes=target_bytes,
        )
        if _PREFETCH_INDEX:
            mapper.start_index_prefetch()
        return mapper

    def register_source(source_path: str, updates: dict | None = None) -> str:
        """Register an HDF5 file by absolute path; return its handle.

        ``updates is None`` — /open semantics: register with defaults if absent,
        else just touch (LRU) and keep the current registration as-is.
        ``updates`` a dict — /update semantics: merge those keys into the current
        settings and REBUILD the mapper in place (same handle, same URL). Keys:
        target_chunk_mb, pixel_size_um, data_path. A file has one registration
        (handle = sha256(path)); settings are its only mutable state.
        """
        abspath = _validate_path(source_path)
        if updates is not None and os.path.isdir(abspath):
            raise ValueError("Settings apply to HDF5 files only; a Zarr store is served as it is.")
        handle = _handle_for(abspath)
        with _registry_lock:
            if updates is None and handle in _registry:
                _registry.move_to_end(handle)  # touch; keep existing settings
                return handle

            prev = _registry_settings.get(handle) or {
                "path": abspath,
                "target_chunk_mb": _DEFAULT_TARGET_MB or None,
                "pixel_size_um": None,
                "data_path": None,
            }
            settings = dict(prev)
            settings["path"] = abspath
            if updates:
                settings.update(updates)  # only keys present in `updates` change

            mapper = _build_mapper(settings)  # may raise (bad file / no servable level)
            old = _registry.get(handle)
            if old is not None and old is not mapper:
                close = getattr(old, "close", None)
                if callable(close):
                    close()
            is_reload = handle in _registry
            _registry[handle] = mapper
            _registry.move_to_end(handle)
            _registry_settings[handle] = settings
            # On an /update-driven rebuild the /update handler logs the user-facing "updated …: {changes}" line
            if not (updates and is_reload):
                kind = "Zarr store" if isinstance(mapper, ZarrDirectory) else "lazy HDF5 mode"
                _log(f"{'reloaded' if is_reload else 'loaded'} {abspath} ({kind})")
            for w in getattr(mapper, "warnings", []) or []:
                _log(f"{os.path.basename(abspath)}: {w}", level="warning")
            # Evict least-recently-used beyond the cap; close its handles.
            while len(_registry) > _REGISTRY_MAX:
                old_handle, old_mapper = _registry.popitem(last=False)
                old_settings = _registry_settings.pop(old_handle, {})
                close = getattr(old_mapper, "close", None)
                if callable(close):
                    close()
                _log(f"evicted {old_settings.get('path', old_handle)} (registry cap {_REGISTRY_MAX})")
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
            _registry_settings.clear()
        chunk_index.shutdown()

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
        """Register a data source by absolute path; return its handle + zarr URL.

        Body: {"path": "/abs/path/scan_recon.h5"} — chunk offsets are resolved
        lazily from the HDF5 chunk index — or {"path": "/abs/path/volume.zarr"},
        a Zarr store on disk, served as it is. The server reads any file the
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
            _log(f"REJECTED open {path}: file not found", level="error")
            raise HTTPException(404, f"File not found: {path}")
        except ValueError as exc:  # unresolvable metadata, contiguous dataset, ...
            _log(f"REJECTED open {path}: {exc}", level="error")
            raise HTTPException(400, str(exc))
        except Exception as exc:  # malformed HDF5, etc.
            _log(f"REJECTED open {path}: {type(exc).__name__}: {exc}", level="error")
            traceback.print_exc()
            raise HTTPException(400, f"Could not open {os.path.basename(path)}: {exc}")
        scan_url = _scan_url(handle)
        # Echo the ready-to-use URL to the server console so a CLI user sees the result
        host = request.headers.get("host", "")
        full = f"{request.url.scheme}://{host}{scan_url}" if host else scan_url
        _log(f"opened {os.path.basename(path)}: {full}")
        # Errors found while opening (skipped levels, missing placeholder pixel size, …)
        warnings = list(getattr(get_mapper(handle), "warnings", []) or [])
        return {"handle": handle, "scan_url": scan_url, "warnings": warnings}

    @app.get("/files")
    def list_files() -> dict:
        """The currently served sources (registry contents), most recent last.

        Each entry carries its mutable ``settings`` (target_chunk_mb,
        pixel_size_um, data_path) and per-level ``levels`` (physical vs served
        chunk shape), so the status page can show current values and the
        "physical -> served" aggregation hint.
        """
        with _registry_lock:
            out = []
            for h, m in _registry.items():
                s = _registry_settings.get(h, {})
                out.append({
                    "handle": h,
                    "kind": "zarr" if isinstance(m, ZarrDirectory) else "hdf5",
                    "path": s.get("path", ""),
                    "scan_url": _scan_url(h),
                    "warnings": list(getattr(m, "warnings", []) or []),
                    "settings": {
                        "target_chunk_mb": s.get("target_chunk_mb"),
                        "pixel_size_um": s.get("pixel_size_um"),
                        "data_path": s.get("data_path"),
                    },
                    "info": m.info() if hasattr(m, "info") else {},
                    "levels": m.level_summary() if hasattr(m, "level_summary") else [],
                })
            return {"files": out}

    @app.post("/update")
    async def update_source(request: Request) -> dict:
        """Change a served file's settings in place (same handle + scan_url).

        Body: {"path" | "handle", target_chunk_mb?, pixel_size_um?, data_path?}.
        Only the keys present are changed; the mapper is rebuilt with the merged
        settings. Registers the file if it wasn't open yet (so this can also
        rescue a file whose auto-detected pixel size / data path was wrong).
        Because the handle is path-only, this never creates a second
        registration — it's how you change a file that's "servable once".
        """
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        payload = payload or {}
        path = payload.get("path", "")
        if not path:
            prev = _registry_settings.get(payload.get("handle", ""))
            if prev:
                path = prev["path"]
        if not path:
            raise HTTPException(400, "Missing 'path' (or a known 'handle').")
        updates = {
            k: payload[k]
            for k in ("target_chunk_mb", "pixel_size_um", "data_path")
            if k in payload
        }
        # Validate numeric inputs up front. A None means "off/auto" and is fine;
        # a present value must be sensible. (The server also hard-caps the served
        # chunk size in chunk_factor_for_target, so this is UX, not the safety net.)
        tcm = updates.get("target_chunk_mb")
        if tcm is not None and (not isinstance(tcm, (int, float)) or tcm <= 0):
            raise HTTPException(400, "target_chunk_mb must be a positive number (or null to disable).")
        px = updates.get("pixel_size_um")
        if px is not None and (not isinstance(px, (int, float)) or px <= 0):
            raise HTTPException(400, "pixel_size_um must be a positive number (or null to auto-detect).")
        try:
            handle = await anyio.to_thread.run_sync(register_source, path, updates)
        except FileNotFoundError:
            _log(f"REJECTED update {path}: file not found", level="error")
            raise HTTPException(404, f"File not found: {path}")
        except ValueError as exc:
            _log(f"REJECTED update {path}: {exc}", level="error")
            raise HTTPException(400, str(exc))
        except Exception as exc:
            _log(f"REJECTED update {path}: {type(exc).__name__}: {exc}", level="error")
            traceback.print_exc()
            raise HTTPException(400, f"Could not update {os.path.basename(path)}: {exc}")
        scan_url = _scan_url(handle)
        _log(f"updated {os.path.basename(path)}: {updates or '(rebuild)'}")
        warnings = list(getattr(get_mapper(handle), "warnings", []) or [])
        return {"handle": handle, "scan_url": scan_url, "warnings": warnings}

    @app.get("/events")
    def list_events() -> dict:
        """Recent server activity (opens/closes/warnings/rejections), oldest
        first — the /status page's substitute for a log file (see _log)."""
        return {"events": list(_events)}

    @app.post("/close")
    async def close_source(request: Request) -> dict:
        """Close a source and free its file handles; a later request for its URL opens it
        again. Body: {"handle": "…"} or {"path": "/abs/…"}."""
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        payload = payload or {}
        handle = payload.get("handle", "")
        if not handle:
            path = payload.get("path", "")
            if not path:
                raise HTTPException(400, "Missing 'handle' or 'path'.")
            handle = _handle_for(os.path.realpath(os.path.expanduser(path)))
        with _registry_lock:
            mapper = _registry.pop(handle, None)
            path = _registry_settings.pop(handle, {}).get("path", "")
        if mapper is None:
            raise HTTPException(404, f"Unknown handle: {handle}")
        close = getattr(mapper, "close", None)
        if callable(close):
            close()
        _log(f"closed {path or handle}")
        return {"closed": True, "handle": handle, "path": path}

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

    # Static assets (status.css / status.js) for the management page, mounted
    # under a dedicated prefix so they don't collide with the data catch-all
    # route below. The page itself references them with a relative path
    # ("status.css"), so this must be reachable at .../status-assets/... from
    # wherever /status or / is served (see status_page()).
    app.mount(
        "/status-assets",
        StaticFiles(directory=_STATUS_PAGE_DIR),
        name="status-assets",
    )

    def _asset_hash(name: str) -> str:
        """Short content hash of a status_page asset, used as a cache-busting
        ?v= query. Because it changes if the file's bytes change, a rebuilt
        image always serves a *new* URL for changed JS/CSS — so browser and
        proxy caches (jupyter-server-proxy / CHP set aggressive caching on
        StaticFiles' ETag/Last-Modified) can never pin a stale copy.
        """
        try:
            data = open(os.path.join(_STATUS_PAGE_DIR, name), "rb").read()
            return hashlib.sha256(data).hexdigest()[:8]
        except OSError:
            return "0"

    _css_v = _asset_hash("status.css")
    _js_v = _asset_hash("status.js")
    _status_html = open(os.path.join(_STATUS_PAGE_DIR, "status.html")).read()
    # The page can be requested from several different paths (/, /status, and
    # both again behind a proxy prefix like .../zarr/), so its asset hrefs
    # must resolve the same relative to *every* one of those — a plain
    # relative "status.css" would 404 when the page loads at "/" (no trailing
    # segment to make relative-to). Point them at the fixed mount instead, but
    # keep that reference itself relative (leading "./", not "/status-assets/
    # …") so it still works behind an arbitrary proxy prefix. The ?v=<hash>
    # busts caches whenever the asset changes (see _asset_hash).
    _status_html = _status_html.replace(
        'href="status.css"', f'href="./status-assets/status.css?v={_css_v}"'
    )
    _status_html = _status_html.replace(
        'src="status.js"', f'src="./status-assets/status.js?v={_js_v}"'
    )

    @app.get("/status")
    def status_page() -> Response:
        """Management page: served files, each with links straight into the
        installed viewers (same URL formats as the JupyterLab labextension —
        volume-explorer ?src=, neuroglancer #!<state>), a stop-serving button,
        and a recent-activity panel (this
        process has no log file of its own — see _log). Markup/styles/script
        live in status_page/ next to this module; only the asset hrefs are
        rewritten here (see above) so the same HTML works whether this page
        loads from /, /status, or behind a proxy prefix.
        """
        return Response(
            content=_status_html,
            media_type="text/html",
            headers={"Cache-Control": "no-store"},
        )

    @app.api_route("/{full_path:path}", methods=["GET", "HEAD"])
    def read_chunk(full_path: str) -> Response:
        if full_path == "":
            # The server root (e.g. the jupyter-server-proxy launcher tile at
            # /user/<name>/zarr/) shows the management page rather than a bare
            # 401/404 — same trust model as /open and /status.
            return status_page()
        if full_path in ("health", "open", "update", "files", "close", "status", "events"):
            # belt-and-suspenders — FastAPI should route these before the catch-all
            return Response(status_code=404)

        # ── Auth ──────────────────────────────────────────────────────────────
        if token:
            prefix = token + "/"
            if not full_path.startswith(prefix):
                return Response(status_code=401)
            full_path = full_path[len(prefix):]

        # ── Source + key: <HDF5 file path>.ome.zarr/<key> or <store path>.zarr/<key> ──
        found = _split_store_path(full_path)
        if found is None:
            return Response(
                status_code=404,
                content=f"Not a store URL: expected /<absolute path of an HDF5 file>{_STORE_SUFFIX}/… "
                        f"or /<absolute path of a Zarr store>{_ZARR_SUFFIX}/…",
                media_type="text/plain",
            )
        source, zarr_key = found
        zarr_key = zarr_key or "zarr.json"

        # ── Look up the mapper, opening the source if it isn't open ───────────
        handle = _handle_for(os.path.realpath(source))
        m = get_mapper(handle)
        if m is None:
            try:
                handle = register_source(source)
            except FileNotFoundError:
                return Response(status_code=404, content=f"File not found: {source}", media_type="text/plain")
            except Exception as exc:  # not HDF5, unresolvable metadata, malformed file, ...
                _log(f"REJECTED open {source}: {type(exc).__name__}: {exc}", level="error")
                return Response(
                    status_code=400,
                    content=f"Could not open {os.path.basename(source)}: {exc}",
                    media_type="text/plain",
                )
            m = get_mapper(handle)
            if m is None:  # closed again by other files opening meanwhile
                return Response(status_code=503, content="Too many files open, retry.", media_type="text/plain")

        if isinstance(m, ZarrDirectory):
            return _store_file(m.path, zarr_key)

        # ── Serve chunk or metadata ───────────────────────────────────────────
        try:
            data = m[zarr_key]
        except KeyError:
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

        is_meta = zarr_key.rsplit("/", 1)[-1] == "zarr.json"
        content_type = "application/json" if is_meta else "application/octet-stream"
        return Response(content=data, media_type=content_type)

    return app


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(
        description="Serve chunked HDF5 files as a Zarr v3 HTTP endpoint. "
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
