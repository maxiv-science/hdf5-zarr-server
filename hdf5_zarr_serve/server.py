"""Serve Kerchunk Parquet sidecars as Zarr-compatible HTTP endpoints.

Two modes
---------
Single sidecar (existing behaviour):
    hdf5-zarr-serve scan.zr.parquet --token mytoken
    → URL: http://localhost:8000/<token>/data.ome.zarr

Directory of sidecars (persistent service mode):
    hdf5-zarr-serve /data/sidecars/ --token mytoken
    → URL: http://localhost:8000/<token>/scan-0470/data.ome.zarr
    → URL: http://localhost:8000/<token>/scan-0471/data.ome.zarr

In directory mode each sidecar is loaded lazily on first request and cached.
New sidecars dropped into the directory are picked up automatically.

Deployment
----------
The server is authentication-agnostic — it handles data, a reverse proxy
handles HTTPS and auth:

    user → nginx (HTTPS + auth) → hdf5-zarr-serve (bytes only)

See deploy/ for nginx, Docker Compose, and KubePie examples.
"""

from __future__ import annotations

import argparse
import glob
import json as _json
import os
import threading
import traceback
from urllib.parse import quote as _url_quote

import fsspec
import pandas as pd
import uvicorn
from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from .config import load_config


# ── Parquet mapper ─────────────────────────────────────────────────────────────

def _load_mapper(parquet_path: str, target_protocol: str, remap: tuple[str, str] | None):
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
            if remap:
                old, new = remap
                if resolved.startswith(old):
                    resolved = new + resolved[len(old):]
            new_cats.append(resolved)
        if hasattr(df["path"], "cat"):
            mapping = dict(zip(df["path"].cat.categories, new_cats))
            df["path"] = df["path"].map(mapping).astype("category")

    target_fs = fsspec.filesystem(target_protocol)

    class ParquetMapper:
        def __init__(self) -> None:
            self._index = df.set_index("key")
            self._handles: dict[str, object] = {}
            self._locks: dict[str, threading.Lock] = {}
            self._meta_lock = threading.Lock()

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
            fh, lock = self._get_handle_and_lock(path)
            with lock:
                fh.seek(offset)
                return fh.read(length)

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
    source: str,
    target_protocol: str = "file",
    token: str = "",
    remap: str = "",
    cors_origins: list[str] | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    Parameters
    ----------
    source:
        Path to a single ``.zr.parquet`` sidecar file, or a directory
        containing multiple sidecar files.  In directory mode each sidecar is
        loaded lazily and cached; the scan name is the parquet filename stem.
    cors_origins:
        Allowed CORS origins.  ``["*"]`` (default) permits any origin.
    """
    if cors_origins is None:
        cors_origins = ["*"]

    remap_pair: tuple[str, str] | None = None
    if remap:
        if ":" not in remap:
            raise ValueError("--remap must be OLD:NEW")
        old, new = remap.split(":", 1)
        remap_pair = (old, new)
        print(f"[server] path remap: {old!r} -> {new!r}", flush=True)

    # ── Determine mode ────────────────────────────────────────────────────────
    source = os.path.abspath(source)
    directory_mode = os.path.isdir(source)

    if directory_mode:
        sidecar_dir = source
        # Cache: scan_name → ParquetMapper
        _cache: dict[str, object] = {}
        _cache_lock = threading.Lock()

        available = sorted(
            os.path.basename(p).replace(".zr.parquet", "")
            for p in glob.glob(os.path.join(sidecar_dir, "*.zr.parquet"))
        )
        print(f"[server] directory mode: {sidecar_dir}", flush=True)
        print(f"[server] sidecars available: {available or '(none yet)'}", flush=True)

        def get_mapper(scan_name: str):
            with _cache_lock:
                if scan_name not in _cache:
                    parquet_path = os.path.join(sidecar_dir, f"{scan_name}.zr.parquet")
                    if not os.path.isfile(parquet_path):
                        return None
                    print(f"[server] loading {scan_name} ...", flush=True)
                    mapper = _load_mapper(parquet_path, target_protocol, remap_pair)
                    _log_mapper(mapper, parquet_path, target_protocol)
                    _cache[scan_name] = mapper
                return _cache[scan_name]

    else:
        # Single-sidecar mode
        if not source.endswith(".parquet"):
            raise ValueError(f"Expected a .zr.parquet file or a directory, got: {source}")
        mapper = _load_mapper(source, target_protocol, remap_pair)
        _log_mapper(mapper, source, target_protocol)
        print(f"[server] token={'set' if token else 'none'}  cors={cors_origins}", flush=True)

        def get_mapper(_scan_name: str = ""):  # scan_name unused in single mode
            return mapper

    # ── FastAPI app ───────────────────────────────────────────────────────────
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

    if directory_mode:
        @app.get("/scans")
        def list_scans() -> dict:
            """List available scan names (sidecars present in the directory)."""
            names = sorted(
                os.path.basename(p).replace(".zr.parquet", "")
                for p in glob.glob(os.path.join(sidecar_dir, "*.zr.parquet"))
            )
            return {"scans": names}

    @app.get("/{full_path:path}")
    def read_chunk(full_path: str) -> Response:
        if full_path in ("health", "scans"):
            # belt-and-suspenders — FastAPI should route these before the catch-all
            return Response(status_code=404)

        # ── Auth ──────────────────────────────────────────────────────────────
        if token:
            prefix = token + "/"
            if not full_path.startswith(prefix):
                return Response(status_code=401)
            full_path = full_path[len(prefix):]

        # ── Scan name (directory mode only) ───────────────────────────────────
        if directory_mode:
            parts = full_path.split("/", 1)
            scan_name = parts[0]
            remainder = parts[1] if len(parts) > 1 else ""
        else:
            scan_name = ""
            remainder = full_path

        # ── Strip .ome.zarr / .zarr suffix ────────────────────────────────────
        if ".zarr/" in remainder:
            zarr_key = remainder.split(".zarr/", 1)[1]
        elif remainder.endswith(".zarr"):
            zarr_key = ""
        else:
            zarr_key = remainder

        if zarr_key in ("", "/"):
            zarr_key = ".zgroup"

        # ── Look up mapper ────────────────────────────────────────────────────
        m = get_mapper(scan_name)
        if m is None:
            return Response(
                status_code=404,
                content=f"Unknown scan: {scan_name!r}. Check /scans for available names.",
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
        description="Serve Kerchunk Parquet sidecars as a Zarr v2 HTTP endpoint.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "source",
        help="Path to a .zr.parquet sidecar file (single mode) or a directory "
             "containing multiple sidecar files (directory mode).",
    )
    p.add_argument("--host", default=None, help="Bind host (default: 0.0.0.0).")
    p.add_argument("--port", type=int, default=None, help="TCP port (default: 8000).")
    p.add_argument(
        "--target_protocol", default="file",
        help="fsspec protocol for HDF5 files (default: file).",
    )
    p.add_argument(
        "--token", default=os.environ.get("ZARR_TOKEN", ""),
        help="Access token prepended to every URL path. Also read from $ZARR_TOKEN.",
    )
    p.add_argument(
        "--remap", default="", metavar="OLD:NEW",
        help="Rewrite HDF5 file paths: replace OLD prefix with NEW.",
    )
    p.add_argument(
        "--cors_origins", default=None, metavar="ORIGINS",
        help="Comma-separated allowed CORS origins (default: *). Also read from $ZARR_CORS_ORIGINS.",
    )
    p.add_argument("--config", default=None, metavar="FILE", help="YAML config override file.")
    args = p.parse_args()

    config = load_config(args.config)
    server_cfg = config.get("server", {})

    source = args.source
    if not os.path.exists(source):
        p.error(f"Not found: {source}")

    host = args.host or server_cfg.get("default_host", "0.0.0.0")
    port = args.port or server_cfg.get("default_port", 8000)

    cors_str = args.cors_origins or os.environ.get("ZARR_CORS_ORIGINS", "")
    cors_origins = (
        [o.strip() for o in cors_str.split(",") if o.strip()]
        if cors_str else server_cfg.get("cors_origins", ["*"])
    )

    app = create_app(source, args.target_protocol, token=args.token, remap=args.remap, cors_origins=cors_origins)

    display_host = "localhost" if host in ("0.0.0.0", "::") else host
    token_part = f"{args.token}/" if args.token else ""
    directory_mode = os.path.isdir(source)

    print(f"\n  health:  http://{display_host}:{port}/health", flush=True)

    if directory_mode:
        print(f"  scans:   http://{display_host}:{port}/scans", flush=True)
        zarr_url = f"http://{display_host}:{port}/{token_part}<scan-name>/data.ome.zarr"
        print(f"\n  Zarr URL pattern:  {zarr_url}", flush=True)
        print(f"  neuroglancer:      zarr://{zarr_url}", flush=True)
        print(f"  volume-explorer:   http://127.0.0.1:4173/?src=<url-encoded-zarr-url>", flush=True)
    else:
        scan_name = os.path.basename(source).replace(".zr.parquet", "")
        zarr_url = f"http://{display_host}:{port}/{token_part}{scan_name}/data.ome.zarr"
        zarr_src = _url_quote(zarr_url, safe="")
        print(f"\n  Zarr URL:         {zarr_url}", flush=True)
        print(f"  neuroglancer:     zarr://{zarr_url}", flush=True)
        print(f"  volume-explorer:  http://127.0.0.1:4173/?src={zarr_src}", flush=True)

    print(f"\nPress Ctrl+C to stop.\n", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
