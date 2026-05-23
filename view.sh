#!/usr/bin/env bash
# Launch hdf5-zarr-serve for a CT reconstruction scan directory.
#
# Generates a sidecar if one does not exist, starts the server, and prints
# the URL to open in your viewer (volume-explorer, Neuroglancer, napari, …).
#
# Usage:
#   ./view.sh --scan_dir PATH [OPTIONS]
#
# Options:
#   --scan_dir    DIR    Directory containing *_recon.h5 (and optional downscales) [required]
#   --sidecar     FILE   Use an existing .zr.parquet sidecar (skip generation)
#   --pixel_size  FLOAT  Voxel size in metres (default: auto-detect from HDF5 attributes)
#   --data_path   STR    HDF5 dataset path (default: auto-detect)
#   --config      FILE   YAML config override (default: hdf5_zarr_serve.yaml in CWD if present)
#   --port        INT    zarr-serve port on this machine (default: 8000)
#   --local_port  INT    Local port when SSH-tunnelled (default: same as --port)
#   --force              Regenerate sidecar even if it already exists
#   --docker             Use Docker instead of Apptainer
#   -h, --help           Show this help
#
set -euo pipefail

SCAN_DIR=""
SIDECAR_PATH=""
PIXEL_SIZE=""
DATA_PATH=""
CONFIG_FILE=""
PORT=8000
LOCAL_PORT=""
FORCE=""
RUNTIME=apptainer

usage() { grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 1; }

while [[ $# -gt 0 ]]; do
    case $1 in
        --scan_dir)    SCAN_DIR="$(cd "$2" && pwd)";                        shift 2 ;;
        --sidecar)     SIDECAR_PATH="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; shift 2 ;;
        --pixel_size)  PIXEL_SIZE="$2";                                     shift 2 ;;
        --data_path)   DATA_PATH="$2";                                      shift 2 ;;
        --config)      CONFIG_FILE="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; shift 2 ;;
        --port)        PORT="$2";                                            shift 2 ;;
        --local_port)  LOCAL_PORT="$2";                                     shift 2 ;;
        --force)       FORCE="--force";                                     shift   ;;
        --docker)      RUNTIME=docker;                                      shift   ;;
        -h|--help)     usage ;;
        *) echo "Unknown option: $1"; usage ;;
    esac
done

[[ -z "$SCAN_DIR" && -z "$SIDECAR_PATH" ]] && { echo "ERROR: --scan_dir or --sidecar is required"; exit 1; }
[[ -z "$LOCAL_PORT" ]] && LOCAL_PORT="$PORT"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SIF="${SCRIPT_DIR}/hdf5-zarr-serve.sif"

# ── Resolve sidecar path ──────────────────────────────────────────────────────
if [[ -n "$SIDECAR_PATH" ]]; then
    [[ ! -f "$SIDECAR_PATH" ]] && { echo "ERROR: sidecar not found: $SIDECAR_PATH"; exit 1; }
    SIDECAR="$SIDECAR_PATH"
else
    SIDECAR_DIR="${SCRIPT_DIR}/sidecars"
    mkdir -p "$SIDECAR_DIR"
    # Derive name from full-res filename or scan dir basename
    FULL_RES=$(find "$SCAN_DIR" -maxdepth 1 -name "*_recon.h5" | head -1 || true)
    if [[ -n "$FULL_RES" ]]; then
        SCAN_ID=$(basename "$FULL_RES" _dxchange_recon.h5)
    else
        SCAN_ID=$(basename "$SCAN_DIR")
    fi
    SIDECAR="${SIDECAR_DIR}/${SCAN_ID}.zr.parquet"
fi

# ── Generate sidecar if missing (or --force) ──────────────────────────────────
if [[ -z "$SIDECAR_PATH" && ( ! -f "$SIDECAR" || -n "$FORCE" ) ]]; then
    SIDECAR_ARGS=("$SIDECAR" --scan_dir "$SCAN_DIR")
    [[ -n "$PIXEL_SIZE"  ]] && SIDECAR_ARGS+=(--pixel_size  "$PIXEL_SIZE")
    [[ -n "$DATA_PATH"   ]] && SIDECAR_ARGS+=(--data_path   "$DATA_PATH")
    [[ -n "$CONFIG_FILE" ]] && SIDECAR_ARGS+=(--config      "$CONFIG_FILE")
    [[ -n "$FORCE"       ]] && SIDECAR_ARGS+=(--force)
    echo "Generating sidecar ..."

    if [[ "$RUNTIME" == "apptainer" ]]; then
        [[ ! -f "$SIF" ]] && { echo "ERROR: $SIF not found — run ./build.sh"; exit 1; }
        apptainer exec \
            --bind "${SCAN_DIR}:${SCAN_DIR}:ro" \
            --bind "${SIDECAR_DIR}" \
            "$SIF" \
            python -m hdf5_zarr_serve.sidecar "${SIDECAR_ARGS[@]}"
    else
        docker run --rm \
            -v "${SCAN_DIR}:${SCAN_DIR}:ro" \
            -v "${SIDECAR_DIR}:${SIDECAR_DIR}" \
            hdf5-zarr-serve \
            python -m hdf5_zarr_serve.sidecar "${SIDECAR_ARGS[@]}"
    fi
fi

# ── Generate a one-time access token ─────────────────────────────────────────
ZARR_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(16))")
ZARR_URL="http://localhost:${LOCAL_PORT}/${ZARR_TOKEN}/data.ome.zarr"

# ── Stop any leftover processes ───────────────────────────────────────────────
if [[ "$RUNTIME" == "docker" ]]; then
    docker rm -f hdf5-zarr-serve 2>/dev/null || true
else
    pkill -9 -u "$(id -u)" -f "hdf5_zarr_serve.server" 2>/dev/null || true
fi
sleep 1

# ── Start server ──────────────────────────────────────────────────────────────
echo "Starting hdf5-zarr-serve on :${PORT} ..."

LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "$LOG_DIR"
LOGFILE="${LOG_DIR}/hdf5-zarr-serve-$(date +%Y%m%d-%H%M%S).log"

SIDECAR_DIR_OF_SIDECAR="$(dirname "$SIDECAR")"

if [[ "$RUNTIME" == "apptainer" ]]; then
    [[ ! -f "$SIF" ]] && { echo "ERROR: $SIF not found — run ./build.sh"; exit 1; }
    BINDS=(--bind "${SIDECAR_DIR_OF_SIDECAR}:${SIDECAR_DIR_OF_SIDECAR}:ro")
    [[ -n "$SCAN_DIR"    ]] && BINDS+=(--bind "${SCAN_DIR}:${SCAN_DIR}:ro")
    [[ -n "$CONFIG_FILE" ]] && BINDS+=(--bind "${CONFIG_FILE}:${CONFIG_FILE}:ro")
    SERVER_ARGS=("$SIDECAR" --port "$PORT")
    [[ -n "$CONFIG_FILE" ]] && SERVER_ARGS+=(--config "$CONFIG_FILE")
    ZARR_TOKEN="$ZARR_TOKEN" apptainer exec \
        "${BINDS[@]}" \
        "$SIF" \
        python -m hdf5_zarr_serve.server "${SERVER_ARGS[@]}" \
        &>"$LOGFILE" &
    SERVER_PID=$!
else
    docker run --rm -d \
        --name hdf5-zarr-serve \
        -p "${PORT}:${PORT}" \
        -v "${SIDECAR_DIR_OF_SIDECAR}:${SIDECAR_DIR_OF_SIDECAR}:ro" \
        $([[ -n "$SCAN_DIR" ]] && echo "-v ${SCAN_DIR}:${SCAN_DIR}:ro") \
        -e ZARR_TOKEN="$ZARR_TOKEN" \
        hdf5-zarr-serve \
        python -m hdf5_zarr_serve.server "$SIDECAR" --port "$PORT" \
        >/dev/null
    SERVER_PID="docker:hdf5-zarr-serve"
fi

sleep 2

echo ""
echo "  Token:   ${ZARR_TOKEN}"
echo "  Zarr:    ${ZARR_URL}"
[[ "$LOCAL_PORT" != "$PORT" ]] && \
    echo "  (tunnelled from :${PORT} -> local :${LOCAL_PORT})"
echo ""
echo "  Open in volume-explorer:"
echo "    http://localhost:4173/?src=$(python -c "import urllib.parse,sys; print(urllib.parse.quote(sys.argv[1],safe=''))" "$ZARR_URL")"
echo ""
echo "  Log: ${LOGFILE}"
echo ""
echo "Press Ctrl+C to stop."

if [[ "$RUNTIME" == "apptainer" ]]; then
    trap "kill ${SERVER_PID} 2>/dev/null; echo Stopped." INT TERM
    wait
else
    trap "docker rm -f hdf5-zarr-serve 2>/dev/null; echo Stopped." INT TERM
    while docker ps --format '{{.Names}}' | grep -q hdf5-zarr-serve; do sleep 2; done
fi
