#!/usr/bin/env bash
# Build container image(s) for hdf5-zarr-serve.
#
# Usage:
#   ./build.sh               # Apptainer (default)
#   ./build.sh --apptainer
#   ./build.sh --docker
#
set -euo pipefail

RUNTIME=apptainer

while [[ $# -gt 0 ]]; do
    case $1 in
        --apptainer) RUNTIME=apptainer; shift ;;
        --docker)    RUNTIME=docker;    shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [[ "$RUNTIME" == "apptainer" ]]; then
    echo "Building hdf5-zarr-serve.sif ..."
    apptainer build "${SCRIPT_DIR}/hdf5-zarr-serve.sif" "${SCRIPT_DIR}/envs/apptainer.def"
    echo "Done: ${SCRIPT_DIR}/hdf5-zarr-serve.sif"
else
    echo "Building hdf5-zarr-serve Docker image ..."
    docker build -f "${SCRIPT_DIR}/envs/dockerfile" -t hdf5-zarr-serve "${SCRIPT_DIR}"
    echo "Done: hdf5-zarr-serve (docker)"
fi
