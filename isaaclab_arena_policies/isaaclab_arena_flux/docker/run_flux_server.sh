#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
#
# Build (if needed) and run the FLUX 3 Action DROID inference server in Docker.
#
# Usage:
#   ./run_flux_server.sh                  # build if missing, then serve the DROID policy
#   ./run_flux_server.sh -r               # force rebuild, then run
#   ./run_flux_server.sh -p 9000          # serve on a different port
#   ./run_flux_server.sh -h               # help
#
# The policy weights are baked into the image at build time, so running the server needs no HF_TOKEN
# (only building the image does; see build_server_image.sh).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_NAME="isaaclab_arena"
IMAGE_TAG="flux_server"

PORT="8000"
FORCE_REBUILD=false

print_help() {
    cat <<EOF
Helper script to build and run the FLUX 3 Action DROID inference server in Docker.

Usage:
  $(basename "$0") [options]

Options:
  -r              Force rebuilding of the server image.
  -p <port>       Port to serve on (default: ${PORT}).
  -h              Show this help and exit.

The weights are baked into the image, so no HF_TOKEN is needed to run (building the image
does; see build_server_image.sh).
EOF
}

while getopts ":rp:h" opt; do
    case "$opt" in
        r) FORCE_REBUILD=true ;;
        p) PORT="$OPTARG" ;;
        h) print_help; exit 0 ;;
        \?) echo "unknown option: -$OPTARG" >&2; print_help; exit 1 ;;
        :) echo "option -$OPTARG requires an argument" >&2; exit 1 ;;
    esac
done

if [ "$FORCE_REBUILD" = true ] || \
   [ -z "$(docker images -q "${IMAGE_NAME}:${IMAGE_TAG}" 2>/dev/null)" ]; then
    "${SCRIPT_DIR}/build_server_image.sh"
else
    echo "Image ${IMAGE_NAME}:${IMAGE_TAG} already exists. Not rebuilding (use -r to force)."
fi

echo "Running ${IMAGE_NAME}:${IMAGE_TAG} (port: ${PORT})"

# The text encoder is only needed when a new prompt arrives, so it waits on the CPU in between and
# leaves the GPU memory to the DiT, the video VAE and Isaac Sim.
# The DiT runs eagerly: at the pinned flux-action commit, the compiled path (CUDA-graph capture during
# warm-up) fails with "Inplace update to inference tensor outside InferenceMode".
docker run --rm -it --gpus all --network=host \
    "${IMAGE_NAME}:${IMAGE_TAG}" \
    sh -c 'exec flux-action serve-robolab --checkpoint "${POLICY_REPO}" --revision "${POLICY_REVISION}" \
        --subfolder "${POLICY_SUBFOLDER}" --port '"${PORT}"' --offload-text-encoder --no-compile-dit'
