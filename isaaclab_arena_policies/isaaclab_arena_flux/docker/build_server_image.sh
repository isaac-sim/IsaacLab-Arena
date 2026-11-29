#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

NGC_NAMESPACE="nvcr.io/nvstaging/isaac-amr"
IMAGE_NAME="isaaclab_arena"
IMAGE_TAG="flux_server"
IMAGE_REF="${IMAGE_NAME}:${IMAGE_TAG}"
NGC_PATH="${NGC_NAMESPACE}/${IMAGE_REF}"

# Policy package baked into the image. The FP8r package (base 4-step recipe with prequantized FP8 DiT
# weights) fits a 32 GB GPU next to Isaac Sim. Revisions are pinned so that rebuilding the image does
# not silently change the served model.
POLICY_REPO="black-forest-labs/flux-3-action-droid"
POLICY_REVISION="7305ef6d95de95ca4100c2e117c23ce580307335"
POLICY_SUBFOLDER="variants/fp8r"
# Shared encoders, at the revision the policy package config references (video_vae_id, text_encoder_id).
ENCODER_REPO="black-forest-labs/flux-3-action-base"
ENCODER_REVISION="62878e2925e59b7a89ec14463ce89932624c490d"

PUSH_TO_NGC=false
NO_CACHE=""

print_help() {
    cat <<EOF
Build (and optionally push) the FLUX 3 Action DROID policy inference-server image.

Usage:
  $(basename "$0") [-p] [-R]

Options:
  -p              Push the built image to NGC (${NGC_PATH}).
  -R              Do not use the Docker build cache.
  -h              Show this help and exit.

Pushing assumes you have already run \`docker login nvcr.io\`.
EOF
}

while getopts ":pRh" opt; do
    case "$opt" in
        p) PUSH_TO_NGC=true ;;
        R) NO_CACHE="--no-cache" ;;
        h) print_help; exit 0 ;;
        \?) echo "unknown option: -$OPTARG" >&2; print_help; exit 1 ;;
    esac
done

if [ -z "${HF_TOKEN:-}" ]; then
    echo "HF_TOKEN is not set. Export a token from https://huggingface.co/settings/tokens." >&2
    echo "Its account must have accepted the licences of ${POLICY_REPO} and ${ENCODER_REPO}." >&2
    echo "It is used once, at build time, to download the weights that are baked into the image;" >&2
    echo "the running server then needs no token." >&2
    exit 1
fi

echo "Building ${IMAGE_REF} (baking ${POLICY_REPO}/${POLICY_SUBFOLDER} + ${ENCODER_REPO} encoders into the image)"
DOCKER_BUILDKIT=1 docker build \
    --network=host \
    --secret id=hf_token,env=HF_TOKEN \
    $NO_CACHE \
    --build-arg FLUX_ACTION_COMMIT="$(tr -d '[:space:]' < "${SCRIPT_DIR}/FLUX_ACTION_COMMIT")" \
    --build-arg POLICY_REPO="${POLICY_REPO}" \
    --build-arg POLICY_REVISION="${POLICY_REVISION}" \
    --build-arg POLICY_SUBFOLDER="${POLICY_SUBFOLDER}" \
    --build-arg ENCODER_REPO="${ENCODER_REPO}" \
    --build-arg ENCODER_REVISION="${ENCODER_REVISION}" \
    -f "${SCRIPT_DIR}/Dockerfile" \
    -t "${IMAGE_REF}" \
    "${SCRIPT_DIR}"

if [ "$PUSH_TO_NGC" = true ]; then
    echo "Pushing container to ${NGC_PATH}."
    docker tag "${IMAGE_REF}" "${NGC_PATH}"
    docker push "${NGC_PATH}"
    echo "Pushing complete."
fi
