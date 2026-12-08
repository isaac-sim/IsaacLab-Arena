# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# FLUX 3 Action DROID policy server (flux-action serve-robolab), with the policy weights baked in.
# Build with build_server_image.sh, which passes the pinned commit and revisions below.

FROM nvidia/cuda:12.8.1-base-ubuntu24.04

# build-essential: torch.compile (Inductor/Triton) builds host-side helpers when compiling the DiT.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl git && \
    rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9.27 /uv /uvx /bin/

ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy \
    HF_HOME=/opt/huggingface

ARG FLUX_ACTION_COMMIT
RUN git clone https://github.com/black-forest-labs/flux-action.git /workspace/flux-action && \
    git -C /workspace/flux-action checkout "${FLUX_ACTION_COMMIT}"
WORKDIR /workspace/flux-action

# The install from the setup guide, with the serve extra instead of data:
# https://github.com/black-forest-labs/flux-action/blob/aea7863fbbbda1e282fa7bde2054e290bf09b3f8/docs/setup.md
# NATTEN is not in uv.lock; the wheel must match the locked torch (2.10.0) and CUDA (12.8).
RUN uv sync --locked --extra encoders --extra serve && \
    uv pip install --python .venv/bin/python 'natten==0.21.6+torch2100cu128' -f https://whl.natten.org/
ENV PATH=/workspace/flux-action/.venv/bin:${PATH}

# Bake the selected policy package and the shared encoders it references (video VAE + Qwen3-VL text
# encoder, pinned in the package config) into the Hugging Face cache, so serving needs no token.
ARG POLICY_REPO
ARG POLICY_REVISION
ARG POLICY_SUBFOLDER
ARG ENCODER_REPO
ARG ENCODER_REVISION
RUN --mount=type=secret,id=hf_token \
    HF_TOKEN="$(cat /run/secrets/hf_token)" python -c "\
from huggingface_hub import snapshot_download; \
snapshot_download('${POLICY_REPO}', revision='${POLICY_REVISION}', allow_patterns=['${POLICY_SUBFOLDER}/*']); \
snapshot_download('${ENCODER_REPO}', revision='${ENCODER_REVISION}', allow_patterns=['video_vae.safetensors', 'text_encoder/*'])"

ENV HF_HUB_OFFLINE=1 \
    POLICY_REPO=${POLICY_REPO} \
    POLICY_REVISION=${POLICY_REVISION} \
    POLICY_SUBFOLDER=${POLICY_SUBFOLDER}

CMD ["sh", "-c", "flux-action serve-robolab --checkpoint ${POLICY_REPO} --revision ${POLICY_REVISION} --subfolder ${POLICY_SUBFOLDER} --port 8000 --offload-text-encoder --no-compile-dit"]
