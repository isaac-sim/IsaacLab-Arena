#!/bin/bash
set -euo pipefail

# Lab supplies editable packages; Arena's final lock owns their third-party dependencies too.
"${VIRTUAL_ENV}/bin/python" /tmp/sync_lab_dependencies.py --repo-root "${WORKDIR}" --check

# Isaac Sim is supplied by the base image, rather than by the native workflow's wheels.
sim_packages=$("${VIRTUAL_ENV}/bin/python" - "${WORKDIR}/uv.lock" <<'PY'
import sys
import tomllib
from pathlib import Path

lock = tomllib.loads(Path(sys.argv[1]).read_text())
for name in sorted({package["name"] for package in lock["package"] if package["name"].startswith("isaacsim")}):
    print(name)
PY
)
sim_args=()
while IFS= read -r package; do
    [ -n "${package}" ] || continue
    sim_args+=(--no-install-package "${package}")
done <<< "${sim_packages}"
uv sync --project "${WORKDIR}" --frozen --inexact --extra dev --extra docs --no-install-local "${sim_args[@]}"
"${VIRTUAL_ENV}/bin/python" /tmp/sync_lab_dependencies.py --repo-root "${WORKDIR}" \
    --check-installed --extra dev --extra docs --provided-prefix isaacsim
bash /tmp/repair_venv_permissions.sh

# HuggingFace CLI for downloading datasets and models.
# Use pipx so the hf binary gets an isolated venv with all its deps (e.g. requests),
# without touching system Python packages.
apt-get update
apt-get install -y pipx
PIPX_HOME=/opt/pipx PIPX_BIN_DIR=/usr/local/bin pipx install "huggingface-hub[cli]"
