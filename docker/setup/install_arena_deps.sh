#!/bin/bash
set -euo pipefail

# Install the Arena package and developer dependencies from its frozen lock. The
# default dependency groups are disabled because Isaac Lab was already installed
# from its own lock; --inexact retains that editable workspace and its dependencies.
# This stage has only pyproject.toml and uv.lock, so it installs the dependencies of the relation solver's
# package but not the package itself, which the dev stage installs from its source.
uv sync --project /tmp/arena-project --frozen --inexact \
    --no-default-groups --group openpi --extra dev --extra docs --no-install-project \
    --no-install-package isaaclab-arena-relations
bash /tmp/repair_venv_permissions.sh

# Point Kit's prebundled Pillow 12 at the venv's Pillow 13, so both load the same modules and binaries.
# TODO(qianl, 2026-12-11): Remove once Isaac Lab's repoint_prebundle_packages also repoints PIL and pillow.libs.
site_packages=$("${VIRTUAL_ENV}/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
for package in PIL pillow.libs; do
    test -d "${site_packages}/${package}"
    find /isaac-sim/extscache -path '*/pip_prebundle/*' -name "${package}" -prune \
        -exec rm -rf -- {} \; -exec ln -s "${site_packages}/${package}" {} \;
done

# HuggingFace CLI for downloading datasets and models.
# Use pipx so the hf binary gets an isolated venv with all its deps (e.g. requests),
# without touching system Python packages.
apt-get update
apt-get install -y pipx
PIPX_HOME=/opt/pipx PIPX_BIN_DIR=/usr/local/bin pipx install "huggingface-hub[cli]"
