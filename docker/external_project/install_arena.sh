#!/bin/bash
# Install Arena into an Isaac Lab image's virtual environment, at the versions in Arena's uv.lock.
#
# Usage: install_arena.sh [uv sync options]
# Options go to uv sync, for example --group openpi or --extra dev.

set -euo pipefail

ARENA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# --frozen installs from the lockfile without updating it. --inexact keeps packages that the
# lockfile does not list, such as the image's Isaac Lab. --no-default-groups skips the groups of
# Arena's native install, which would add Isaac Sim's pip packages and replace the image's Isaac
# Lab with the copy in Arena's submodule.
uv sync --project "${ARENA_DIR}" --frozen --inexact --no-default-groups "$@"
