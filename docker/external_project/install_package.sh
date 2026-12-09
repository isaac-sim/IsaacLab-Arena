#!/bin/bash
# Install packages into an Isaac Lab image's virtual environment after install_arena.sh.
#
# Usage: install_package.sh <uv pip install arguments>
# For example: install_package.sh --editable /workspace/my_project
#
# The install uses Arena's uv settings: its version overrides and constraints, and its excluded
# packages. A plain uv pip install of a package that depends on isaaclab_arena adds the argparse
# backport that Arena excludes, and Arena's scripts then fail.

set -euo pipefail

ARENA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

uv pip install --project "${ARENA_DIR}" "$@"
