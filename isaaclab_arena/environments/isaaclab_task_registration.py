# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Register Arena task placeholders when Isaac Lab discovers external tasks."""

import json
import sys
from pathlib import Path

from isaaclab_arena.assets.registries import EnvironmentRegistry
from isaaclab_arena.environments.isaaclab_interop import register_arena_tasks_for_discovery
from isaaclab_arena_environments.cli import ensure_environments_registered

if __name__ == "__main__":
    # Arena runs this module in a child process to discover custom environments from installed plugins.
    ensure_environments_registered()
    Path(sys.argv[1]).write_text(json.dumps(EnvironmentRegistry().get_all_keys()), encoding="utf-8")
else:
    # Lab's load_external_tasks() imports this module via the isaaclab.tasks entry point.
    register_arena_tasks_for_discovery()
