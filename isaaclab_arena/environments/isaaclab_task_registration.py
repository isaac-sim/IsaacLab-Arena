# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Register Arena task placeholders when Isaac Lab discovers external tasks."""

from isaaclab_arena.environments.isaaclab_interop import register_arena_tasks_for_discovery

if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    from isaaclab_arena.assets.registries import EnvironmentRegistry
    from isaaclab_arena_environments.cli import ensure_environments_registered

    ensure_environments_registered()
    Path(sys.argv[1]).write_text(json.dumps(EnvironmentRegistry().get_all_keys()), encoding="utf-8")
else:
    register_arena_tasks_for_discovery()
