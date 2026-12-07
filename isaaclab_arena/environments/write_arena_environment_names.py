# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Write the Arena environment catalog from a separate process before Kit starts."""

import json
import sys
from pathlib import Path

from isaaclab_arena.assets.registries import EnvironmentRegistry
from isaaclab_arena_environments.cli import ensure_environments_registered

if __name__ == "__main__":
    ensure_environments_registered()
    Path(sys.argv[1]).write_text(json.dumps(EnvironmentRegistry().get_all_keys()), encoding="utf-8")
