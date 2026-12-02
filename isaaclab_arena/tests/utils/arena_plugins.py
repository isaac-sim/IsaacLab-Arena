# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Make a module count as an installed Arena plugin in a child process, without installing a package."""

import os
from pathlib import Path


def write_arena_plugin_metadata(directory: Path, plugin_module: str) -> None:
    """Write installed-package metadata that declares ``plugin_module`` as an ``isaaclab_arena.plugins`` entry point.

    The package counts as installed in a process that has ``directory`` on ``PYTHONPATH``.

    Args:
        directory: Directory that receives the ``.dist-info`` metadata.
        plugin_module: Module that the entry point names.
    """
    dist_info = directory / "external_test_plugin-0.1.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: external-test-plugin\nVersion: 0.1\n", encoding="utf-8"
    )
    (dist_info / "entry_points.txt").write_text(
        f"[isaaclab_arena.plugins]\nexternal_test_plugin = {plugin_module}\n", encoding="utf-8"
    )


def environment_with_python_path(directory: Path) -> dict[str, str]:
    """Return a copy of the process environment with ``directory`` prepended to ``PYTHONPATH``.

    Args:
        directory: Directory to put first on ``PYTHONPATH``.

    Returns:
        The environment variables for a child process.
    """
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, [str(directory), environment.get("PYTHONPATH")]))
    return environment
