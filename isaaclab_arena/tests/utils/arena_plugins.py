# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Make Arena plugins visible to child processes without installing a package."""

import os
from pathlib import Path

from isaaclab_arena.assets.registries import ARENA_PLUGIN_ENTRY_POINT_GROUP


def write_installed_plugin_metadata(
    site_directory: Path,
    plugin_entry_points: dict[str, str],
    distribution_name: str = "arena_test_plugin",
) -> Path:
    """Write the ``.dist-info`` metadata of an installed package that declares Arena plugins.

    A process with ``site_directory`` on ``PYTHONPATH`` finds the package and its ``isaaclab_arena.plugins``
    entry points. Only the metadata is written, so each entry point must name a module that the process can
    import, such as a module in the Arena source tree or one the caller writes next to the metadata.

    Args:
        site_directory: Directory for ``PYTHONPATH`` that receives the ``.dist-info`` directory.
        plugin_entry_points: Entry point names mapped to a module or a ``module:function``.
        distribution_name: Name of the package, with underscores instead of hyphens.

    Returns:
        The written ``.dist-info`` directory.
    """
    dist_info_directory = site_directory / f"{distribution_name}-0.1.dist-info"
    dist_info_directory.mkdir(parents=True)
    (dist_info_directory / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {distribution_name}\nVersion: 0.1\n", encoding="utf-8"
    )
    entry_point_lines = [f"{name} = {value}" for name, value in plugin_entry_points.items()]
    (dist_info_directory / "entry_points.txt").write_text(
        f"[{ARENA_PLUGIN_ENTRY_POINT_GROUP}]\n" + "\n".join(entry_point_lines) + "\n", encoding="utf-8"
    )
    return dist_info_directory


def environment_with_python_path(extra_python_path: Path) -> dict[str, str]:
    """Return a copy of this process's environment variables with a directory prepended to ``PYTHONPATH``.

    Args:
        extra_python_path: Directory that a child process should import from first.

    Returns:
        Environment variables for a child process.
    """
    environment_variables = dict(os.environ)
    python_path_entries = [str(extra_python_path), environment_variables.get("PYTHONPATH")]
    environment_variables["PYTHONPATH"] = os.pathsep.join(entry for entry in python_path_entries if entry)
    return environment_variables
