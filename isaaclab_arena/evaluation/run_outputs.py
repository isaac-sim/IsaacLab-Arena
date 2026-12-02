# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Write the files of an Arena Run's output directory."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from isaaclab_arena.evaluation.arena_experiment_result import ARENA_SINGLE_RUN_ENVIRONMENT_DEFINITION_FILENAME
from isaaclab_arena.evaluation.experiment_resource_usage import write_run_resource_usage
from isaaclab_arena.evaluation.experiment_timings import write_run_timings

if TYPE_CHECKING:
    from isaaclab_arena.environment_spec.arena_env_graph_spec import ArenaEnvGraphSpec
    from isaaclab_arena.evaluation.arena_run import ArenaRunResult
    from isaaclab_arena.utils.compute_resource.compute_resource_usage import ResourceUsage


def write_run_outputs(
    run_output_dir: Path,
    result: ArenaRunResult,
    graph_spec: ArenaEnvGraphSpec | None,
    resource_usage: ResourceUsage,
) -> None:
    """Write a completed Run's environment definition, timings and resource usage to its output directory.

    Args:
        run_output_dir: The Run's output directory.
        result: The completed Run's result.
        graph_spec: Graph spec the Run's environment was built from, or None for a Python environment.
        resource_usage: Resource usage measured over the Run.
    """
    write_run_environment_definition(run_output_dir, graph_spec)
    write_run_timings(run_output_dir)
    write_run_resource_usage(run_output_dir, resource_usage)


def write_run_environment_definition(run_output_dir: Path, graph_spec: ArenaEnvGraphSpec | None) -> Path | None:
    """Write the graph spec a Run builds its environment from to its output directory.

    Args:
        run_output_dir: The Run's output directory.
        graph_spec: Graph spec with per-Run overrides applied, or None for a Python environment.

    Returns:
        Path of the written file, or None when there is no graph spec to write.
    """
    # Python environments are built from a registered factory and typed config, so they have no graph spec to write.
    # Their config is already recorded in the Experiment definition.
    if graph_spec is None:
        return None
    run_output_dir.mkdir(parents=True, exist_ok=True)
    environment_definition_path = run_output_dir / ARENA_SINGLE_RUN_ENVIRONMENT_DEFINITION_FILENAME
    graph_spec.write_yaml(environment_definition_path)
    return environment_definition_path
