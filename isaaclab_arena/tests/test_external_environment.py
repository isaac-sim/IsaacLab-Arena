# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run the external environment example as an Arena plugin.

Importing the example registers ``franka_table``. Only child processes import it, through a test plugin, so the
registries of the pytest process hold Arena's own components only.
"""

import subprocess
from pathlib import Path

import pytest

from isaaclab_arena.evaluation.arena_experiment_result import ArenaExperimentResult
from isaaclab_arena.tests.utils.arena_plugins import environment_with_python_path, write_installed_plugin_metadata
from isaaclab_arena.tests.utils.constants import TestConstants
from isaaclab_arena.tests.utils.subprocess import run_subprocess

NUM_STEPS = 2

EXAMPLE_MODULE = "isaaclab_arena_examples.external_environments.franka_table_environment"


@pytest.fixture
def example_plugin_python_path(tmp_path: Path) -> Path:
    """Directory that, on ``PYTHONPATH``, installs the external environment example as an Arena plugin."""
    site_directory = tmp_path / "site"
    write_installed_plugin_metadata(site_directory, {"franka_table_example": EXAMPLE_MODULE})
    return site_directory


_REGISTRY_LOOKUP_SCRIPT = """
from isaaclab_arena.assets.registries import AssetRegistry, EnvironmentRegistry, TaskRegistry
from isaaclab_arena_environments.cli import (
    _environment_cfg_from_cli,
    ensure_environments_registered,
    get_isaaclab_arena_environments_cli_parser,
)

ensure_environments_registered()
environment_registry = EnvironmentRegistry()
environment_factory_type = environment_registry.get_component_by_name("franka_table")
print("ENVIRONMENT=" + environment_factory_type.__qualname__)
print("ENVIRONMENT_CFG=" + environment_registry.get_environment_cfg_types()["franka_table"].__qualname__)
print("TASK=" + TaskRegistry().get_task_by_name("SuccessAfterNStepsTask").__module__)
print("EMBODIMENT=" + AssetRegistry().get_asset_by_name("franka_ik_soft").__qualname__)

# environment_runner.py selects an environment by its subcommand in this parser.
args_cli = get_isaaclab_arena_environments_cli_parser().parse_args(["franka_table", "--object", "mug"])
print("SUBCOMMAND=" + args_cli.example_environment)
print("SUBCOMMAND_CFG=" + repr(_environment_cfg_from_cli(environment_factory_type, args_cli)))
"""


def test_plugin_registers_the_example_environment_task_and_embodiment(example_plugin_python_path):
    """Find the example's components by the names that runners, environment YAML and environment subcommands use."""
    result = subprocess.run(
        [TestConstants.python_path, "-c", _REGISTRY_LOOKUP_SCRIPT],
        capture_output=True,
        text=True,
        timeout=600,
        env=environment_with_python_path(example_plugin_python_path),
    )

    assert result.returncode == 0, f"looking up the plugin's components failed:\n{result.stderr}"
    output_lines = result.stdout.splitlines()
    assert "ENVIRONMENT=ExternalFrankaTableEnvironment" in output_lines
    assert "ENVIRONMENT_CFG=ExternalFrankaTableEnvironmentCfg" in output_lines
    assert f"TASK={EXAMPLE_MODULE}" in output_lines
    assert "EMBODIMENT=SoftFrankaIKEmbodiment" in output_lines
    assert "SUBCOMMAND=franka_table" in output_lines
    assert "SUBCOMMAND_CFG=ExternalFrankaTableEnvironmentCfg(enable_cameras=False, object='mug')" in output_lines


@pytest.mark.with_subprocess
def test_experiment_runner_runs_the_plugin_environment(tmp_path, example_plugin_python_path):
    """Run franka_table from a command-line Run, which also checks that plugins load after Isaac Sim starts."""
    experiment_output_directory = tmp_path / "output"

    run_subprocess(
        [
            TestConstants.python_path,
            f"{TestConstants.evaluation_dir}/experiment_runner.py",
            "runs.franka_table.environment.type=franka_table",
            "runs.franka_table.environment.object=cracker_box",
            "runs.franka_table.policy.type=zero_action",
            f"runs.franka_table.rollout_limit.num_steps={NUM_STEPS}",
            "--experiment_output_directory",
            str(experiment_output_directory),
        ],
        env=environment_with_python_path(example_plugin_python_path),
    )

    experiment_result = ArenaExperimentResult.from_experiment_output(experiment_output_directory)
    assert {run_name: run_data["status"] for run_name, run_data in experiment_result.runs.items()} == {
        "franka_table": "completed"
    }


# The callback starts Isaac Sim itself when no app is running. SimulationAppContext starts it here instead, so that
# it also shuts the app down at the end of the process.
_REGISTRATION_CALLBACK_SCRIPT = """
import sys

from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext

with SimulationAppContext(get_isaaclab_arena_cli_parser().parse_args([])):
    import gymnasium as gym

    from isaaclab_arena.environments.isaaclab_interop import environment_registration_callback

    sys.argv = ["external_environment_interop_test", "--task", "franka_table", "--object", "cracker_box"]
    remaining_args = environment_registration_callback()

    assert remaining_args == [], remaining_args
    print("GYM_TASK=" + gym.spec("franka_table").id)
"""


@pytest.mark.with_subprocess
def test_isaac_lab_registration_callback_registers_the_plugin_environment(example_plugin_python_path):
    """Register franka_table with Isaac Lab through --task, as Isaac Lab scripts do with an external callback."""
    result = run_subprocess(
        [TestConstants.python_path, "-c", _REGISTRATION_CALLBACK_SCRIPT],
        env=environment_with_python_path(example_plugin_python_path),
        capture_output=True,
    )

    assert "GYM_TASK=franka_table" in result.stdout.splitlines()
