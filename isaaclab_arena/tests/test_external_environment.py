# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run the external environment example as an Arena plugin.

Importing the example registers ``my_package_franka_table``. Only child processes import it, through a test plugin,
so the registries of the pytest process hold Arena's own components only.
"""

import subprocess
from pathlib import Path

import pytest

from isaaclab_arena.evaluation.arena_experiment_result import ArenaExperimentResult
from isaaclab_arena.tests.utils.arena_plugins import (
    EXAMPLE_PLUGIN_MODULE,
    environment_with_python_path,
    write_installed_plugin_metadata,
)
from isaaclab_arena.tests.utils.constants import TestConstants
from isaaclab_arena.tests.utils.subprocess import run_subprocess

NUM_STEPS = 2


@pytest.fixture
def example_plugin_python_path(tmp_path: Path) -> Path:
    """Directory that, on ``PYTHONPATH``, installs the external environment example as an Arena plugin."""
    site_directory = tmp_path / "site"
    write_installed_plugin_metadata(site_directory, {"franka_table_example": EXAMPLE_PLUGIN_MODULE})
    return site_directory


_ENVIRONMENT_SUBCOMMAND_SCRIPT = f"""
from isaaclab_arena.assets.registries import EnvironmentRegistry
from isaaclab_arena_environments.cli import _environment_cfg_from_cli, get_isaaclab_arena_environments_cli_parser

# environment_runner.py selects an environment by its subcommand in this parser. Building the parser loads the
# installed plugins, so my_package_franka_table is a subcommand only if the plugin registered it.
args_cli = get_isaaclab_arena_environments_cli_parser().parse_args(["my_package_franka_table", "--object", "mug"])
environment_factory_type = EnvironmentRegistry().get_component_by_name(args_cli.example_environment)
environment_cfg = _environment_cfg_from_cli(environment_factory_type, args_cli)

# The plugin has imported the example already, so this import registers nothing.
from {EXAMPLE_PLUGIN_MODULE} import ExternalFrankaTableEnvironmentCfg

assert environment_cfg == ExternalFrankaTableEnvironmentCfg(object="mug"), environment_cfg
print("PLUGIN_ENVIRONMENT_CFG_BUILT")
"""


def test_environment_subcommand_builds_the_plugin_environment_cfg(example_plugin_python_path):
    """Build my_package_franka_table's config from the environment subcommand that environment_runner.py parses."""
    result = subprocess.run(
        [TestConstants.python_path, "-c", _ENVIRONMENT_SUBCOMMAND_SCRIPT],
        capture_output=True,
        text=True,
        timeout=600,
        env=environment_with_python_path(example_plugin_python_path),
    )

    assert result.returncode == 0, f"building the plugin environment's config failed:\n{result.stderr}"
    assert "PLUGIN_ENVIRONMENT_CFG_BUILT" in result.stdout.splitlines()


@pytest.mark.with_subprocess
def test_experiment_runner_runs_the_plugin_environment(tmp_path, example_plugin_python_path):
    """Run my_package_franka_table from a command-line Run.

    This also checks that plugins load after Isaac Sim starts.
    """
    experiment_output_directory = tmp_path / "output"

    run_subprocess(
        [
            TestConstants.python_path,
            f"{TestConstants.evaluation_dir}/experiment_runner.py",
            "runs.franka_table.environment.type=my_package_franka_table",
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

    sys.argv = ["external_environment_interop_test", "--task", "my_package_franka_table", "--object", "cracker_box"]
    remaining_args = environment_registration_callback()

    assert remaining_args == [], remaining_args
    print("GYM_TASK=" + gym.spec("my_package_franka_table").id)
"""


@pytest.mark.with_subprocess
def test_isaac_lab_registration_callback_registers_the_plugin_environment(example_plugin_python_path):
    """Register my_package_franka_table with Isaac Lab through --task.

    Isaac Lab scripts register it the same way with an external callback.
    """
    result = run_subprocess(
        [TestConstants.python_path, "-c", _REGISTRATION_CALLBACK_SCRIPT],
        env=environment_with_python_path(example_plugin_python_path),
        capture_output=True,
    )

    assert "GYM_TASK=my_package_franka_table" in result.stdout.splitlines()
