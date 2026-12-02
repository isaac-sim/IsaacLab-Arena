# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import sys
from unittest.mock import patch

import pytest

from isaaclab_arena.tests.utils.arena_plugins import environment_with_python_path, write_arena_plugin_metadata
from isaaclab_arena.tests.utils.constants import TestConstants
from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app
from isaaclab_arena.tests.utils.subprocess import run_subprocess

HEADLESS = True
NUM_STEPS = 2

EXTERNAL_ENV_MODULE = "isaaclab_arena_examples.external_environments.franka_table_environment"
"""The external environment example, which registers the ``franka_table`` environment when imported."""


def _test_external_environment_registration_callback(_) -> bool:
    """Verify the Isaac Lab callback builds an environment that an external module registers."""
    import gymnasium as gym
    import importlib

    from isaaclab_arena.assets.registries import EnvironmentRegistry
    from isaaclab_arena.environments.isaaclab_interop import environment_registration_callback

    assert not EnvironmentRegistry().is_registered("franka_table")
    # This process loaded the Arena plugins before the test could declare one, so import the module the way
    # loading its plugin would.
    importlib.import_module(EXTERNAL_ENV_MODULE)
    callback_args = ["external_environment_interop_test", "--task", "franka_table", "--object", "cracker_box"]
    with patch.object(sys, "argv", callback_args):
        remaining_args = environment_registration_callback()

    assert remaining_args == []
    assert gym.spec("franka_table").id == "franka_table"
    return True


def test_external_environment_registration_callback():
    """Isaac Lab scripts can run an external Arena environment by its name through the callback."""
    result = run_function_with_persistent_simulation_app(_test_external_environment_registration_callback)
    assert result


@pytest.mark.with_subprocess
def test_external_environment_franka_table(tmp_path):
    """The Policy Runner runs an environment that an installed Arena plugin registers, by its name."""
    write_arena_plugin_metadata(tmp_path, EXTERNAL_ENV_MODULE)
    args = [
        TestConstants.python_path,
        f"{TestConstants.evaluation_dir}/policy_runner.py",
        "--policy_type",
        "zero_action",
        "--num_steps",
        str(NUM_STEPS),
    ]
    if not HEADLESS:
        args += ["--visualizer", "kit"]
    args += ["franka_table", "--object", "cracker_box"]
    run_subprocess(args, env=environment_with_python_path(tmp_path))
