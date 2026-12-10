# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of policy_runner.py. test_experiment_runner.py covers the policy rollouts through the Experiment Runner."""

import pytest

from isaaclab_arena.tests.utils.constants import TestConstants
from isaaclab_arena.tests.utils.subprocess import run_subprocess

NUM_STEPS = 2

_IGNORE_POLICY_RUNNER_DEPRECATION = pytest.mark.filterwarnings("ignore:policy_runner.py is deprecated:FutureWarning")
"""Marks a test of another policy_runner.py behavior, which also emits the script's deprecation warning."""


@pytest.mark.with_subprocess
def test_zero_action_policy():
    """Run a short zero-action rollout through policy_runner.py as a smoke test."""
    run_subprocess([
        TestConstants.python_path,
        f"{TestConstants.evaluation_dir}/policy_runner.py",
        "--policy_type",
        "zero_action",
        "--num_steps",
        str(NUM_STEPS),
        "kitchen_pick_and_place",
        "--embodiment",
        "franka_ik",
        "--object",
        "cracker_box",
    ])


class _SimulationStarted(Exception):
    """Raised by the SimulationAppContext stand-in when policy_runner.py starts Isaac Sim."""


def _fail_when_simulation_starts(_args_cli):
    raise _SimulationStarted


def test_policy_runner_warns_that_it_is_deprecated(monkeypatch):
    """Warn before startup that policy_runner.py is deprecated in favor of experiment_runner.py."""
    from isaaclab_arena.evaluation import policy_runner

    monkeypatch.setattr(policy_runner, "SimulationAppContext", _fail_when_simulation_starts)
    monkeypatch.setattr("sys.argv", ["policy_runner.py", "--policy_type", "zero_action", "cube_goal_pose"])

    with pytest.warns(FutureWarning, match=r"policy_runner\.py is deprecated and will be removed in v0\.6"):
        with pytest.raises(_SimulationStarted):
            policy_runner.main()


@_IGNORE_POLICY_RUNNER_DEPRECATION
def test_record_viewport_video_rejects_viz_none_before_simulation_starts(monkeypatch):
    """--viz none disables every visualizer, so viewport recording fails before Isaac Sim starts."""
    from isaaclab_arena.evaluation import policy_runner

    monkeypatch.setattr(policy_runner, "SimulationAppContext", _fail_when_simulation_starts)
    monkeypatch.setattr(
        "sys.argv",
        [
            "policy_runner.py",
            "--viz",
            "none",
            "--record_viewport_video",
            "--policy_type",
            "zero_action",
            "cube_goal_pose",
        ],
    )

    with pytest.raises(AssertionError, match="--viz none disables all visualizers"):
        policy_runner.main()


@_IGNORE_POLICY_RUNNER_DEPRECATION
def test_distributed_evaluation_warns_about_deprecation(monkeypatch):
    """Warn before startup that multi-GPU evaluation with --distributed is deprecated."""
    from isaaclab_arena.evaluation import policy_runner

    monkeypatch.setattr(policy_runner, "SimulationAppContext", _fail_when_simulation_starts)
    monkeypatch.setattr("sys.argv", ["policy_runner.py", "--distributed"])

    with pytest.warns(FutureWarning, match="--distributed and torchrun is deprecated"):
        with pytest.raises(_SimulationStarted):
            policy_runner.main()
