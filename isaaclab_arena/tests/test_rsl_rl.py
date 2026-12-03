# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Round-trip tests for RSL-RL: train a policy then evaluate it with the Experiment Runner."""

import glob
import os
import time
import yaml
from pathlib import Path

import pytest

from isaaclab_arena.tests.test_experiment_runner import read_run_statuses, run_experiment_runner
from isaaclab_arena.tests.utils.constants import TestConstants
from isaaclab_arena.tests.utils.subprocess import run_subprocess

NUM_STEPS = 2
EVALUATION_RUN_NAME = "rsl_rl_evaluation"


def run_rl_train(
    example_environment: str,
    embodiment: str | None = None,
    object_name: str | None = None,
    num_envs: int = 1,
    max_iterations: int = 1,
) -> str:
    """Train an RSL-RL policy for a single iteration and return the checkpoint path.

    Uses Arena's bridge to Isaac Lab's unified training entry point with the environment registration callback.
    The training script saves params/agent.yaml alongside the checkpoint, which is
    required by RslRlActionPolicy at inference time.
    """
    train_script = f"{TestConstants.repo_root}/isaaclab_arena/scripts/train.py"
    args = [
        TestConstants.python_path,
        train_script,
        "--rl_library",
        "rsl_rl",
        "--external_callback",
        "isaaclab_arena.environments.isaaclab_interop.environment_registration_callback",
        "--task",
        example_environment,
        "--num_envs",
        str(num_envs),
        "--max_iterations",
        str(max_iterations),
    ]
    if embodiment is not None:
        args += ["--embodiment", embodiment]
    if object_name is not None:
        args += ["--object", object_name]

    t_start = time.time()
    run_subprocess(args)

    # Find the most recently written checkpoint produced by this training run.
    log_pattern = os.path.join(TestConstants.repo_root, "logs", "rsl_rl", "**", "*.pt")
    checkpoints = [f for f in glob.glob(log_pattern, recursive=True) if os.path.getmtime(f) >= t_start]
    if not checkpoints:
        raise RuntimeError("Training completed but no checkpoint was found under logs/rsl_rl/")
    return max(checkpoints, key=os.path.getmtime)


def evaluate_with_experiment_runner(
    checkpoint_path: str,
    environment_type: str,
    embodiment: str,
    object_name: str,
    experiment_directory: Path,
) -> dict[str, str]:
    """Evaluate an RSL-RL checkpoint in one Experiment Runner Run.

    Args:
        checkpoint_path: Path to the RSL-RL checkpoint the Run's policy loads.
        environment_type: Registered environment name, set as the Run's ``environment.type``.
        embodiment: Registered embodiment name, set as the Run's ``environment.embodiment``.
        object_name: Registered object name, set as the Run's ``environment.object``.
        experiment_directory: Directory for the Experiment YAML file and the Experiment output.

    Returns:
        Each Run's status, keyed by Run name.
    """
    # Write the Run to a YAML file, so the checkpoint path needs no quoting as an override value.
    experiment_config = {
        "runs": {
            EVALUATION_RUN_NAME: {
                "environment": {"type": environment_type, "embodiment": embodiment, "object": object_name},
                "policy": {"type": "rsl_rl", "checkpoint_path": checkpoint_path},
                "rollout_limit": {"num_steps": NUM_STEPS},
            },
        }
    }
    experiment_config_path = experiment_directory / "rsl_rl_evaluation.yaml"
    experiment_config_path.write_text(yaml.safe_dump(experiment_config, sort_keys=False), encoding="utf-8")
    experiment_output_directory = experiment_directory / "output"
    run_experiment_runner(
        str(experiment_config_path),
        extra_args=["--experiment_output_directory", str(experiment_output_directory)],
    )
    return read_run_statuses(experiment_output_directory)


# TODO(xinjie.yao, 2026.04.01): Add a test case for num_episodes once it's enabled
@pytest.mark.with_subprocess
def test_rl_train_and_eval_lift_object(monkeypatch, tmp_path):
    # Kit forks during startup; avoid OpenBLAS worker teardown racing with those forks.
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")

    checkpoint_path = run_rl_train(
        example_environment="lift_object",
        embodiment="franka_ik",
        object_name="dex_cube",
    )
    run_statuses = evaluate_with_experiment_runner(
        checkpoint_path=checkpoint_path,
        environment_type="lift_object",
        embodiment="franka_ik",
        object_name="dex_cube",
        experiment_directory=tmp_path,
    )
    assert run_statuses == {EVALUATION_RUN_NAME: "completed"}
