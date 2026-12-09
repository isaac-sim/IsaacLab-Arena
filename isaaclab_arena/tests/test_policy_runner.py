# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from pathlib import Path

import imageio.v2 as imageio
import pytest

from isaaclab_arena.tests.utils.constants import TestConstants
from isaaclab_arena.tests.utils.subprocess import run_subprocess

HEADLESS = True
NUM_STEPS = 2
VIEWPORT_VIDEO_NUM_STEPS = 5


def run_policy_runner(
    policy_type: str,
    example_environment: str,
    num_steps: int,
    embodiment: str | None = None,
    background: str | None = None,
    object_name: str | None = None,
    replay_file_path: str | None = None,
    checkpoint_path: str | None = None,
    episode_name: str | None = None,
    enable_cameras: bool = False,
    hydra_overrides: list[str] | None = None,
) -> None:
    args = [TestConstants.python_path, f"{TestConstants.evaluation_dir}/policy_runner.py"]
    args.append("--policy_type")
    args.append(policy_type)
    if policy_type == "replay":
        assert replay_file_path is not None, f"replay_file_path must be provided for policy_type {policy_type}"
        args.append("--replay_file_path")
        args.append(replay_file_path)
        if episode_name is not None:
            args.append("--episode_name")
            args.append(episode_name)
    if policy_type == "rsl_rl":
        assert checkpoint_path is not None, f"checkpoint_path must be provided for policy_type {policy_type}"
        args.append("--checkpoint_path")
        args.append(checkpoint_path)
    args.append("--num_steps")
    args.append(str(num_steps))
    if not HEADLESS:
        args.extend(["--viz", "kit"])
    if enable_cameras:
        args.append("--enable_cameras")
    # automatically detect if the env source is a graph spec yaml or an example-environment name
    # and pass the appropriate argument.
    # NOTE: --env_spec takes the next arg as its value, so example_environment must be
    # appended directly after it. Do not insert any other arg between these two lines.
    if example_environment.endswith((".yaml", ".yml")):
        args.append("--env_spec")
    args.append(example_environment)
    if embodiment is not None:
        args.append("--embodiment")
        args.append(embodiment)
    if background is not None:
        args.append("--background")
        args.append(background)
    if object_name is not None:
        args.append("--object")
        args.append(object_name)
    if hydra_overrides:
        args.extend(hydra_overrides)
    run_subprocess(args)


@pytest.mark.with_subprocess
def test_zero_action_policy():
    run_policy_runner(
        policy_type="zero_action",
        example_environment="kitchen_pick_and_place",
        embodiment="franka_ik",
        object_name="cracker_box",
        num_steps=NUM_STEPS,
    )


@pytest.mark.with_newton
def test_zero_action_policy_on_newton_without_kit():
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import STARTUP_COMPLETE_MARKER

    args = [TestConstants.python_path, f"{TestConstants.evaluation_dir}/policy_runner.py", "--presets", "newton"]
    args += ["--policy_type", "zero_action", "--num_steps", str(NUM_STEPS), "--num_envs", "2", "gear_insertion"]
    assert STARTUP_COMPLETE_MARKER not in run_subprocess(args, capture_output=True).stderr


@pytest.mark.with_subprocess
def test_replay_policy():
    run_policy_runner(
        policy_type="replay",
        replay_file_path=TestConstants.test_data_dir + "/test_demo_gr1_open_microwave.hdf5",
        example_environment="gr1_open_microwave",
        embodiment="gr1_pink",
        num_steps=NUM_STEPS,
    )


@pytest.mark.with_subprocess
@pytest.mark.parametrize("object_name", ["cracker_box", "tomato_soup_can"])
def test_zero_action_policy_with_objects(object_name):
    run_policy_runner(
        policy_type="zero_action",
        example_environment="gr1_open_microwave",
        embodiment="gr1_pink",
        object_name=object_name,
        num_steps=NUM_STEPS,
    )


def _viewport_video_policy_runner_args(output_base_dir: Path, extra_args: list[str] | None = None) -> list[str]:
    """Return a policy runner command that records the viewport of a short zero-action rollout."""
    return [
        TestConstants.python_path,
        f"{TestConstants.evaluation_dir}/policy_runner.py",
        "--policy_type",
        "zero_action",
        "--num_steps",
        str(VIEWPORT_VIDEO_NUM_STEPS),
        "--record_viewport_video",
        "--output_base_dir",
        str(output_base_dir),
        *(extra_args or []),
        "cube_goal_pose",
    ]


@pytest.mark.with_subprocess
def test_record_viewport_video_writes_a_rendered_mp4(tmp_path):
    """Without --viz or --enable_cameras, record the viewport from a headless Kit visualizer."""
    run_subprocess(_viewport_video_policy_runner_args(tmp_path))

    video_paths = list(tmp_path.rglob("*.mp4"))
    assert [path.name for path in video_paths] == ["viewport_0000.mp4"]
    with imageio.get_reader(str(video_paths[0])) as reader:
        frame_means = [np.asarray(frame).mean() for frame in reader]
    assert len(frame_means) == VIEWPORT_VIDEO_NUM_STEPS
    # A frame the renderer did not draw is black.
    assert frame_means[-1] > 10


def test_record_viewport_video_rejects_viz_none_before_simulation_starts(monkeypatch):
    """--viz none disables every visualizer, so viewport recording fails before Isaac Sim starts."""
    from isaaclab_arena.evaluation import policy_runner

    class SimulationStarted(Exception):
        pass

    def fail_when_simulation_starts(_args_cli):
        raise SimulationStarted

    monkeypatch.setattr(policy_runner, "SimulationAppContext", fail_when_simulation_starts)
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


def test_distributed_evaluation_warns_about_deprecation(monkeypatch):
    """Warn before startup that multi-GPU evaluation with --distributed is deprecated."""
    from isaaclab_arena.evaluation import policy_runner

    class StopBeforeSimulationStarts(Exception):
        pass

    def stop_before_simulation_starts(_args_cli):
        raise StopBeforeSimulationStarts

    monkeypatch.setattr(policy_runner, "SimulationAppContext", stop_before_simulation_starts)
    monkeypatch.setattr("sys.argv", ["policy_runner.py", "--distributed"])

    with pytest.warns(FutureWarning, match="--distributed and torchrun is deprecated"):
        with pytest.raises(StopBeforeSimulationStarts):
            policy_runner.main()
