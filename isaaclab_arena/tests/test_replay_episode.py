# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import h5py
import json
import torch
import yaml

import pytest

from isaaclab_arena.evaluation.replay_episode import _select_dataset, _StateComparison
from isaaclab_arena.tests.utils.constants import TestConstants
from isaaclab_arena.tests.utils.subprocess import run_subprocess


def _second_step(env):
    return env.episode_length_buf == 2


def replay_test_events(arena_env):
    from isaaclab_arena.progress_tracking.tracked_event_cfg import TrackedEventCfg

    assert arena_env.name == "pick_and_place_maple_table"
    return [TrackedEventCfg("second_step", [_second_step])]


def test_replay_compares_post_action_physics(tmp_path):
    pose = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    with h5py.File(tmp_path / "recorded.hdf5", "w") as demo:
        demo["actions"] = torch.zeros((2, 1)).numpy()
        demo["states/rigid_object/cube/root_pose"] = pose.repeat(2, 1).numpy()
        demo["states/kinematics/hand/position"] = torch.zeros((2, 3)).numpy()
        comparison = _StateComparison(demo, atol=0.01)
        pose[:, -1] *= -1
        state = {"rigid_object": {"cube": {"root_pose": pose}}}
        comparison.check(1, state)
        assert comparison.result()["status"] == "matched"
        pose[:, 0] += 0.25
        comparison.check(2, state)
        assert comparison.result()["first_mismatch"] == {
            "step": 2,
            "field": "rigid_object/cube/root_pose",
            "max_abs_error": 0.25,
        }


def test_split_dataset_requires_unambiguous_demo(tmp_path):
    run = tmp_path / "pickup"
    run.mkdir()
    for filename in ("dataset_pickup_rebuild0.hdf5", "dataset_pickup_rebuild0_failed.hdf5"):
        with h5py.File(run / filename, "w") as dataset:
            dataset.create_group("data/demo_0")
    with pytest.raises(AssertionError, match="Found 2 datasets"):
        _select_dataset(tmp_path, "pickup", 0, "demo_0", None)
    selected = "pickup/dataset_pickup_rebuild0_failed.hdf5"
    assert str(_select_dataset(tmp_path, "pickup", 0, "demo_0", selected)) == selected


@pytest.mark.with_subprocess
def test_selected_demo_runs_native_tracked_event_on_replay(tmp_path):
    config = tmp_path / "experiment.yaml"
    config.write_text(
        """
runs:
  pickup:
    environment:
      type: pick_and_place_maple_table
      episode_length_s: 0.2
    environment_builder:
      record_trajectories: true
      num_envs: 1
      tracked_event_factories: [isaaclab_arena.tests.test_replay_episode:replay_test_events]
    policy:
      type: zero_action
    num_rebuilds: 2
    rollout_limit:
      num_episodes_per_rebuild: [1, 2]
""",
        encoding="utf-8",
    )
    output = tmp_path / "original"
    run_subprocess([
        TestConstants.python_path,
        "-m",
        "isaaclab_arena.evaluation.experiment_runner",
        "--experiment_config",
        str(config),
        "--experiment_output_directory",
        str(output),
    ])
    report = tmp_path / "replay.json"
    run_subprocess([
        TestConstants.python_path,
        "-m",
        "isaaclab_arena.evaluation.replay_episode",
        "--experiment_config",
        str(config),
        "--evaluation",
        str(output),
        "--run",
        "pickup",
        "--rebuild",
        "1",
        "--demo",
        "demo_1",
        "--event_factory",
        "isaaclab_arena.tests.test_replay_episode:replay_test_events",
        "--checkpoint_event",
        "second_step",
        "--output",
        str(report),
    ])
    result = json.loads(report.read_text(encoding="utf-8"))
    assert result["tracked_event_factories"] == ["isaaclab_arena.tests.test_replay_episode:replay_test_events"]
    assert result["source"]["rebuild"] == 1
    assert result["source"]["episode_in_env"] == 1
    assert result["source"]["success"] is False
    replay = result["replay"]
    assert replay["steps"] == result["source"]["episode_length"] == 3
    assert replay["matches_source_boundary"] and replay["truncated"]
    assert replay["state_comparison"]["checked_steps"] == 3
    assert replay["tracked_events"] == [{"name": "second_step", "step": 2}]
    (reference,) = replay["event_checkpoints"]
    assert reference["provenance"] == "action_replay"
    assert reference["recorded_episode"]["episode_in_env"] == 1
    assert reference["recorded_episode"]["demo"] == "demo_1"
    checkpoint_path = report.parent / reference["path"]
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    assert checkpoint["policy_state"] is None and not checkpoint["terminal"]

    resumed_config = yaml.safe_load(config.read_text(encoding="utf-8"))
    run = resumed_config["runs"]["pickup"]
    run["num_rebuilds"] = 1
    run["rollout_limit"] = {"num_episodes": 1}
    run["environment_builder"]["record_trajectories"] = False
    run.update(resume_checkpoint=str(checkpoint_path), fresh_policy=True)
    branch = tmp_path / "branch.yaml"
    branch.write_text(yaml.safe_dump(resumed_config), encoding="utf-8")
    run_subprocess([
        TestConstants.python_path,
        "-m",
        "isaaclab_arena.evaluation.experiment_runner",
        "--experiment_config",
        str(branch),
        "--experiment_output_directory",
        str(tmp_path / "branch"),
    ])
    branch_result = json.loads((tmp_path / "branch" / "arena_experiment_result.json").read_text(encoding="utf-8"))
    (episode,) = branch_result["runs"]["pickup"]["rebuilds"][0]["episodes"]
    assert episode["resumed_from"]["recorded_episode"] == reference["recorded_episode"]
    assert episode["resumed_from"]["step"] == 2 and episode["resumed_from"]["fresh_policy"]
    assert episode["episode_length"] == 3
