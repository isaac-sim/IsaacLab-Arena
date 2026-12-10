# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json
import yaml

import pytest

from isaaclab_arena.tests.utils.constants import TestConstants
from isaaclab_arena.tests.utils.subprocess import run_subprocess


def _step_two(env):
    return env.episode_length_buf == 2


def _step_three(env):
    return env.episode_length_buf == 3


def _timeout(env):
    return env.episode_length_buf >= env.max_episode_length


def build_events(environment):
    from isaaclab_arena.progress_tracking.tracked_event_cfg import TrackedEventCfg

    return [
        TrackedEventCfg("step_two", [_step_two]),
        TrackedEventCfg("step_three", [_step_three]),
        TrackedEventCfg("timeout", [_timeout]),
    ]


def test_headless_checkpoint_accepts_viewer_scene_queries_and_still_checks_physics():
    from isaaclab_arena.evaluation.event_checkpoints import _check_configuration

    headless = {"physics": {"enable_scene_query_support": False, "solver_type": 1}}
    viewer = {"physics": {"enable_scene_query_support": True, "solver_type": 1}}
    _check_configuration(headless, viewer)
    with pytest.raises(AssertionError, match="enable_scene_query_support"):
        _check_configuration(viewer, headless)
    viewer["physics"]["solver_type"] = 0
    with pytest.raises(AssertionError, match="solver_type"):
        _check_configuration(headless, viewer)


def test_checkpoint_command_selects_only_its_source_run(tmp_path):
    from isaaclab_arena.evaluation.experiment_runner import _read_checkpoint_run

    experiment = {
        "shared": {"environment": {"type": "cube_goal_pose"}, "policy": {"type": "zero_action"}},
        "runs": {
            "other": {},
            "pickup": {
                "environment_builder": {"num_envs": 4, "seed": 17},
                "num_rebuilds": 2,
                "rollout_limit": {"num_episodes_per_rebuild": [8, 8]},
                "recorded_variation_samples_paths": ["first.jsonl", "second.jsonl"],
            },
        },
    }
    (tmp_path / "arena_experiment_definition.yaml").write_text(yaml.safe_dump(experiment))
    path = tmp_path / "pickup/event_checkpoints/state.pt"
    runs = _read_checkpoint_run(path)["runs"]
    assert list(runs) == ["pickup"]
    assert runs["pickup"]["environment_builder"] == {"num_envs": 1, "seed": 17, "recorded_variation_samples_path": None}
    assert runs["pickup"]["recorded_variation_samples_paths"] is None
    assert runs["pickup"]["num_rebuilds"] == 1 and runs["pickup"]["rollout_limit"] == {"num_episodes": 1}
    assert runs["pickup"]["resume_checkpoint"] == str(path)


@pytest.mark.with_subprocess
def test_checkpoint_branches_from_nonterminal_event(tmp_path):
    import h5py
    import torch

    from isaaclab_arena.evaluation.event_checkpoints import EventCheckpointHandler

    run = {
        "environment": {
            "type": "pick_and_place_maple_table",
            "episode_length_s": 0.3,
            "embodiment": "droid_abs_joint_pos",
        },
        "environment_builder": {
            "num_envs": 2,
            "tracked_event_factories": [f"{__name__}:build_events"],
            "record_trajectories": True,
        },
        "policy": {"type": "zero_action"},
        "checkpoint_events": ["step_two", "step_three", "timeout"],
        "rollout_limit": {"num_episodes": 2},
    }

    def evaluate(name):
        config = tmp_path / f"{name}.yaml"
        config.write_text(yaml.safe_dump({"runs": {"cube": run}}))
        output = tmp_path / name
        run_subprocess([
            TestConstants.python_path,
            "-m",
            "isaaclab_arena.evaluation.experiment_runner",
            "--experiment_config",
            str(config),
            "--experiment_output_directory",
            str(output),
        ])
        folder = output / "cube"
        rows = (folder / "episode_results_rebuild0.jsonl").read_text().splitlines()
        return folder, [json.loads(row) for row in rows]

    original, rows = evaluate("original")
    source = next(row for row in rows if row["env_id"] == 1)
    step_two, step_three, terminal = source["event_checkpoints"]
    assert terminal["terminal"] and terminal["step"] == source["episode_length"]
    assert torch.load(original / terminal["path"], weights_only=True)["observation"] is None
    with pytest.raises(AssertionError, match="terminal"):
        EventCheckpointHandler([], original / terminal["path"], tmp_path, "branch", 0)
    # The checkpoint path selects the saved Run, including its trajectory recording setting.
    run_subprocess([
        TestConstants.python_path,
        "-m",
        "isaaclab_arena.evaluation.experiment_runner",
        "--resume_checkpoint",
        str(original / step_two["path"]),
        "--experiment_output_directory",
        str(tmp_path / "branch"),
    ])
    branch = tmp_path / "branch/cube"
    resumed = json.loads((branch / "episode_results_rebuild0.jsonl").read_text())
    assert resumed["resumed_from"]["env_id"] == 1
    assert resumed["resumed_from"]["step"] == 2
    assert resumed["episode_length"] == source["episode_length"]
    assert resumed["progress"]["tracked_events"] == source["progress"]["tracked_events"]
    first_checkpoint, last_checkpoint = resumed["event_checkpoints"]
    assert first_checkpoint["step"] == 3
    assert last_checkpoint["terminal"] and last_checkpoint["step"] == terminal["step"]
    origin = json.loads((branch / "resume_origin_rebuild0.json").read_text())
    assert origin == resumed["resumed_from"]
    saved = torch.load(original / step_two["path"], weights_only=True)
    with h5py.File(branch / "dataset_cube_rebuild0.hdf5") as file:
        demo = file["data/demo_0"]
        assert len(demo["actions"]) == resumed["episode_length"] - origin["step"]
        for category in ("articulation", "rigid_object"):
            for asset, source_fields in saved["scene"][category].items():
                recorded = demo[f"initial_state/{category}/{asset}"]
                for field, expected_value in source_fields.items():
                    torch.testing.assert_close(torch.from_numpy(recorded[field][()]), expected_value)
    expected = torch.load(original / step_three["path"], weights_only=True)
    actual = torch.load(branch / first_checkpoint["path"], weights_only=True)
    for asset in expected["scene"]["articulation"]:
        torch.testing.assert_close(
            actual["scene"]["articulation"][asset]["joint_position"],
            expected["scene"]["articulation"][asset]["joint_position"],
            atol=0.02,
            rtol=0,
        )
