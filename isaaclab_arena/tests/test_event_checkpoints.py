# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
import yaml

import pytest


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


@pytest.mark.with_subprocess
def test_checkpoint_branches_from_nonterminal_event(tmp_path):
    import h5py
    import torch

    from isaaclab_arena.evaluation.event_checkpoints import EventCheckpoints

    run = {
        "environment": {
            "type": "pick_and_place_maple_table",
            "episode_length_s": 0.3,
            "embodiment": "droid_abs_joint_pos",
        },
        "environment_builder": {"num_envs": 2, "tracked_event_factories": [f"{__name__}:build_events"]},
        "policy": {"type": "zero_action"},
        "checkpoint_events": ["step_two", "step_three", "timeout"],
        "rollout_limit": {"num_episodes": 2},
    }

    def evaluate(name):
        config = tmp_path / f"{name}.yaml"
        config.write_text(yaml.safe_dump({"runs": {"cube": run}}))
        output = tmp_path / name
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "isaaclab_arena.evaluation.experiment_runner",
                "--experiment_config",
                str(config),
                "--experiment_output_directory",
                str(output),
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout[-5000:] + result.stderr[-5000:]
        folder = output / "cube"
        rows = (folder / "episode_results_rebuild0.jsonl").read_text().splitlines()
        return folder, [json.loads(row) for row in rows]

    original, rows = evaluate("original")
    source = next(row for row in rows if row["env_id"] == 1)
    step_two, step_three, terminal = source["event_checkpoints"]
    assert terminal["terminal"] and terminal["step"] == source["episode_length"]
    assert torch.load(original / terminal["path"], weights_only=True)["observation"] is None
    with pytest.raises(AssertionError, match="terminal"):
        EventCheckpoints([], original / terminal["path"], True, tmp_path, "branch", 0)
    run["resume_checkpoint"] = str(original / step_two["path"])
    run["environment_builder"]["num_envs"] = 1
    run["environment_builder"]["record_trajectories"] = True
    run["rollout_limit"]["num_episodes"] = 1
    branch, (resumed,) = evaluate("branch")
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
