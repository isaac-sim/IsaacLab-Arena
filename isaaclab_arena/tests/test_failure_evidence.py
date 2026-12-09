# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import h5py
import json
import numpy as np

import imageio_ffmpeg

from isaaclab_arena.evaluation.arena_experiment_result import ARENA_EXPERIMENT_DEFINITION_FILENAME
from isaaclab_arena.evaluation.failure_evidence import inventory_failure_evidence


def _demo(data, name, env_id, episode, success, steps=3):
    demo = data.create_group(name)
    demo["episode_id/env_id"] = [env_id]
    demo["episode_id/episode_in_env"] = [episode]
    demo["actions"] = np.zeros((steps, 7))
    demo["initial_state/rigid_object/cube/root_pose"] = [[0, 0, 0, 1, 0, 0, 0]]
    demo["initial_state/rigid_object/cube/root_velocity"] = [[0, 0, 0, 0, 0, 0]]
    demo.attrs["success"] = success


def _video(path, frames=2):
    encoder = imageio_ffmpeg.write_frames(str(path), (16, 16), fps=15)
    encoder.send(None)
    try:
        for _ in range(frames):
            encoder.send(bytes(16 * 16 * 3))
    finally:
        encoder.close()


def _write_result(root, rebuilds, **run_metadata):
    (root / "arena_experiment_result.json").write_text(
        json.dumps({
            "git_stamp": {"git_sha": "abc", "git_branch": "main"},
            "experiment_name": "demo",
            "runs": {
                "cube": {
                    "end_timestamp_ns": 3,
                    "status": "completed",
                    "policy_variant": "pi05",
                    "environment": {"name": "cube", "definition": "", "tags": []},
                    "rebuilds": rebuilds,
                    **run_metadata,
                }
            },
        })
    )


def _episode(env_id, episode, success):
    return {"env_id": env_id, "episode_in_env": episode, "episode_length": 3, "success": success}


def test_inventory_joins_by_identity_across_rebuilds_and_outcomes(tmp_path):
    run_dir = tmp_path / "cube"
    run_dir.mkdir()
    config = tmp_path / "demo.yaml"
    config.write_text(
        "shared: {environment: {type: cube}, policy: {type: pi05}, rollout_limit: {num_episodes: 4}}\n"
        "runs: {cube: {num_rebuilds: 2}}\n"
    )
    rebuilds = []
    for index, env_ids in enumerate(((1, 0), (0,))):
        with h5py.File(run_dir / f"dataset_cube_rebuild{index}.hdf5", "w") as dataset:
            data = dataset.create_group("data")
            if index == 0:
                data.attrs["env_args"] = json.dumps({"sim_args": {"dt": 0.005, "decimation": 4}})
            for ordinal, env_id in enumerate(env_ids):
                _demo(data, f"demo_{ordinal}", env_id, 0, env_id == 1)
                _video(run_dir / f"robot-cam-rebuild{index}-env{env_id}-wrist-episode-0.mp4")
        rebuilds.append({"index": index, "episodes": [_episode(e, 0, e == 1) for e in sorted(env_ids)]})
    _write_result(tmp_path, rebuilds)

    report = inventory_failure_evidence(
        tmp_path, experiment_config=config, overrides=["runs.cube.rollout_limit.num_episodes=3"]
    )

    assert report["ready"], report
    assert report["runs"]["cube"]["requested"] == report["runs"]["cube"]["completed"] == 3
    assert [item["trajectory"]["demo"] for item in report["episodes"]] == ["demo_1", "demo_0", "demo_0"]
    assert [item["success"] for item in report["episodes"]] == [False, True, False]
    assert report["episodes"][2]["videos"] == {"wrist": "cube/robot-cam-rebuild1-env0-wrist-episode-0.mp4"}
    assert report["episodes"][2]["video_fps"] == {"wrist": 15.0}
    assert report["episodes"][2]["control_step_dt"] is None
    assert report["episodes"][0]["video_fps"] == {"wrist": 15.0}
    assert report["episodes"][0]["control_step_dt"] == 0.02

    _write_result(tmp_path, rebuilds, requested_episodes_per_rebuild=[2, 1])
    assert inventory_failure_evidence(tmp_path) == report
    mismatched = inventory_failure_evidence(tmp_path, experiment_config=config)
    assert not mismatched["ready"]
    assert any("disagree with the supplied" in issue for issue in mismatched["issues"])
    (tmp_path / ARENA_EXPERIMENT_DEFINITION_FILENAME).write_text(config.read_text())
    assert inventory_failure_evidence(tmp_path) == mismatched
    (tmp_path / ARENA_EXPERIMENT_DEFINITION_FILENAME).write_text(
        config.read_text().replace("num_episodes: 4", "num_episodes: '${oc.env:EPISODES_ON_PRODUCER}'")
    )
    assert inventory_failure_evidence(tmp_path) == report


def test_inventory_reports_bad_evidence_without_inferring_an_identity(tmp_path):
    run_dir = tmp_path / "cube"
    run_dir.mkdir()
    config = tmp_path / "demo.yaml"
    config.write_text(
        "shared: {environment: {type: cube}, policy: {type: pi05}}\nruns: {cube: {rollout_limit: {num_episodes: 5}}}\n"
    )
    records = [_episode(0, i, False) for i in range(4)]
    _write_result(tmp_path, [{"index": 0, "episodes": records}])
    with h5py.File(run_dir / "dataset_cube_rebuild0.hdf5", "w") as dataset:
        data = dataset.create_group("data")
        for i in range(2):
            _demo(data, f"demo_{i}", 0, 0, False)
        _demo(data, "demo_5", 0, 1, True, steps=2)
        data.create_group("demo_2")
        _demo(data, "demo_3", 0, 8, False)
    (run_dir / "robot-cam-rebuild0-env0-wrist-episode-0.mp4").write_bytes(b"not a video")
    (run_dir / "replay").mkdir()
    _video(run_dir / "replay" / "robot-cam-rebuild0-env0-wrist-episode-2.mp4")
    _video(run_dir / "replayed-rebuild0-env0-wrist-episode-2.mp4")
    _video(run_dir / "robot-cam-rebuild0-env0-wrist-episode-1.mp4", 1)
    report = inventory_failure_evidence(tmp_path, experiment_config=config)
    assert not report["ready"]
    assert report["runs"]["cube"]["ready"] == 0
    assert any("requested 5 episodes, found 4" in i for i in report["issues"])
    assert any("demo_2 has no valid episode_id" in i for i in report["issues"])
    assert any("no matching episode result" in i for i in report["issues"])
    assert "Expected one matching HDF5 demo, found 2" in report["episodes"][0]["issues"]
    assert any("Unreadable video" in i for i in report["episodes"][0]["issues"])
    assert any("outcome disagrees" in i for i in report["episodes"][1]["issues"])
    assert any("1 frames, expected 2" in i for i in report["episodes"][1]["issues"])
    assert "Missing original camera video" in report["episodes"][2]["issues"]


def test_inventory_missing_rebuild_camera_and_initial_state(tmp_path):
    run_dir = tmp_path / "cube"
    run_dir.mkdir()
    _write_result(tmp_path, [{"index": 0, "episodes": [_episode(0, 0, True)]}])
    with h5py.File(run_dir / "dataset_cube_rebuild0_failed.hdf5", "w") as dataset:
        demo = dataset.create_group("data/demo_3")
        demo["episode_id/env_id"] = [0]
        demo["episode_id/episode_in_env"] = [0]
        demo["actions"] = np.ones((3, 1))
    _video(run_dir / "robot-cam-rebuild0-env0-wrist-episode-0.mp4")
    report = inventory_failure_evidence(tmp_path, cameras=["wrist", "side"])
    assert report["runs"]["cube"]["requested"] is None
    assert report["episodes"][0]["issues"] == [
        "Trajectory is missing initial scene state",
        "Expected one video for camera side, found 0",
    ]
