# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run a Gym-registered Lab task through the same evaluation path as Arena environments."""

import h5py

import pytest

from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg, EmbodimentCamerasCfg
from isaaclab_arena.environments.arena_environment_factory import LabMDP2EnvironmentCfg
from isaaclab_arena.evaluation.arena_run import ArenaRunCfg, RolloutLimitCfg
from isaaclab_arena.policy.zero_action_policy import ZeroActionPolicyCfg
from isaaclab_arena.recording.episode_results import read_episode_records
from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

CARTPOLE = "isaaclab_tasks_experimental:Isaac-Cartpole-MDP2"


def _test_lab_episode_api(simulation_app):
    from dataclasses import fields

    from isaaclab_experimental.envs import MDP2RLEnvCfg

    assert "record_step_results" not in {field.name for field in fields(MDP2RLEnvCfg)}, (
        "This Lab version provides per-step episode results. Address the IsaacLab#9821 TODOs "
        "in Arena's evaluation and recording code, then remove this test."
    )
    return True


def test_lab_episode_api():
    assert run_function_with_persistent_simulation_app(_test_lab_episode_api)


def _test_native_ovphysx_preset(simulation_app):
    from isaaclab_ov.physics import OvPhysxCfg

    from isaaclab_arena.environments.arena_environment_factory import load_lab_environment

    # Cartpole defaults to Newton, so a completed rollout alone cannot prove the preset took effect.
    run = ArenaRunCfg(
        name="balance",
        environment=LabMDP2EnvironmentCfg(gym_id=CARTPOLE),
        policy=ZeroActionPolicyCfg(),
        environment_builder=ArenaEnvBuilderCfg(
            presets="physx", visualizer=["none"], env_cfg_override={"seed": 123, "scene": {"num_envs": 7}}
        ),
    )
    _, cfg = load_lab_environment(run)
    assert isinstance(cfg.sim.physics, OvPhysxCfg)
    assert cfg.seed == 123
    assert run.environment_builder.num_envs == cfg.scene.num_envs == 7
    return True


def test_native_ovphysx_preset():
    assert run_function_with_persistent_simulation_app(_test_native_ovphysx_preset)


def _test_native_evaluation(simulation_app, output_dir, limit, record, expected_episodes):
    from isaaclab_arena.evaluation.run_execution import build_and_run

    # Cartpole has a 60 Hz control loop and no success termination. Its survival quantity
    # should appear in the report without turning an unknown outcome into a failure.
    run = ArenaRunCfg(
        name="balance",
        environment=LabMDP2EnvironmentCfg(gym_id=CARTPOLE),
        policy=ZeroActionPolicyCfg(),
        environment_builder=ArenaEnvBuilderCfg(
            num_envs=2,
            env_cfg_override={"task": {"terminations": {"time_out": {"episode_length_s": 0.05}}}},
            language_instruction="Balance the pole.",
            record_trajectories=record,
        ),
        rollout_limit=limit,
    )
    result = build_and_run(run, output_dir)
    assert result.placement_diagnostics is None
    rows = read_episode_records(output_dir / "episode_results_rebuild0.jsonl")
    assert [(row["env_id"], row["episode_in_env"]) for row in rows] == expected_episodes
    for row in rows:
        assert row["episode_length"] == 3
        assert row["truncated"] and not row["terminated"]
        assert row["termination_reasons"] == ["time_out"]
        assert row["language_instruction"] == "Balance the pole."
        assert row["success"] is None and row["success_rate"] == 1
        assert "progress" not in row
    if record:
        import torch

        from isaaclab_arena.policy.replay_action_policy import ReplayActionPolicy, ReplayActionPolicyCfg

        path = output_dir / "dataset_balance_rebuild0.hdf5"
        with h5py.File(path) as dataset:
            assert len(dataset["data"]) == len(rows)
            for name, demo in dataset["data"].items():
                assert "success" not in demo.attrs
                assert demo["actions"].shape == (3, 1)
                assert demo["obs/policy"].shape == (3, 4)
                policy = ReplayActionPolicy(
                    ReplayActionPolicyCfg(replay_file_path=str(path), episode_name=name, device="cpu")
                )
                try:
                    actions = torch.cat([policy.get_action(None, None) for _ in range(len(policy))])
                    torch.testing.assert_close(actions, torch.from_numpy(demo["actions"][:]))
                finally:
                    policy.dataset_file_handler.close()
    else:
        assert not list(output_dir.rglob("*.hdf5"))
    assert not list(output_dir.rglob("*.mp4"))
    return True


@pytest.mark.parametrize(
    "limit, record, expected_episodes",
    [
        pytest.param(RolloutLimitCfg(num_episodes=1), True, [(0, 0)], id="initially-idle"),
        pytest.param(RolloutLimitCfg(num_episodes=3), False, [(0, 0), (1, 0), (0, 1)], id="only-one-restart"),
        pytest.param(RolloutLimitCfg(num_steps=4), True, [(0, 0), (1, 0)], id="ignore-partial-episodes"),
        pytest.param(RolloutLimitCfg(num_steps=6), False, [(0, 0), (1, 0), (0, 1), (1, 1)], id="step-limited-restarts"),
    ],
)
@pytest.mark.with_newton
def test_native_evaluation(tmp_path, limit, record, expected_episodes):
    assert run_function_with_persistent_simulation_app(
        _test_native_evaluation, output_dir=tmp_path, limit=limit, record=record, expected_episodes=expected_episodes
    )


def _test_native_episode_events(simulation_app, output_dir):
    from unittest.mock import patch

    from isaaclab_experimental import mdp2

    from isaaclab_arena.environments.arena_environment_factory import load_lab_environment
    from isaaclab_arena.evaluation.run_execution import build_and_run

    # Both worlds finish together. Only the first starts another episode, so joining
    # the event history by world alone would duplicate its first two occurrences.
    run = ArenaRunCfg(
        name="balance",
        environment=LabMDP2EnvironmentCfg(gym_id=CARTPOLE),
        policy=ZeroActionPolicyCfg(),
        environment_builder=ArenaEnvBuilderCfg(
            num_envs=2,
            env_cfg_override={
                "record_episode_events": True,
                "task": {"terminations": {"time_out": {"episode_length_s": 0.05}}},
            },
        ),
        rollout_limit=RolloutLimitCfg(num_episodes=3),
    )
    gym_id, cfg = load_lab_environment(run)
    tick = mdp2.Quantity(mdp2.Term(torch=lambda step: (step % 2).float()), inputs={"step": mdp2.episode_length})
    cfg.task = mdp2.compose(
        cfg.task,
        mdp2.TaskCfg(quantities={"odd_step": tick}),
        tick=mdp2.Milestone(mdp2.quantities.odd_step, tracked=True, repeat=True),
    )
    with patch(
        "isaaclab_arena.environments.arena_environment_factory.load_lab_environment", return_value=(gym_id, cfg)
    ):
        build_and_run(run, output_dir)
    rows = read_episode_records(output_dir / "episode_results_rebuild0.jsonl")
    assert [(row["env_id"], row["episode_in_env"]) for row in rows] == [(0, 0), (1, 0), (0, 1)]
    for row in rows:
        assert row["progress"]["tracked_events"] == [{"name": "tick", "step": 1}, {"name": "tick", "step": 3}]
        assert row["success"] is None
    return True


@pytest.mark.with_newton
def test_native_episode_events(tmp_path):
    assert run_function_with_persistent_simulation_app(_test_native_episode_events, output_dir=tmp_path)


def _test_invalid_native_options(simulation_app, options, message):
    from isaaclab_arena.environments.arena_environment_factory import load_lab_environment

    run = ArenaRunCfg(
        name="balance",
        environment=LabMDP2EnvironmentCfg(gym_id=CARTPOLE),
        policy=ZeroActionPolicyCfg(),
        environment_builder=ArenaEnvBuilderCfg(**options),
    )
    with pytest.raises(AssertionError, match=message):
        load_lab_environment(run)
    return True


@pytest.mark.parametrize(
    "options, message",
    [
        ({"placement_seed": 1}, "placement solver"),
        ({"resolve_on_reset": True}, "placement solver"),
        ({"recorded_variation_samples_path": "samples.jsonl"}, "variations or placements"),
        ({"cameras": EmbodimentCamerasCfg(renderer="newton_warp")}, "declares its cameras"),
    ],
)
def test_native_environment_rejects_arena_scene_options(options, message):
    assert run_function_with_persistent_simulation_app(_test_invalid_native_options, options=options, message=message)


def _test_recording_observations(simulation_app):
    import gymnasium as gym
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from unittest.mock import Mock

    from isaaclab.sensors import CameraCfg
    from isaaclab_experimental import mdp2

    from isaaclab_arena.video.camera_observation_video_recorder import CameraObsVideoRecorder
    from isaaclab_arena.video.video_recording import add_mdp2_recording_observations

    cfg = SimpleNamespace(scene=SimpleNamespace(wrist=CameraCfg(data_types=["rgb"])), task=mdp2.TaskCfg())
    obs = {"policy": object(), "camera_obs": {}}
    env = Mock(spec=gym.Env)
    env.reset.return_value = (obs, {})
    env.step.return_value = (obs, 0, False, False, {})

    # The first call adds a recording-only group. The second sees a task that
    # already exposes camera observations to its policy.
    for expected in ({"policy": obs["policy"]}, obs):
        added = add_mdp2_recording_observations(cfg)
        group = cfg.task.observations["camera_obs"]
        assert group.terms["wrist"].inputs["image"] == mdp2.Entity("wrist").rgb
        with (
            TemporaryDirectory() as directory,
            CameraObsVideoRecorder(env, directory, fps=30, rgb_names=set(), hide_camera_obs=added) as evaluation,
        ):
            initial, _ = evaluation.reset()
            after_step, *_ = evaluation.step(None)
            assert initial == after_step == expected
            assert "camera_obs" in obs
    return True


def test_native_camera_recording_preserves_policy_observations():
    assert run_function_with_persistent_simulation_app(_test_recording_observations)
