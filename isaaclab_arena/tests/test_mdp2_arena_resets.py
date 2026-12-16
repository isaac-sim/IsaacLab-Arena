# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check the samples and scene state that survive partial MDP2 resets."""

import torch
from types import SimpleNamespace

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_samples(simulation_app, replay):
    from isaaclab_arena.mdp2.arena_resets import EpisodeSamples
    from isaaclab_arena.variations.recorded_variation_samples import EpisodeVariationRecord, RebuildVariationRecord
    from isaaclab_arena.variations.variation_recorder import VariationRecord, VariationRecorder
    from isaaclab_arena.variations.variation_replay_scheduler import VariationReplayScheduler

    recorder = VariationRecorder()
    mass = recorder.records["cube.mass"] = VariationRecord("cube.mass")
    scene = recorder.records["scene.color"] = VariationRecord("scene.color")
    scene.record_buildtime_sample(["red"])
    layout = recorder.placement_record = VariationRecord("placement")
    scheduler = None
    if replay:
        source = RebuildVariationRecord({}, [EpisodeVariationRecord({}) for _ in range(3)])
        scheduler = VariationReplayScheduler(source)
    samples = EpisodeSamples(recorder, scheduler)
    samples.startup(None)
    samples.begin(torch.tensor([True, True]))
    layout.record_runtime_sample([{"id": 4}, {"id": 5}], [0, 1], [0, 0])
    mass.record_runtime_sample(torch.tensor([1.0, 2.0]), [0, 1], [0, 0])

    # Env 1 resets inside step(), before the caller can read its finished episode.
    samples.begin(torch.tensor([False, True]))
    layout.record_runtime_sample([{"id": 6}], [1], [1])
    mass.record_runtime_sample(torch.tensor([3.0]), [1], [1])
    samples.begin(torch.tensor([False, False]))
    for env_id, episode, index in [(1, 0, 1), (0, 0, 0), (1, 1, 2)]:
        expected = {"placement": {"id": index + 4}, "variations": {"cube.mass": index + 1, "scene.color": "red"}}
        if replay:
            expected["replay_source_record_index"] = index
        assert samples.episode_samples(env_id, episode) == expected
    assert mass.sample_for_episode(1, 0) is None
    assert layout.sample_for_episode(1, 0) is None

    # A new build starts at zero, keeping only the build-time draw.
    samples.startup(None)
    samples.begin(torch.tensor([True, False]))
    initial = samples.episode_samples(0, 0)
    assert initial["variations"] == {"scene.color": "red"}
    assert "placement" not in initial
    if replay:
        assert initial["replay_source_record_index"] == 0
    return True


@pytest.mark.parametrize("replay", [False, True])
def test_partial_reset_preserves_outgoing_samples(replay):
    assert run_function_with_persistent_simulation_app(_test_samples, replay=replay)


def _test_root_pose_reset(simulation_app, kind):
    from isaaclab_arena.mdp2.scene_events import root_pose_event
    from isaaclab_arena.utils.pose import Pose, PosePerEnv, PoseRange
    from isaaclab_arena.utils.velocity import Velocity

    origins = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    mask = torch.tensor([False, True])
    poses = torch.full((2, 7), -1.0)
    velocities = torch.full((2, 6), -1.0)
    pose = Pose(position_xyz=(1.0, 2.0, 3.0))
    if kind == "range":
        # A zero-width range must set the absolute local pose, even on repeated resets.
        spec = PoseRange(position_xyz_min=pose.position_xyz, position_xyz_max=pose.position_xyz)
        event = root_pose_event("cube", spec, None)
        kwargs = dict(event.params, rng=torch.arange(2, dtype=torch.int32))
    else:
        spec = PosePerEnv([Pose.identity(), pose]) if kind == "per_env" else pose
        velocity = Velocity(linear_xyz=(0.0, 1.0, 0.0)) if kind == "fixed" else None
        event = root_pose_event("cube", spec, velocity)
        ctx = SimpleNamespace(inputs={"env_origins": origins}, cache={}, num_worlds=2)
        event.term.init(ctx)
        kwargs = {"cache": ctx.cache}
    for _ in range(2):
        event.term.torch.compute(mask, origins, poses, velocities, **kwargs)
        assert poses[1].tolist() == [11.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]
        assert velocities[1].tolist() == [0.0, float(kind == "fixed"), 0.0, 0.0, 0.0, 0.0]
        assert (poses[0] == -1).all() and (velocities[0] == -1).all()
    return True


@pytest.mark.parametrize("kind", ["fixed", "per_env", "range"])
def test_root_pose_reset_only_moves_selected_envs(kind):
    assert run_function_with_persistent_simulation_app(_test_root_pose_reset, kind=kind)
