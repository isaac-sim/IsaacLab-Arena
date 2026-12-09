# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for pick and place built as an Isaac Lab MDP2 environment from Arena's environment, on Newton."""

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

NUM_ENVS = 2
OBJECT_NAME = "pick_up_object"
DESTINATION_NAME = "destination_location"


def _make_mdp2_pick_and_place_env(episode_budget: int, tracked_events: dict | None = None):
    """Build the registered Maple-table pick-and-place environment with DROID joint position actions, without cameras,
    as an MDP2 environment, whose task has ``tracked_events``, MDP2 subtasks by event name.

    Returns:
        The environment, the Arena environment, and the builder.
    """
    import argparse

    from isaaclab_experimental.envs import MDP2RLEnv

    from isaaclab_arena.assets.registries import EnvironmentRegistry
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.utils.physics_backend import PhysicsBackend
    from isaaclab_arena_environments.cli import (
        add_environment_cli_args,
        build_environment_from_cli,
        ensure_environments_registered,
    )

    ensure_environments_registered()
    factory_type = EnvironmentRegistry().get_component_by_name("pick_and_place_maple_table")
    parser = argparse.ArgumentParser()
    add_environment_cli_args(parser, factory_type)
    args = parser.parse_args(["--embodiment", "droid_abs_joint_pos"])
    args.enable_cameras = False
    arena = build_environment_from_cli(factory_type, args)
    if tracked_events:
        arena.task.get_mdp2_tracked_events = lambda: tracked_events
    builder_cfg = ArenaEnvBuilderCfg(
        env_type="mdp2", num_envs=NUM_ENVS, seed=42, placement_seed=42, presets=PhysicsBackend.NEWTON
    )
    builder = ArenaEnvBuilder(arena, builder_cfg)
    cfg, _ = builder.build_env_cfg()
    cfg.sim.device = "cuda:0"
    cfg.episode_budget = episode_budget
    return MDP2RLEnv(cfg), arena, builder


def _move_object(env, positions) -> None:
    """Put the object at rest at ``positions`` in the world frame, upright."""
    import torch

    pick_up_object = env.scene[OBJECT_NAME]
    pose = pick_up_object.data.root_link_pose_w.torch.clone()
    pose[:, :3] = positions
    pose[:, 3:] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=env.device)
    pick_up_object.write_root_pose_to_sim_index(root_pose=pose)
    pick_up_object.write_root_velocity_to_sim_index(root_velocity=torch.zeros(env.num_envs, 6, device=env.device))


def _place_in_world_0_and_drop_in_world_1(env, arena) -> dict:
    """Let the object come to rest, lift it, then put it above the bowl in world 0 and below the table in world 1, and
    return the records of the two episodes."""
    import torch

    env.reset()
    actions = torch.zeros(env.num_envs, env.single_action_space.shape[0], device=env.device)
    actions[:, :7] = env.scene["robot"].data.default_joint_pos.torch[:, :7]
    for _ in range(10):  # The object comes to rest on the table.
        env.step(actions)
    pick_up_object, destination = env.scene[OBJECT_NAME], env.scene[DESTINATION_NAME]
    _move_object(
        env, pick_up_object.data.root_link_pose_w.torch[:, :3] + torch.tensor([0.0, 0.0, 0.1], device=env.device)
    )
    env.step(actions)
    targets = destination.data.root_link_pose_w.torch[:, :3] + torch.tensor([0.0, 0.0, 0.08], device=env.device)
    below_table = torch.tensor([0.0, 0.0, arena.task.background_scene.object_min_z - 0.5], device=env.device)
    targets[1] = env.scene.env_origins[1] + below_table
    _move_object(env, targets)
    for _ in range(200):
        env.step(actions)
        if env.episodes_completed == NUM_ENVS:
            break
    assert env.episodes_completed == NUM_ENVS
    return env.episode_records()


def _test_mdp2_pick_and_place_progress(simulation_app) -> bool:
    from isaaclab_arena.progress_tracking.progress_tracking_utils import _predicate_repr

    env, arena, builder = _make_mdp2_pick_and_place_env(episode_budget=NUM_ENVS)
    try:
        records = _place_in_world_0_and_drop_in_world_1(env, arena)
        by_world = {int(world): k for k, world in enumerate(records["world"].tolist())}
        placed, dropped = by_world[0], by_world[1]
        # World 0 was done with the predicates in order, the last at the step the episode ended, as a success.
        steps = [
            records[f"progress/pick_and_place.{name}"][placed].item()
            for name in ("object_is_above_height", "object_on_destination")
        ]
        assert 0 <= steps[0] < steps[1] == records["length"][placed].item()
        assert records["progress/task"][placed].item() == steps[1]
        assert records["termination/success"][placed].item() == 1.0
        assert records["progress/score"][placed].item() == pytest.approx(1.0)
        # World 1 dropped the object after lifting it, and was not done.
        assert records["termination/object_dropped"][dropped].item() == 1.0
        assert records["progress/task"][dropped].item() == -1.0
        assert records["progress/pick_and_place.object_is_above_height"][dropped].item() >= 0
        # Both objects were lifted by 0.1 m and then moved away.
        displacements = records["object_maximum_displacement"].tolist()
        assert all(displacement > 0.1 for displacement in displacements)

        # The episode results hold the progress that a manager-based environment records, named after the task's
        # completion criterion.
        criterion = arena.task.get_termination_cfg().success[0]
        names = [_predicate_repr(predicate) for predicate, _ in criterion.get_sequence("default_sequence")]
        results = builder.episode_results.from_records(records)
        # The task's episode recorder term, which the MDP2 task records as a quantity of the same name.
        assert [result["object_maximum_displacement"] for result in results] == pytest.approx(displacements)
        progress = results[placed]["progress"]
        assert progress["overall_score"] == pytest.approx(1.0) and progress["all_complete"]
        assert progress["criteria_by_name"] == {
            "pick_and_place": {
                "score": pytest.approx(1.0),
                "is_complete": True,
                "completed_sequences": 1,
                "total_sequences": 1,
                "active_predicates": {"default_sequence": None},
            }
        }
        assert [(event["step"], event["predicate_index"], event["predicate_name"]) for event in progress["events"]] == [
            (step, index, name) for index, (step, name) in enumerate(zip(steps, names))
        ]
        assert [event["score_delta"] for event in progress["events"]] == pytest.approx([1 / 2] * 2)
        assert progress["consecutive_step_summary"] == [{
            "criteria_name": "pick_and_place",
            "sequence_name": "default_sequence",
            "predicate_index": 1,
            "predicate_name": names[1],
            "consecutive_steps": arena.task.placement_consecutive_steps,
            "required_steps": arena.task.placement_consecutive_steps,
            "status": "completed",
            "first_satisfied_step": steps[1],
        }]
        # The task has no tracked events, so the progress lists none, as a manager-based environment's does.
        assert "tracked_events" not in progress
        # The dropped object was lifted, so the first of the two predicates was done, and it waited to be placed.
        progress = results[dropped]["progress"]
        assert progress["overall_score"] == pytest.approx(1 / 2) and not progress["all_complete"]
        assert progress["criteria_by_name"]["pick_and_place"]["active_predicates"] == {"default_sequence": names[1]}
        assert [event["predicate_index"] for event in progress["events"]] == [0]
        (requirement,) = progress["consecutive_step_summary"]
        assert requirement["status"] == "active" and requirement["first_satisfied_step"] is None
    finally:
        env.close()
    return True


@pytest.mark.with_newton
def test_mdp2_pick_and_place_progress():
    assert run_function_with_persistent_simulation_app(_test_mdp2_pick_and_place_progress)


def _test_mdp2_pick_and_place_tracked_events(simulation_app) -> bool:
    from isaaclab_experimental import mdp2

    # A tracked event, as Arena's TrackedEventCfg: each time the object is lifted, which neither success nor the score
    # counts.
    lifted = mdp2.Milestone(mdp2.quantities.object_is_above_height, repeat=True, tracked=True)
    env, arena, builder = _make_mdp2_pick_and_place_env(episode_budget=NUM_ENVS, tracked_events={"lifted": lifted})
    try:
        records = _place_in_world_0_and_drop_in_world_1(env, arena)
        results = builder.episode_results.from_records(records, events=env.episode_events())
        lifted_at = records["progress/pick_and_place.object_is_above_height"].long().tolist()
        for k, result in enumerate(results):
            progress = result["progress"]
            assert progress["tracked_event_names"] == ["lifted"]
            assert progress["control_step_dt"] == pytest.approx(env.step_dt)
            # The episode's first lift is the step at which the criterion's lift predicate was done.
            assert progress["tracked_events"][0] == {"name": "lifted", "step": lifted_at[k]}
        by_world = {result["env_id"]: (k, result) for k, result in enumerate(results)}
        # World 1 lifted the object once before dropping it below the table.
        assert len(by_world[1][1]["progress"]["tracked_events"]) == 1
        # The tracked event does not change success or the score.
        placed, result = by_world[0]
        assert records["termination/success"][placed].item() == 1.0
        assert records["progress/score"][placed].item() == pytest.approx(1.0)
        assert result["progress"]["overall_score"] == pytest.approx(1.0) and result["progress"]["all_complete"]
    finally:
        env.close()
    return True


@pytest.mark.with_newton
def test_mdp2_pick_and_place_tracked_events():
    assert run_function_with_persistent_simulation_app(_test_mdp2_pick_and_place_tracked_events)
