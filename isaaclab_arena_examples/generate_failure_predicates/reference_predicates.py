# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Worked example of an observational event for the cube-into-bowl evaluation."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from isaaclab_arena.progress_tracking.tracked_event_cfg import TrackedEventCfg
from isaaclab_arena.tasks.predicates.object_settling import objects_below_velocity_thresholds
from isaaclab_arena.tasks.predicates.spatial import gripper_distance_from_object_exceeds_threshold
from isaaclab_arena.tasks.predicates.temporal import TrueForConsecutiveStepsCfg

if TYPE_CHECKING:
    import torch

    from isaaclab_arena.embodiments.gripper import Gripper
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnv


def _cube_clears_table(env: IsaacLabArenaManagerBasedRLEnv, cube: str) -> torch.Tensor:
    """Require the cube's entire bounds to clear the tabletop by five centimeters."""
    world = env.arena_world
    return world.get_aabb_w(cube).min_point[:, 2] > world.get_aabb_w("table").max_point[:, 2] + 0.05


def _settled_outside_bowl(env: IsaacLabArenaManagerBasedRLEnv, cube: str, bowl: str, gripper: Gripper) -> torch.Tensor:
    """Check for a slow cube at tabletop height, horizontally clear of the bowl and away from the gripper."""
    world = env.arena_world
    cube_bounds_W = world.get_aabb_w(cube)
    height_above_table = cube_bounds_W.min_point[:, 2] - world.get_aabb_w("table").max_point[:, 2]
    bowl_bounds_W = world.get_aabb_w(bowl)
    # Require complete separation along at least one horizontal axis. Ambiguous rim contacts can wait.
    outside = (
        (cube_bounds_W.max_point[:, :2] < bowl_bounds_W.min_point[:, :2])
        | (bowl_bounds_W.max_point[:, :2] < cube_bounds_W.min_point[:, :2])
    ).any(dim=1)
    slow = objects_below_velocity_thresholds(env, [cube], lin_vel_threshold=0.02, ang_vel_threshold=0.1)
    hand_clear = gripper_distance_from_object_exceeds_threshold(env, cube, gripper, distance_threshold_m=0.10)
    return (height_above_table.abs() <= 0.015) & outside & slow & hand_clear


def cube_events(arena_environment: IsaacLabArenaEnvironment) -> list[TrackedEventCfg]:
    """Flag a lifted cube that comes to rest back at table height outside the goal bowl."""
    from isaaclab_arena.tasks.pick_and_place_task import PickAndPlaceTask

    task = arena_environment.task
    assert isinstance(task, PickAndPlaceTask), "cube_events requires a pick-and-place task."
    assert task.pick_up_object.registry_name == "rubiks_cube_hot3d_robolab", "cube_events expects the Rubik's cube."
    assert task.destination_location.registry_name == "bowl_ycb_robolab", "cube_events expects the YCB bowl."
    assert "table" in arena_environment.scene.assets, "cube_events requires a tabletop scene entity named 'table'."
    cube = task.pick_up_object.name
    bowl = task.destination_location.name
    gripper = arena_environment.embodiment.get_gripper()
    return [
        TrackedEventCfg(
            name="cube_settled_outside_bowl_after_lift",
            predicate_sequence=[
                partial(_cube_clears_table, cube=cube),
                TrueForConsecutiveStepsCfg(
                    predicate=partial(_settled_outside_bowl, cube=cube, bowl=bowl, gripper=gripper),
                    required_steps=3,
                ),
            ],
        )
    ]
