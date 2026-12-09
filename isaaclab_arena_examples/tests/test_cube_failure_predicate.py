# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_outside_bowl_event(_app):
    import torch

    from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
    from isaaclab_arena.progress_tracking.progress_tracker import ProgressTracker
    from isaaclab_arena.tasks.pick_and_place_task import PickAndPlaceTask
    from isaaclab_arena_examples.generate_failure_predicates.reference_predicates import cube_events

    count = 4
    cube_position_W = torch.tensor([[0.3, 0, 0.03]]).repeat(count, 1)
    bowl_position_W = torch.zeros_like(cube_position_W)
    velocities = torch.zeros_like(cube_position_W)
    hand_position_W = torch.ones_like(cube_position_W)
    world = Mock()

    def bounds(name):
        center = cube_position_W if name == "cube" else bowl_position_W
        half_size = {"cube": 0.03, "table": 0.0, "bowl": 0.08}[name]
        return SimpleNamespace(min_point=center - half_size, max_point=center + half_size)

    world.get_aabb_w.side_effect = bounds
    world.get_pose_w.return_value = cube_position_W
    world.get_root_linear_velocity_w.return_value = velocities
    world.get_root_angular_velocity_w.return_value = velocities
    gripper = Mock()
    gripper.get_position_w.return_value = hand_position_W
    task = Mock(spec=PickAndPlaceTask)
    task.pick_up_object = SimpleNamespace(name="cube", registry_name="rubiks_cube_hot3d_robolab")
    task.destination_location = SimpleNamespace(name="bowl", registry_name="bowl_ycb_robolab")
    definition = SimpleNamespace(task=task, scene=SimpleNamespace(assets={"table": None}), embodiment=Mock())
    definition.embodiment.get_gripper.return_value = gripper
    env = SimpleNamespace(num_envs=count, arena_world=world, scene=SimpleNamespace(deformable_objects={}))
    criteria = [CompletionCriteria("success", predicate_sequence=[lambda env: torch.zeros(count, dtype=torch.bool)])]
    tracker = ProgressTracker(criteria, count, "cpu", tracked_events=cube_events(definition))
    steps = torch.zeros(count, dtype=torch.long)

    def step():
        steps.add_(1)
        tracker.step(env, steps)

    step()  # All four start on the table.
    cube_position_W[:3, 2] += 0.12
    step()
    cube_position_W[:3, 2] -= 0.12
    cube_position_W[1, 0] = 0.0  # Over the bowl.
    hand_position_W[2] = cube_position_W[2]  # Still held.
    step()
    tracker.reset([2])
    steps[2] = 0
    hand_position_W[2, 2] += 0.2  # Earlier lift belongs to the previous episode.
    for _ in range(4):
        step()
    occurrences = tracker.get_tracked_event_occurrences()
    assert [(event.name, event.step) for event in occurrences[0]] == [("cube_settled_outside_bowl_after_lift", 5)]
    assert all(len(occurrences[env_id]) == 0 for env_id in (1, 2, 3))
    assert not tracker.is_complete().any()
    return True


def test_outside_bowl_event():
    assert run_function_with_persistent_simulation_app(_test_outside_bowl_event)
