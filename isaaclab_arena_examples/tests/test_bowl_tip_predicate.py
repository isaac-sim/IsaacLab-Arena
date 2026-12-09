# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_bowl_tip_requires_an_upright_bowl_and_two_tilted_steps(_app):
    import torch

    from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
    from isaaclab_arena.progress_tracking.progress_tracker import ProgressTracker
    from isaaclab_arena.tasks.pick_and_place_task import PickAndPlaceTask
    from isaaclab_arena_examples.generate_failure_predicates.bowl_tip_predicate import bowl_tip_events

    task = Mock(spec=PickAndPlaceTask)
    task.destination_location = SimpleNamespace(name="bowl", registry_name="bowl_ycb_robolab")
    definition = SimpleNamespace(task=task, scene=SimpleNamespace(assets={"table": None}))
    pose = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]).repeat(4, 1)
    poses = {"table": pose.clone(), "bowl": pose}
    env = SimpleNamespace(num_envs=4, arena_world=SimpleNamespace(get_pose_w=poses.__getitem__))
    success = CompletionCriteria("success", predicate_sequence=[lambda env: torch.zeros(4, dtype=torch.bool)])
    tracker = ProgressTracker([success], 4, "cpu", tracked_events=bowl_tip_events(definition))
    steps = torch.zeros(4, dtype=torch.long)

    def advance(angles):
        half_angle = torch.deg2rad(torch.tensor(angles, dtype=pose.dtype)) / 2
        pose[:, 3] = torch.sin(half_angle)
        pose[:, 6] = torch.cos(half_angle)
        steps.add_(1)
        tracker.step(env, steps)

    advance([0, 0, 0, 90])
    advance([60, 60, 60, 90])
    tracker.reset([2])  # Its upright predecessor and first tilted sample belong to its former episode.
    steps[2] = 0
    advance([60, 0, 60, 90])  # 0 tipped. 1 only rocked for one step. 3 began on its side.
    advance([80, 20, 60, 90])
    advance([0, 30, 70, 90])
    advance([0, float("nan"), 0, 90])
    advance([60, float("nan"), 0, 90])
    advance([60, 0, 0, 90])
    poses["table"][2, 3] = float("nan")
    advance([60, 0, 0, 90])
    advance([60, 0, 0, 90])
    # The last bowl is aligned with this tilted table. A subsequent change relative to the table tips it.
    poses["table"][3, 3:] = pose[3, 3:]
    advance([60, 0, 0, 90])
    poses["table"][3, 3:] = poses["table"][0, 3:]
    advance([60, 0, 0, 90])
    advance([60, 0, 0, 90])
    assert [[event.step for event in env_events] for env_events in tracker.get_tracked_event_occurrences()] == [
        [3, 8],
        [],
        [],
        [13],
    ]
    assert not tracker.is_complete().any()
    return True


def test_bowl_tip_requires_an_upright_bowl_and_two_tilted_steps():
    assert run_function_with_persistent_simulation_app(_test_bowl_tip_requires_an_upright_bowl_and_two_tilted_steps)
