# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tracked-event behavior against controlled cube and bowl pose histories."""

import math
import torch

from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.progress_tracking.progress_tracker import ProgressTracker
from isaaclab_arena_examples.cube_into_bowl_v1_predicates import BOWL, CUBE, TABLE, cube_into_bowl_events


class _Scene:
    device = "cpu"

    def __init__(self, num_envs=1):
        self.num_envs = num_envs
        self.arena_world = self
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self.poses = {name: torch.zeros((num_envs, 7), dtype=torch.float64) for name in (CUBE, BOWL, TABLE)}
        for pose in self.poses.values():
            pose[:, 6] = 1
        criteria = CompletionCriteria("dummy", predicate_sequence=[lambda env: env.episode_length_buf < 0])
        self.tracker = ProgressTracker(
            [criteria], self.num_envs, self.device, env=self, tracked_events=cube_into_bowl_events(None)
        )

    def get_pose_w(self, name):
        return self.poses[name]

    def get_position_w(self, name):
        return self.get_pose_w(name)[:, :3]

    def set_rotation(self, name, angle_deg, axis=0):
        half_angle = math.radians(angle_deg) / 2
        self.poses[name][:, 3:] = 0
        self.poses[name][:, 3 + axis] = math.sin(half_angle)
        self.poses[name][:, 6] = math.cos(half_angle)

    def step(self, *, bowl_roll=0, bowl_yaw=0, cube_height=0.04, cube_x=0.2):
        if bowl_yaw:
            self.set_rotation(BOWL, bowl_yaw, axis=2)
        else:
            self.set_rotation(BOWL, bowl_roll)
        self.poses[CUBE][:, 0] = cube_x
        self.poses[CUBE][:, 2] = self.poses[TABLE][:, 2] + cube_height
        self.episode_length_buf += 1
        self.tracker.step(self, step_index=self.episode_length_buf)

    def occurrences(self, env_id=0):
        return [(event.name, event.step) for event in self.tracker.get_tracked_event_occurrences()[env_id]]


def test_bowl_tips_after_upright_and_two_consecutive_steps():
    scene = _Scene()
    for roll in (30, 30, 15, 26, 25, 26, 20):
        scene.step(bowl_roll=roll)
    scene.step(bowl_yaw=180)
    assert scene.occurrences() == []

    for roll in (26, 26, 30, 20, 30, 30):
        scene.step(bowl_roll=roll)
    assert scene.occurrences() == [("bowl_tipped", 10)]

    for roll in (14, 26, 26):
        scene.step(bowl_roll=roll)
    assert scene.occurrences() == [("bowl_tipped", 10), ("bowl_tipped", 17)]


def test_bowl_tilt_uses_table_normal():
    scene = _Scene()
    scene.set_rotation(TABLE, 35)
    for roll in (35, 45, 45, 64, 64):
        scene.step(bowl_roll=roll)
    assert scene.occurrences() == [("bowl_tipped", 5)]


def test_bowl_rearms_on_the_first_upright_step_after_tipping():
    scene = _Scene()
    for roll in (15, 26, 26, 15, 26, 26):
        scene.step(bowl_roll=roll)
    assert scene.occurrences() == [("bowl_tipped", 3), ("bowl_tipped", 6)]


def test_cube_requires_full_lift_then_two_low_and_far_steps():
    scene = _Scene()
    for height in (0.13, 0.13, 0.13, 0.116, 0.04, 0.04):
        scene.step(cube_height=height)
    assert scene.occurrences() == []

    for _ in range(4):
        scene.step(cube_height=0.117)
    for height, x in ((0.02, 0.13), (0.065, 0.13), (0.04, 0.0), (0.04, 0.12), (0.021, 0.121), (0.064, 0.121)):
        scene.step(cube_height=height, cube_x=x)
    assert scene.occurrences() == [("cube_returned_low_away_from_bowl", 16)]

    # An immediate new lift counts from its first high sample.
    scene.poses[TABLE][:, 2] = 0.75
    for _ in range(4):
        scene.step(cube_height=0.13)
    for _ in range(4):
        scene.step()
    assert scene.occurrences() == [("cube_returned_low_away_from_bowl", 16), ("cube_returned_low_away_from_bowl", 22)]


def test_partial_reset_clears_only_the_restarted_environment():
    scene = _Scene(num_envs=2)
    for _ in range(4):
        scene.step(cube_height=0.13)
    scene.step(bowl_roll=30)
    scene.tracker.reset([0])
    scene.episode_length_buf[0] = 0
    scene.step(bowl_roll=30)

    assert scene.occurrences(0) == []
    assert scene.occurrences(1) == [("bowl_tipped", 6), ("cube_returned_low_away_from_bowl", 6)]


def test_checkpoint_restores_partial_event_streaks():
    source = _Scene(num_envs=2)
    for _ in range(4):
        source.step(cube_height=0.13)
    source.step(bowl_roll=30)

    restored = _Scene()
    restored.episode_length_buf[0] = source.episode_length_buf[1]
    restored.tracker.restore_checkpoint_state(0, source.tracker.checkpoint_state(1))
    restored.step(bowl_roll=30)

    assert restored.occurrences() == [("bowl_tipped", 6), ("cube_returned_low_away_from_bowl", 6)]
