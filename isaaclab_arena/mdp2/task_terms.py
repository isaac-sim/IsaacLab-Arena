# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""MDP2 terms of Arena tasks: success conditions and metrics."""

from __future__ import annotations

import math
import torch

from isaaclab_experimental.mdp2 import State, Term

from isaaclab_arena.tasks.predicates.spatial import (
    axial_distances_to_target,
    axis_alignment_cosine,
    speeds_below_thresholds,
)


def _seated_at_target(
    subject_pose_w: torch.Tensor,
    subject_vel_w: torch.Tensor,
    receiver_pose_w: torch.Tensor,
    *,
    target_offset_xyz: tuple[float, float, float],
    subject_offset_xyz: tuple[float, float, float],
    max_lateral: float,
    max_depth_below: float,
    max_height_above: float,
    max_tilt_rad: float,
    max_linear_speed: float,
    max_angular_speed: float,
) -> torch.Tensor:
    depth, lateral = axial_distances_to_target(subject_pose_w, receiver_pose_w, target_offset_xyz, subject_offset_xyz)
    axis_cosine = axis_alignment_cosine(subject_pose_w[:, 3:7], receiver_pose_w[:, 3:7])
    still = speeds_below_thresholds(subject_vel_w[:, :3], subject_vel_w[:, 3:6], max_linear_speed, max_angular_speed)
    in_depth = (depth >= -max_depth_below) & (depth <= max_height_above)
    return ((lateral <= max_lateral) & in_depth & (axis_cosine >= math.cos(max_tilt_rad)) & still).float()


seated_at_target = Term(torch=_seated_at_target)
"""1.0 where the subject point sits at a target point of the receiver, else 0.0, as the ``lateral_in_proximity``,
``depth_in_range``, ``tilt_axis_aligned``, and ``velocity_below_threshold`` predicates check together, with the same
functions. The points are ``subject_offset_xyz`` in the subject frame and ``target_offset_xyz`` in the receiver frame
[m]; distances are along and across the receiver's z axis."""


def _peak_speed(root_com_vel_w: torch.Tensor, peak_speed: torch.Tensor) -> torch.Tensor:
    torch.maximum(peak_speed, root_com_vel_w[:, :3].norm(dim=1), out=peak_speed)
    return peak_speed.clone()


peak_speed = Term(torch=_peak_speed, state={"peak_speed": State()})
"""The highest linear speed [m/s] the object reached in the episode, like the ``ObjectPeakSpeed`` episode recorder."""


def _at_goal_pose(
    root_link_pose_w: torch.Tensor, *, ranges: tuple, orientation: tuple, tolerance: float
) -> torch.Tensor:
    reached = torch.full_like(root_link_pose_w[:, 0], bool(ranges or orientation), dtype=torch.bool)
    for axis, lower, upper in ranges:
        value = root_link_pose_w[:, axis]
        reached &= (value >= lower) & (value <= upper)
    if orientation:
        # Both signs of a quaternion represent the same orientation. Keep the constants
        # as scalars so CUDA graph capture doesn't need a CPU-to-GPU tensor transfer.
        dot = sum(root_link_pose_w[:, 3 + i] * value for i, value in enumerate(orientation))
        reached &= dot.abs() >= math.cos(tolerance / 2)
    return reached.float()


at_goal_pose = Term(torch=_at_goal_pose)


def _is_placed_upright(root_link_pose_w: torch.Tensor, *, axis: str, threshold: float) -> torch.Tensor:
    from isaaclab_arena.affordances.placeable import get_object_axis_in_world_frame

    axis_W = get_object_axis_in_world_frame(root_link_pose_w[:, 3:7], axis)
    return (torch.acos(axis_W[:, 2].clamp(-1, 1)) < threshold).float()


is_placed_upright = Term(torch=_is_placed_upright)
