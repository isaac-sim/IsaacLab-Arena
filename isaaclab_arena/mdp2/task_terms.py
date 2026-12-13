# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""MDP2 terms of Arena tasks: success conditions and metrics."""

from __future__ import annotations

import math
import torch

import isaaclab.utils.math as math_utils
from isaaclab_experimental.mdp2 import State, Term, TermContext


def _z_axis(quat: torch.Tensor) -> torch.Tensor:
    """Return the z axis of ``(x, y, z, w)`` orientations, without constants from the host."""
    x, y, z, w = quat.unbind(-1)
    return torch.stack((2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)), dim=-1)


def _seated_at_target(
    subject_pose_w: torch.Tensor,
    subject_vel_w: torch.Tensor,
    receiver_pose_w: torch.Tensor,
    *,
    target_offset: tuple[float, float, float],
    max_lateral: float,
    max_depth_below: float,
    max_height_above: float,
    max_tilt_rad: float,
    max_linear_speed: float,
    max_angular_speed: float,
) -> torch.Tensor:
    q_W_R = receiver_pose_w[:, 3:7]
    t_R_T = torch.zeros_like(receiver_pose_w[:, :3])
    for axis, value in enumerate(target_offset):
        t_R_T[:, axis] = value
    t_W_T = receiver_pose_w[:, :3] + math_utils.quat_apply(q_W_R, t_R_T)
    # The subject origin relative to the target, in the target frame, which has the receiver's orientation.
    t_T_S = math_utils.quat_apply_inverse(q_W_R, subject_pose_w[:, :3] - t_W_T)
    lateral = t_T_S[:, :2].norm(dim=-1) <= max_lateral
    depth = (t_T_S[:, 2] >= -max_depth_below) & (t_T_S[:, 2] <= max_height_above)
    upright = (_z_axis(subject_pose_w[:, 3:7]) * _z_axis(q_W_R)).sum(-1) >= math.cos(max_tilt_rad)
    linear_still = subject_vel_w[:, :3].norm(dim=-1) <= max_linear_speed
    angular_still = subject_vel_w[:, 3:6].norm(dim=-1) <= max_angular_speed
    return (lateral & depth & upright & linear_still & angular_still).float()


seated_at_target = Term(torch=_seated_at_target)
"""One where the subject sits at a target point of the receiver: within ``max_lateral`` [m] of it across the
receiver's z axis, between ``max_depth_below`` below and ``max_height_above`` above it along that axis [m], tilted
less than ``max_tilt_rad`` from the receiver's z axis, and slower than ``max_linear_speed`` [m/s] and
``max_angular_speed`` [rad/s]. The target is ``target_offset`` in the receiver frame [m]. Together, these are
the ``lateral_in_proximity``, ``depth_in_range``, ``tilt_axis_aligned``, and ``velocity_below_threshold`` predicates."""


def _peak_speed(root_com_vel_w: torch.Tensor, peak_speed: torch.Tensor) -> torch.Tensor:
    torch.maximum(peak_speed, root_com_vel_w[:, :3].norm(dim=1), out=peak_speed)
    return peak_speed.clone()


peak_speed = Term(torch=_peak_speed, state={"peak_speed": State()})
"""The highest linear speed [m/s] the object reached in the episode, like the ``ObjectPeakSpeed`` episode recorder."""


def _maximum_displacement(
    root_link_pose_w: torch.Tensor, start_w: torch.Tensor, has_start: torch.Tensor, largest: torch.Tensor
) -> torch.Tensor:
    t_W_O = root_link_pose_w[:, :3]
    # From the position after the episode's first step, which leaves out a short drop onto the support after spawning.
    first = has_start < 0.5
    start_w.copy_(torch.where(first[:, None], t_W_O, start_w))
    has_start.fill_(1.0)
    torch.maximum(largest, (t_W_O - start_w).norm(dim=-1), out=largest)
    return largest.clone()


maximum_displacement = Term(
    torch=_maximum_displacement,
    state={"start_w": State(("worlds", 3)), "has_start": State(), "largest": State()},
)
"""The largest distance [m] the object got from its position after the episode's first step, like the
``ObjectMaximumDisplacement`` episode recorder."""


def _at_rest(root_com_vel_w: torch.Tensor, max_linear_speed: float, max_angular_speed: float) -> torch.Tensor:
    """Return where an object is slower than ``max_linear_speed`` [m/s] and ``max_angular_speed`` [rad/s]."""
    linear_still = root_com_vel_w[:, :3].norm(dim=-1) < max_linear_speed
    angular_still = root_com_vel_w[:, 3:6].norm(dim=-1) < max_angular_speed
    return linear_still & angular_still


def _above_rest_height(
    root_link_pose_w: torch.Tensor,
    root_com_vel_w: torch.Tensor,
    rest_height: torch.Tensor,
    rested: torch.Tensor,
    *,
    max_linear_speed: float,
    max_angular_speed: float,
    distance: float,
) -> torch.Tensor:
    height = root_link_pose_w[:, 2]
    first_rest = _at_rest(root_com_vel_w, max_linear_speed, max_angular_speed) & (rested < 0.5)
    rest_height.copy_(torch.where(first_rest, height, rest_height))
    rested.copy_(torch.where(first_rest, torch.ones_like(rested), rested))
    return ((rested > 0.5) & (height > rest_height + distance)).float()


above_rest_height = Term(torch=_above_rest_height, state={"rest_height": State(), "rested": State()})
"""One where an object is more than ``distance`` [m] above the height at which it first came to rest in the episode,
slower than ``max_linear_speed`` [m/s] and ``max_angular_speed`` [rad/s], as ``object_is_above_height`` with
``use_settled_state``; zero before the object came to rest."""


def _on_destination(
    object_pose_w: torch.Tensor,
    object_vel_w: torch.Tensor,
    destination_pose_w: torch.Tensor,
    normal_force_matrix_w: torch.Tensor,
    object_center: torch.Tensor,
    destination_min: torch.Tensor,
    destination_max: torch.Tensor,
    *,
    force_threshold: float,
    max_linear_speed: float,
    support_cone_half_angle_rad: float,
) -> torch.Tensor:
    from isaaclab_arena.tasks.predicates.spatial import (
        contact_force_is_upward_support,
        object_bounds_center_over_destination,
        object_is_moving_slowly,
    )
    from isaaclab_arena_relations.utils.bounding_box import AxisAlignedBoundingBox

    # The center C of the object's bounds, and the destination D.
    t_W_C = object_pose_w[:, :3] + math_utils.quat_apply(object_pose_w[:, 3:7], object_center)
    over = object_bounds_center_over_destination(
        object_centroid_W=t_W_C,
        T_W_D=destination_pose_w[:, :7],
        destination_bounds_D=AxisAlignedBoundingBox(min_point=destination_min, max_point=destination_max),
    )
    # The sensor senses the object's one body and filters the destination's.
    support = contact_force_is_upward_support(
        normal_force_matrix_w[:, 0, 0, :], force_threshold, support_cone_half_angle_rad
    )
    return (over & support & object_is_moving_slowly(object_vel_w[:, :3], max_linear_speed)).float()


def _init_on_destination(ctx: TermContext, **_) -> None:
    """Keep the center of the object's bounds and the bounds of the destination, in their frames, as Arena computes
    them from the spawned geometry."""
    from isaaclab_arena.environments.arena_world_scene_access import compute_spawned_geometry_bounds_in_local_frame

    scene = ctx.scene_data.scene
    object_bounds = compute_spawned_geometry_bounds_in_local_frame(scene, ctx.selectors["object_pose_w"].entity)
    destination_bounds = compute_spawned_geometry_bounds_in_local_frame(
        scene, ctx.selectors["destination_pose_w"].entity
    )
    for name, value in (
        ("object_center", object_bounds.center),
        ("destination_min", destination_bounds.min_point),
        ("destination_max", destination_bounds.max_point),
    ):
        ctx.state[name].copy_(value.expand(ctx.num_worlds, 3))


on_destination = Term(
    torch=_on_destination,
    init=_init_on_destination,
    state={
        "object_center": State(("worlds", 3), persistent=True),
        "destination_min": State(("worlds", 3), persistent=True),
        "destination_max": State(("worlds", 3), persistent=True),
    },
)
"""One where an object rests on its destination, as the ``object_on_destination`` predicate of a rigid object: the
center of the object's bounds is over the destination's bounds, the destination pushes the object up with at least
``force_threshold`` [N] within ``support_cone_half_angle_rad`` of +Z, and the object is slower than
``max_linear_speed`` [m/s]. The sensor of ``normal_force_matrix_w`` senses the object and filters the destination."""
