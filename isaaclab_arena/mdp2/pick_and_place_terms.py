# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""MDP2 success conditions and metrics for pick and place."""

from __future__ import annotations

import math
import torch

import isaaclab.utils.math as math_utils
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import State, Term, TermContext


def lift_quantity(obj: mdp2.Entity, *, distance: float) -> mdp2.Quantity:
    """Measure lift from the first settled height, so a falling spawn cannot count as a lift."""
    from isaaclab_arena.tasks.predicates.object_settling import (
        DEFAULT_ANGULAR_VELOCITY_THRESHOLD,
        DEFAULT_LINEAR_VELOCITY_THRESHOLD,
    )

    return mdp2.Quantity(
        above_rest_height,
        inputs={"root_link_pose_w": obj.root_link_pose_w, "root_com_vel_w": obj.root_com_vel_w},
        params={
            "distance": distance,
            "max_linear_speed": DEFAULT_LINEAR_VELOCITY_THRESHOLD,
            "max_angular_speed": DEFAULT_ANGULAR_VELOCITY_THRESHOLD,
        },
    )


def placement_quantity(
    obj: mdp2.Entity,
    target: mdp2.FieldSelector,
    destination_name: str,
    sensor: str,
    *,
    force_threshold: float,
    max_linear_speed: float,
    support_cone_half_angle_rad: float = math.pi / 4,
) -> mdp2.Quantity:
    """Bind a support check to the object's contact sensor and the destination's live pose."""
    return mdp2.Quantity(
        on_destination,
        inputs={
            "object_pose_w": obj.root_link_pose_w,
            "object_vel_w": obj.root_com_vel_w,
            "destination_pose_w": target,
            # Include friction when checking support on sloped surfaces.
            "force_matrix_w": mdp2.Entity(sensor).force_matrix_w,
        },
        params={
            "destination_name": destination_name,
            "force_threshold": force_threshold,
            "max_linear_speed": max_linear_speed,
            "support_cone_half_angle_rad": support_cone_half_angle_rad,
        },
    )


def _maximum_displacement(
    root_link_pose_w: torch.Tensor, start_w: torch.Tensor, has_start: torch.Tensor, largest: torch.Tensor
) -> torch.Tensor:
    t_W_O = root_link_pose_w[:, :3]
    # Match Arena's displacement metric by taking the first reading after physics has stepped.
    first = has_start < 0.5
    start_w.copy_(torch.where(first[:, None], t_W_O, start_w))
    has_start.fill_(1.0)
    torch.maximum(largest, (t_W_O - start_w).norm(dim=-1), out=largest)
    return largest.clone()


maximum_displacement = Term(
    torch=_maximum_displacement,
    state={"start_w": State(("worlds", 3)), "has_start": State(), "largest": State()},
)
"""Maximum distance in metres from the object's position after the first step of this episode."""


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
"""Return 1 when the object is more than ``distance`` metres above its first settled height.

Both speed limits must be met to establish that height. Until then the result is 0.
Once recorded, the reference height stays fixed even if the object settles elsewhere.
"""


def _on_destination(
    object_pose_w: torch.Tensor,
    object_vel_w: torch.Tensor,
    destination_pose_w: torch.Tensor,
    force_matrix_w: torch.Tensor,
    object_center: torch.Tensor,
    destination_min: torch.Tensor,
    destination_max: torch.Tensor,
    *,
    destination_name: str,
    force_threshold: float,
    max_linear_speed: float,
    support_cone_half_angle_rad: float,
) -> torch.Tensor:
    from isaaclab_arena.tasks.predicates.spatial import (
        contact_force_is_upward_support,
        object_bounds_center_over_destination,
        object_is_moving_slowly,
    )
    from isaaclab_arena.utils.bounding_box import AxisAlignedBoundingBox

    # The object's root can be offset from the center C of its geometry. Test C against destination D.
    t_W_C = object_pose_w[:, :3] + math_utils.quat_apply(object_pose_w[:, 3:7], object_center)
    over = object_bounds_center_over_destination(
        object_centroid_W=t_W_C,
        T_W_D=destination_pose_w[:, :7],
        destination_bounds_D=AxisAlignedBoundingBox(min_point=destination_min, max_point=destination_max),
    )
    # A cavity can have several filtered colliders. Any one may support the object.
    support = (
        contact_force_is_upward_support(force_matrix_w.reshape(-1, 3), force_threshold, support_cone_half_angle_rad)
        .reshape(object_pose_w.shape[0], -1)
        .any(dim=1)
    )
    return (over & support & object_is_moving_slowly(object_vel_w[:, :3], max_linear_speed)).float()


def _init_on_destination(ctx: TermContext, *, destination_name: str, **_) -> None:
    """Cache geometry in each asset's local frame so the bounds stay valid as the assets move and reset."""
    from isaaclab_arena.environments.arena_world_scene_access import compute_spawned_geometry_bounds_in_local_frame

    scene = ctx.scene_data.scene
    object_bounds = compute_spawned_geometry_bounds_in_local_frame(scene, ctx.selectors["object_pose_w"].entity)
    # A referenced destination's pose comes from a quantity. Its geometry still belongs to the scene asset.
    destination_bounds = compute_spawned_geometry_bounds_in_local_frame(scene, destination_name)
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
"""Return 1 while the destination supports a slow-moving object whose center lies over it.

The contact force must meet ``force_threshold`` in newtons and point within
``support_cone_half_angle_rad`` of +Z. A purely sideways push cannot count as support.
"""
