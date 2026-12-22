# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""MDP2 terms for object poses, lift, placement and assembly."""

from __future__ import annotations

import math
import torch

import isaaclab.utils.math as math_utils
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import State, Term, TermContext, mdp

from isaaclab_arena.tasks.predicates.spatial import (
    contact_force_is_upward_support,
    object_bounds_center_over_destination,
    object_is_moving_slowly,
)
from isaaclab_arena.utils.bounding_box import AxisAlignedBoundingBox


def _at_rest(root_com_vel_w: torch.Tensor, max_linear_speed: float, max_angular_speed: float) -> torch.Tensor:
    """Check that linear and angular speeds are strictly below their limits."""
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
"""Return 1 when the object is more than ``distance`` metres above its resting height.

The result stays 0 until the object first settles. That height remains the reference until reset.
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
    # The root may be off-center, so rotate the offset to the bounds center with the object.
    t_W_C = object_pose_w[:, :3] + math_utils.quat_apply(object_pose_w[:, 3:7], object_center)
    over = object_bounds_center_over_destination(
        object_centroid_W=t_W_C,
        T_W_D=destination_pose_w[:, :7],
        destination_bounds_D=AxisAlignedBoundingBox(min_point=destination_min, max_point=destination_max),
    )
    # A cavity can have several filtered colliders. Any one may support the object.
    # TODO(peterd, 2026-12-21): Use mdp.resting_on with total force once Arena pins IsaacLab#9821.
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
"""Return 1 when the destination supports a slow-moving object whose center lies over it.

Support requires a contact force of at least ``force_threshold`` newtons directed within
``support_cone_half_angle_rad`` of world +Z.
"""


def object_dropped(asset: mdp2.Entity, minimum_height: float) -> mdp2.Termination:
    """End the episode if the object falls below the scene's lower bound."""
    return mdp2.Termination(
        mdp.root_height_below_minimum,
        inputs={"root_link_pose_w": asset.root_link_pose_w},
        params={"minimum_height": minimum_height},
    )


def object_pose_task(object_name: str, criterion: str, predicate: str, term: mdp2.Term, params: dict) -> mdp2.TaskCfg:
    """Check one pose condition and keep the object's peak linear speed for the report."""
    from isaaclab_arena.tasks.terms.metrics import peak_speed

    asset = mdp2.Entity(object_name)
    milestone = mdp2.Milestone(getattr(mdp2.quantities, predicate))
    task = mdp2.compose(**{criterion: mdp2.sequence(**{predicate: milestone})})
    task.quantities[predicate] = mdp2.Quantity(term, inputs={"root_link_pose_w": asset.root_link_pose_w}, params=params)
    task.quantities["object_peak_speed"] = mdp2.Quantity(
        peak_speed, inputs={"root_com_vel_w": asset.root_com_vel_w}, record=True
    )
    return task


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


def _objects_in_proximity(held_pose_w: torch.Tensor, fixed_pose_w: torch.Tensor, *, tolerance: tuple) -> torch.Tensor:
    dx, dy, dz = (held_pose_w[:, :3] - fixed_pose_w[:, :3]).abs().unbind(dim=1)
    return ((dx < tolerance[0]) & (dy < tolerance[1]) & (dz < tolerance[2])).float()


objects_in_proximity = Term(torch=_objects_in_proximity)
