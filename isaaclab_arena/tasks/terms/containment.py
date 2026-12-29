# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""World-space containment and settling conditions for ObjectInTask."""

import torch

from isaaclab.utils.math import quat_apply
from isaaclab_experimental.mdp2 import Term, TermContext

from isaaclab_arena.environments.arena_world_scene_access import compute_spawned_geometry_bounds_in_local_frame
from isaaclab_arena.tasks.predicates.spatial import speeds_below_thresholds
from isaaclab_arena.utils.bounding_box import AxisAlignedBoundingBox


def _init_bounds(ctx: TermContext, *, target_name: str, **_) -> None:
    # The USD geometry stays fixed in each local frame. Only the poses change on a step.
    scene = ctx.scene_data.scene
    for key, name in (("object", ctx.selectors["object_pose_w"].entity), ("target", target_name)):
        ctx.cache[key] = compute_spawned_geometry_bounds_in_local_frame(scene, name).get_corners_at()


def _world_bounds(T_W_F: torch.Tensor, corners_F: torch.Tensor) -> AxisAlignedBoundingBox:
    """Transform the local corners before taking the world bounds, as ArenaWorld does."""
    q_W_F = T_W_F[:, None, 3:7].expand(-1, corners_F.shape[1], -1)
    corners_W = quat_apply(q_W_F, corners_F) + T_W_F[:, None, :3]
    return AxisAlignedBoundingBox(min_point=corners_W.amin(dim=1), max_point=corners_W.amax(dim=1))


def _contained(
    object_pose_w: torch.Tensor, target_pose_w: torch.Tensor, cache: dict, *, target_name: str, minimum_fraction: float
) -> torch.Tensor:
    obj = _world_bounds(object_pose_w, cache["object"])
    target = _world_bounds(target_pose_w, cache["target"])
    return (obj.volume_fraction_within(target) >= minimum_fraction).float()


contained = Term(torch=_contained, init=_init_bounds)


def _settled(
    contained: torch.Tensor,
    velocity_w: torch.Tensor,
    forces_w: torch.Tensor,
    *,
    force_threshold: float,
    linear_speed: float,
    angular_speed: float,
) -> torch.Tensor:
    contact = (forces_w.norm(dim=-1) >= force_threshold).flatten(start_dim=1).any(dim=-1)
    still = speeds_below_thresholds(velocity_w[:, :3], velocity_w[:, 3:6], linear_speed, angular_speed)
    return ((contained > 0) & contact & still).float()


settled = Term(torch=_settled)
