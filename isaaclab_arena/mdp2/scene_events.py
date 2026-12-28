# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Reset scene assets whose state is independent of Arena's placement sampler."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import TermContext

from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.terms.events import BackgroundPhysics
from isaaclab_arena.utils.pose import Pose, PosePerEnv, PoseRange
from isaaclab_arena.utils.velocity import Velocity

if TYPE_CHECKING:
    from isaaclab_arena.scene.scene import Scene


def root_pose_event(
    name: str, pose: Pose | PosePerEnv | PoseRange, velocity: Velocity | None, *, reset_velocity: bool = True
) -> mdp2.Event:
    """Restore an object's configured pose in each resetting environment's frame."""
    assert isinstance(pose, (Pose, PosePerEnv)), f"MDP2 does not support PoseRange resets for '{name}' yet"
    entity = mdp2.Entity(name)
    outputs = {"root_link_pose_w": entity.root_link_pose_w}
    # Lab writes every declared output to physics, even when the tensor was left unchanged.
    if reset_velocity:
        outputs["root_com_vel_w"] = entity.root_com_vel_w
    inputs = {"env_origins": mdp2.Entity("scene").env_origins}

    def init(ctx: TermContext) -> None:
        device = ctx.inputs["env_origins"].device
        if isinstance(pose, PosePerEnv):
            assert len(pose.poses) == ctx.num_worlds, f"Expected one reset pose per environment for '{name}'"
            ctx.cache["T_E_O"] = torch.stack([p.to_tensor(device) for p in pose.poses])
            ctx.cache["velocity"] = torch.zeros(6, device=device)
        else:
            ctx.cache["T_E_O"] = pose.to_tensor(device).repeat(ctx.num_worlds, 1)
            ctx.cache["velocity"] = (velocity or Velocity.zero()).to_tensor(device)

    return mdp2.Event(mdp2.Term(init=init, torch=_restore_root_pose), inputs=inputs, outputs=outputs)


def _restore_root_pose(
    mask: torch.Tensor,
    env_origins: torch.Tensor,
    root_link_pose_w: torch.Tensor,
    root_com_vel_w: torch.Tensor | None = None,
    *,
    cache: dict,
) -> None:
    # Keep the cached pose relative to its environment. Adding the origin in place would
    # shift the object farther on every reset.
    T_W_O = cache["T_E_O"].clone()
    T_W_O[:, :3] += env_origins
    root_link_pose_w.copy_(torch.where(mask[:, None], T_W_O, root_link_pose_w))
    if root_com_vel_w is not None:
        root_com_vel_w.copy_(torch.where(mask[:, None], cache["velocity"], root_com_vel_w))


def background_physics_event(scene: Scene) -> mdp2.Event:
    """Restore physics roots embedded in the background that no scene object owns."""
    prim_paths = scene.get_background_physics_prim_paths()
    physics_paths = scene.get_background_physics_paths()
    referenced_paths = scene.get_background_physics_referenced_paths()
    for name, paths in physics_paths.items():
        for path, kind in paths.items():
            assert kind in (
                ObjectType.RIGID,
                ObjectType.ARTICULATION,
            ), f"MDP2 cannot reset {kind} at '{path}' in background '{name}'"

    def init(ctx: TermContext) -> None:
        ctx.cache["background"] = BackgroundPhysics(prim_paths, physics_paths, referenced_paths)
        ctx.cache["scene"] = ctx.scene_data.scene

    return mdp2.Event(mdp2.Term(init=init, torch=reset_background_physics, capturable=False))


def reset_background_physics(mask: torch.Tensor, cache: dict) -> None:
    """Restore nested physics bodies only in the environments selected by Lab."""
    env_ids = mask.nonzero().flatten()
    if env_ids.numel():
        cache["background"].restore(cache["scene"], env_ids)
