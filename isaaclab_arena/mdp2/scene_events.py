# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Reset assets whose state is independent of Arena's placement sampler.

Root poses can be written directly to Lab's batched tensors. Operations that need a
live asset, such as restoring cable segments, bind to the scene once at startup.
"""

from __future__ import annotations

import torch
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

from isaaclab.utils.math import quat_from_euler_xyz
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import TermContext
from isaaclab_experimental.mdp2.rng import uniform

from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.terms.events import BackgroundPhysics, reset_cable_segments, reset_deformable_nodes
from isaaclab_arena.utils.pose import Pose, PosePerEnv, PoseRange
from isaaclab_arena.utils.velocity import Velocity

if TYPE_CHECKING:
    from isaaclab.scene import InteractiveScene

    from isaaclab_arena.scene.scene import Scene


def root_pose_event(
    name: str, pose: Pose | PosePerEnv | PoseRange, velocity: Velocity | None, *, reset_velocity: bool = True
) -> mdp2.Event:
    """Restore an object's configured pose in each resetting environment's frame."""
    entity = mdp2.Entity(name)
    outputs = {"root_link_pose_w": entity.root_link_pose_w}
    # Lab writes every declared output to physics, even when the tensor was left unchanged.
    if reset_velocity:
        outputs["root_com_vel_w"] = entity.root_com_vel_w
    inputs = {"env_origins": mdp2.Entity("scene").env_origins}
    if isinstance(pose, PoseRange):
        # Arena ranges are absolute in the environment frame. Lab's reset_root_state_uniform
        # adds offsets to the spawn pose, which already contains the midpoint of this range.
        return mdp2.Event(
            mdp2.Term(torch=_sample_root_pose, random=True),
            inputs=inputs,
            outputs=outputs,
            params={"ranges": tuple(pose.to_dict().values())},
        )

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


def _sample_root_pose(
    mask: torch.Tensor,
    env_origins: torch.Tensor,
    root_link_pose_w: torch.Tensor,
    root_com_vel_w: torch.Tensor | None = None,
    *,
    rng: torch.Tensor,
    ranges: tuple[tuple[float, float], ...],
) -> None:
    x, y, z, roll, pitch, yaw = (uniform(rng, low, high, offset=i) for i, (low, high) in enumerate(ranges))
    t_W_O = env_origins + torch.stack([x, y, z], dim=-1)
    T_W_O = torch.cat([t_W_O, quat_from_euler_xyz(roll, pitch, yaw)], dim=-1)
    root_link_pose_w.copy_(torch.where(mask[:, None], T_W_O, root_link_pose_w))
    if root_com_vel_w is not None:
        root_com_vel_w.masked_fill_(mask[:, None], 0.0)


def scene_reset_event(bind: Callable[[InteractiveScene], Callable[[torch.Tensor], None]]) -> mdp2.Event:
    """Bind a live asset once, then reset only the environments selected by Lab.

    Converting a reset mask to a variable-length list of IDs requires a host callback
    outside the CUDA graph.
    """

    def init(ctx: TermContext) -> None:
        ctx.cache["reset"] = bind(ctx.scene_data.scene)

    return mdp2.Event(mdp2.Term(init=init, torch=reset_selected_assets, capturable=False))


def reset_selected_assets(mask: torch.Tensor, cache: dict) -> None:
    """Pass the resetting environments to the live scene operation bound at startup."""
    env_ids = mask.nonzero().flatten()
    if env_ids.numel():
        cache["reset"](env_ids)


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

    def bind(live_scene: InteractiveScene):
        background = BackgroundPhysics(prim_paths, physics_paths, referenced_paths)
        return partial(background.restore, live_scene)

    return scene_reset_event(bind)


def cable_reset_event(name: str) -> mdp2.Event:
    """Reset the cable's segments together."""
    return scene_reset_event(lambda scene: partial(reset_cable_segments, scene[name]))


def deformable_reset_event(name: str, pose: Pose | PosePerEnv, velocity: Velocity | None) -> mdp2.Event:
    """Restore the nodal state of a deformable at its configured pose."""
    poses = pose.poses if isinstance(pose, PosePerEnv) else pose
    return scene_reset_event(
        lambda scene: partial(reset_deformable_nodes, scene, asset_name=name, pose=poses, velocity=velocity)
    )
