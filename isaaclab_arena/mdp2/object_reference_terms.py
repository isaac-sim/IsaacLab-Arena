# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""MDP2 world poses of Arena object references, which MDP2 scenes do not provide as entities of their own."""

from __future__ import annotations

import torch

from isaaclab.utils.math import combine_frame_transforms
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import Term

from isaaclab_arena.assets.object_reference import ArticulationBodyReferenceCfg, ObjectReference
from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.utils.math import constant_rows_like
from isaaclab_arena.utils.pose import Pose


def _pose_w_in_frame(T_W_F: torch.Tensor, *, T_F_O: tuple[float, ...]) -> torch.Tensor:
    t_F_O = constant_rows_like(T_F_O[:3], T_W_F)
    q_F_O = constant_rows_like(T_F_O[3:], T_W_F)
    t_W_O, q_W_O = combine_frame_transforms(T_W_F[:, :3], T_W_F[:, 3:7], t_F_O, q_F_O)
    return torch.cat((t_W_O, q_W_O), dim=-1)


pose_w_in_frame = Term(torch=_pose_w_in_frame, shape=("worlds", 7))
"""World pose ``(x, y, z, qx, qy, qz, qw)`` of a frame O fixed at ``T_F_O`` in a frame F whose world pose is ``T_W_F``."""


def _pose_w_in_env(env_origins: torch.Tensor, *, T_E_O: tuple[float, ...]) -> torch.Tensor:
    t_W_O = env_origins + constant_rows_like(T_E_O[:3], env_origins)
    return torch.cat((t_W_O, constant_rows_like(T_E_O[3:], env_origins)), dim=-1)


pose_w_in_env = Term(torch=_pose_w_in_env, shape=("worlds", 7))
"""World pose ``(x, y, z, qx, qy, qz, qw)`` of a frame O fixed at ``T_E_O`` in each world's environment frame E."""


def object_reference_pose_w_quantity(reference: ObjectReference) -> mdp2.Quantity:
    """Return a quantity of the world pose of an object reference, as ``ArenaWorld.get_pose_w`` reads it."""
    if reference.object_type in (ObjectType.RIGID, ObjectType.ARTICULATION):
        # The reference is a scene entity itself.
        return _pose_w_in_frame_quantity(mdp2.Entity(reference.name).root_link_pose_w, Pose.identity())
    # TODO(xinjieyao): Support references that follow an articulation body, from the body's link pose.
    assert not isinstance(
        reference.object_cfg, ArticulationBodyReferenceCfg
    ), f"MDP2 does not read the pose of '{reference.name}', which follows an articulation body"
    parent = reference.parent_asset
    if parent.object_type in (ObjectType.RIGID, ObjectType.ARTICULATION):
        T_W_P = mdp2.Entity(parent.name).root_link_pose_w
        return _pose_w_in_frame_quantity(T_W_P, reference.initial_pose_relative_to_parent)
    # A parent that is not simulated stays at its initial pose in the environment frame.
    T_E_O = reference.get_initial_pose()
    return mdp2.Quantity(
        pose_w_in_env,
        inputs={"env_origins": mdp2.Entity("scene").env_origins},
        params={"T_E_O": (*T_E_O.position_xyz, *T_E_O.rotation_xyzw)},
    )


def _pose_w_in_frame_quantity(T_W_F: mdp2.FieldSelector, T_F_O: Pose) -> mdp2.Quantity:
    return mdp2.Quantity(
        pose_w_in_frame, inputs={"T_W_F": T_W_F}, params={"T_F_O": (*T_F_O.position_xyz, *T_F_O.rotation_xyzw)}
    )
