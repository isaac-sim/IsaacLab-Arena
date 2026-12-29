# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""MDP2 world poses of Arena object references, which MDP2 scenes do not provide as entities of their own."""

from __future__ import annotations

import torch

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import Term

from isaaclab_arena.assets.background import Background
from isaaclab_arena.assets.object_reference import ArticulationBodyReferenceCfg, ObjectReference
from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.utils.math import pose_in_env_to_world, pose_in_frame_to_world
from isaaclab_arena.utils.pose import Pose

_pose_in_frame_to_world = Term(torch=pose_in_frame_to_world, shape=("worlds", 7))
_pose_in_env_to_world = Term(torch=pose_in_env_to_world, shape=("worlds", 7))


def _body_pose(body_link_pose_w: torch.Tensor, body_ids: torch.Tensor, *, T_B_F: tuple) -> torch.Tensor:
    return pose_in_frame_to_world(body_link_pose_w[:, body_ids][:, 0], T_B_F)


def pose_input(quantities: dict, asset, name: str) -> mdp2.FieldSelector:
    """Bind a simulated root directly, or compute the pose of a referenced shelf or cavity."""
    if isinstance(asset, ObjectReference):
        quantities[name] = object_reference_pose_w_quantity(asset)
    elif isinstance(asset, Background):
        # A static background is part of the USD scene, with no MDP2 root field.
        quantities[name] = _fixed_pose_quantity(asset.get_initial_pose() or Pose.identity())
    else:
        return mdp2.Entity(asset.name).root_link_pose_w
    return getattr(mdp2.quantities, name)


def object_reference_pose_w_quantity(reference: ObjectReference) -> mdp2.Quantity:
    """Return a quantity of the world pose of an object reference, as ``ArenaWorld.get_pose_w`` reads it."""
    if reference.object_type in (ObjectType.RIGID, ObjectType.ARTICULATION):
        # The reference is a scene entity itself.
        return _pose_in_frame_quantity(mdp2.Entity(reference.name).root_link_pose_w, Pose.identity())
    cfg = reference.object_cfg
    if isinstance(cfg, ArticulationBodyReferenceCfg):
        body = mdp2.Entity(cfg.articulation_name)
        T_B_F = cfg.T_B_F or Pose.identity()
        return mdp2.Quantity(
            Term(torch=_body_pose, shape=("worlds", 7)),
            inputs={"body_link_pose_w": body.body_link_pose_w, "body_ids": body.bodies(cfg.body_name)},
            params={"T_B_F": (*T_B_F.position_xyz, *T_B_F.rotation_xyzw)},
        )
    parent = reference.parent_asset
    if parent.object_type in (ObjectType.RIGID, ObjectType.ARTICULATION):
        T_W_P = mdp2.Entity(parent.name).root_link_pose_w
        return _pose_in_frame_quantity(T_W_P, reference.initial_pose_relative_to_parent)
    # A parent that is not simulated stays at its initial pose in the environment frame.
    return _fixed_pose_quantity(reference.get_initial_pose())


def _fixed_pose_quantity(T_E_O: Pose) -> mdp2.Quantity:
    return mdp2.Quantity(
        _pose_in_env_to_world,
        inputs={"env_origins": mdp2.Entity("scene").env_origins},
        params={"T_E_O": (*T_E_O.position_xyz, *T_E_O.rotation_xyzw)},
    )


def _pose_in_frame_quantity(T_W_F: mdp2.FieldSelector, T_F_O: Pose) -> mdp2.Quantity:
    return mdp2.Quantity(
        _pose_in_frame_to_world, inputs={"T_W_F": T_W_F}, params={"T_F_O": (*T_F_O.position_xyz, *T_F_O.rotation_xyzw)}
    )
