# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""MDP2 terms and events of Arena embodiments: end-effector and camera observations, and joint resets."""

from __future__ import annotations

import torch

import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import Term
from isaaclab_experimental.mdp2 import mdp as mdp2_mdp

end_effector_pos_w = Term(
    torch=lambda body_link_pose_w, body_ids: body_link_pose_w[:, body_ids][:, 0, :3], shape=("worlds", 3)
)
"""Position of the body of ``body_ids`` (one body) in the world frame [m], like the DROID ``ee_pos`` observation."""

end_effector_quat_w = Term(
    torch=lambda body_link_pose_w, body_ids: body_link_pose_w[:, body_ids][:, 0, 3:7], shape=("worlds", 4)
)
"""Orientation ``(x, y, z, w)`` of the body of ``body_ids`` (one body) in the world frame, like ``ee_quat``."""


camera_rgb = Term(torch=lambda image: image, shape=("worlds", "height", "width", "rgb_channels"), dtype=wp.uint8)
"""A camera's ``rgb`` image as it renders, ``uint8`` of shape ``(height, width, 3)``, bound as ``image=camera.rgb``, as
manager-based camera observations give it. It goes in a group that is not concatenated."""


def _init_offsets(ctx: mdp2.TermContext, *, offsets: tuple, **_) -> None:
    # DirectAction accepts a scalar or a live field as its offset. Some policies
    # instead use a different fixed offset for each joint, independent of the spawn pose.
    names = ctx.scene_data.scene[ctx.selectors["joint_ids"].entity].data.joint_names
    arm = ctx.inputs["joint_ids"].tolist()
    by_name = dict(offsets)
    ctx.cache["offset"] = ctx.outputs["joint_pos_target"].new_tensor([by_name[names[i]] for i in arm])


def _apply_offset_joint_position(
    action, mask, joint_ids, joint_pos_target, cache, *, scale: float, offsets: tuple
) -> None:
    target = cache["offset"] + scale * action
    if mask is not None:
        target = torch.where(mask[:, None], target, joint_pos_target[:, joint_ids])
    joint_pos_target[:, joint_ids] = target


offset_joint_position = Term(init=_init_offsets, torch=_apply_offset_joint_position, shape=("worlds", "joint_ids"))


def _signed_gripper(action, mask, joint_ids, joint_pos_target, *, open_position: float, close_position: float) -> None:
    # Lab's binary MDP2 term closes at zero. The original signed controller opens at zero.
    target = torch.where(action < 0, close_position, open_position).expand(-1, len(joint_ids))
    if mask is not None:
        target = torch.where(mask[:, None], target, joint_pos_target[:, joint_ids])
    joint_pos_target[:, joint_ids] = target


signed_gripper = Term(torch=_signed_gripper, shape=("worlds", 1))


def policy_observations(embodiment, terms: dict) -> dict[str, mdp2.ObservationGroup]:
    """Keep the robot's observation order and expose RGB cameras separately from state."""
    groups = {"policy": mdp2.ObservationGroup(terms=terms, concatenate=embodiment.concatenate_observation_terms)}
    if embodiment.enable_cameras and embodiment.camera_config is not None:
        cameras = {
            f"{name}_rgb": mdp2.Observation(camera_rgb, inputs={"image": mdp2.Entity(name).rgb})
            for name in embodiment.camera_config.camera_names()
        }
        groups["camera_obs"] = mdp2.ObservationGroup(terms=cameras, concatenate=False)
    return groups


def _end_effector_pos_e(body_link_pose_w, body_ids, env_origins, *, offset_z: float = 0.0):
    from isaaclab.utils.math import quat_apply

    hand = body_link_pose_w[:, body_ids][:, 0]
    t_E_H = hand[:, :3] - env_origins
    if offset_z:
        # Franka's tool center sits between the fingertips, along the hand's local Z axis.
        offset_H = torch.zeros_like(t_E_H)
        offset_H[:, 2] = offset_z
        t_E_H = t_E_H + quat_apply(hand[:, 3:7], offset_H)
    return t_E_H


end_effector_pos_e = Term(torch=_end_effector_pos_e, shape=("worlds", 3))


def _reset_joint_targets(mask: torch.Tensor, default_joint_pos: torch.Tensor, joint_pos_target: torch.Tensor) -> None:
    joint_pos_target.copy_(torch.where(mask[:, None], default_joint_pos, joint_pos_target))


reset_joint_targets = Term(torch=_reset_joint_targets)
"""Set the joint position targets of the reset worlds to the default joint positions, as
``reset_scene_to_default(reset_joint_targets=True)`` does. Bind ``joint_pos_target`` as an output."""


def _randomize_joints_by_gaussian_offset(
    mask: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_pos_target: torch.Tensor,
    default_joint_pos: torch.Tensor,
    soft_joint_pos_limits: torch.Tensor,
    joint_ids: torch.Tensor,
    rng: torch.Tensor,
    *,
    mean: float,
    std: float,
) -> None:
    # Transform Lab's uniform random draws to Gaussian offsets. The inverse CDF is infinite at zero.
    quantiles = mdp2.uniform(rng, 0.0, 1.0, (len(joint_ids),)).clamp(min=2**-25)
    position = default_joint_pos[:, joint_ids] + mean + std * torch.special.ndtri(quantiles)
    limits = soft_joint_pos_limits[:, joint_ids]
    position = position.clamp(limits[..., 0], limits[..., 1])
    # If only the position changed, the controller would immediately drive the joint back.
    for field in (joint_pos, joint_pos_target):
        field[:, joint_ids] = torch.where(mask[:, None], position, field[:, joint_ids])


randomize_joints_by_gaussian_offset = Term(torch=_randomize_joints_by_gaussian_offset, random=True)
"""Set the positions and position targets of the ``joint_ids`` joints of the reset worlds to their defaults plus
Gaussian noise of ``mean`` and ``std`` [rad or m], within the soft limits, as ``randomize_joint_by_gaussian_offset``
does. Bind ``joint_pos`` and ``joint_pos_target`` as outputs."""


def reset_joint_pos_vel_to_default_event(robot: mdp2.Entity, joint_names: str = ".*") -> mdp2.Event:
    """Return an event that resets the matching joints of ``robot`` to their default positions and velocities."""
    return mdp2.Event(
        mdp2_mdp.reset_joints,
        inputs={
            "default_joint_pos": robot.default_joint_pos,
            "default_joint_vel": robot.default_joint_vel,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            "soft_joint_vel_limits": robot.soft_joint_vel_limits,
            "joint_ids": robot.joints(joint_names),
        },
        outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel},
    )


def reset_joint_targets_to_default_event(robot: mdp2.Entity) -> mdp2.Event:
    """Return an event that sets the joint position targets of ``robot`` to its default joint positions."""
    return mdp2.Event(
        reset_joint_targets,
        inputs={"default_joint_pos": robot.default_joint_pos},
        outputs={"joint_pos_target": robot.joint_pos_target},
    )


def randomize_joints_by_gaussian_offset_event(
    robot: mdp2.Entity, joint_names: str, mean: float, std: float
) -> mdp2.Event:
    """Return an event that sets the matching joints of ``robot`` to their default positions plus Gaussian noise."""
    return mdp2.Event(
        randomize_joints_by_gaussian_offset,
        inputs={
            "default_joint_pos": robot.default_joint_pos,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            "joint_ids": robot.joints(joint_names),
        },
        outputs={"joint_pos": robot.joint_pos, "joint_pos_target": robot.joint_pos_target},
        params={"mean": mean, "std": std},
    )
