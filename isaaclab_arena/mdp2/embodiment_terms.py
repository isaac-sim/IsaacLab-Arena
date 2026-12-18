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

from isaaclab_arena.utils.math import joint_positions_with_gaussian_offset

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
    std: float,
) -> None:
    # The inverse normal CDF of a uniform draw, kept above 0 where it is infinite.
    quantiles = mdp2.uniform(rng, 0.0, 1.0, (len(joint_ids),)).clamp(min=2**-25)
    position = joint_positions_with_gaussian_offset(
        default_joint_pos[:, joint_ids], soft_joint_pos_limits[:, joint_ids], torch.special.ndtri(quantiles), std
    )
    for field in (joint_pos, joint_pos_target):
        field[:, joint_ids] = torch.where(mask[:, None], position, field[:, joint_ids])


randomize_joints_by_gaussian_offset = Term(torch=_randomize_joints_by_gaussian_offset, random=True)
"""Set the selected joint positions and targets to their defaults plus zero-mean Gaussian noise with standard
deviation ``std`` [rad or m], clamped to the soft limits. Bind ``joint_pos`` and ``joint_pos_target`` as outputs."""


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


def randomize_joints_by_gaussian_offset_event(robot: mdp2.Entity, joint_names: str, std: float) -> mdp2.Event:
    """Return an event that sets the matching joints of ``robot`` to their default positions plus Gaussian noise."""
    return mdp2.Event(
        randomize_joints_by_gaussian_offset,
        inputs={
            "default_joint_pos": robot.default_joint_pos,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            "joint_ids": robot.joints(joint_names),
        },
        outputs={"joint_pos": robot.joint_pos, "joint_pos_target": robot.joint_pos_target},
        params={"std": std},
    )


def action_joint_targets(env, action):
    """Bind a joint action's target buffer, joint indices and optional kinematics reader.

    Return None when the policy input has no unambiguous mapping to joint targets.
    """
    from isaaclab_arena.mdp2 import differential_ik

    arm_terms = (offset_joint_position, differential_ik.relative_pose, differential_ik.absolute_pose)
    if isinstance(action, mdp2.DirectAction):
        target, subset = action.target, action.subset
    elif isinstance(action, mdp2.Action) and action.term in (
        mdp2_mdp.binary_joint_position,
        signed_gripper,
        *arm_terms,
    ):
        target, subset = action.outputs["joint_pos_target"], action.inputs["joint_ids"]
    else:
        return None
    ids = slice(None)
    if subset is not None:
        if subset.dim != "joints":
            return None
        ids = env.scene[subset.entity].find_joints(list(subset.patterns))[0]
    targets = env.scene_data.data(target.entity, target.field).torch
    if isinstance(action, mdp2.DirectAction) or action.term in arm_terms:
        return targets, ids, None

    # Store a binary gripper's measured position on the same open (0) to closed (1) scale as its command.
    positions = env.scene_data.data(target.entity, "joint_pos").torch
    opened, closed = action.params["open_position"], action.params["close_position"]
    assert closed != opened, "Binary gripper open and close commands must be distinct"

    def gripper_state(env_ids):
        position = (positions[:, ids] - opened) / (closed - opened)
        if env_ids is not None:
            return {"position": position[env_ids]}
        return {"position": position, "is_commanded_open": (targets[:, ids] == opened).all(dim=-1)}

    return targets, ids, gripper_state
