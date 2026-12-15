# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Expose robot and camera observations and reset joint state through Lab MDP2 terms."""

from __future__ import annotations

import torch

import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import Term
from isaaclab_experimental.mdp2 import mdp as mdp2_mdp

end_effector_pos_w = Term(
    torch=lambda body_link_pose_w, body_ids: body_link_pose_w[:, body_ids][:, 0, :3], shape=("worlds", 3)
)
"""World position in metres of the single body selected as the end effector."""

end_effector_quat_w = Term(
    torch=lambda body_link_pose_w, body_ids: body_link_pose_w[:, body_ids][:, 0, 3:7], shape=("worlds", 4)
)
"""World orientation of the selected end-effector body as an XYZW quaternion."""


camera_rgb = Term(torch=lambda image: image, shape=("worlds", "height", "width", "rgb_channels"), dtype=wp.uint8)
"""Keep each camera's raw uint8 RGB image in a separate named observation."""


def _reset_joint_targets(mask: torch.Tensor, default_joint_pos: torch.Tensor, joint_pos_target: torch.Tensor) -> None:
    joint_pos_target.copy_(torch.where(mask[:, None], default_joint_pos, joint_pos_target))


reset_joint_targets = Term(torch=_reset_joint_targets)
"""Clear the previous episode's actuator targets when the joints return to their defaults."""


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
"""Apply a Gaussian offset to the selected joints and their targets, respecting soft joint limits.

The mean and standard deviation use radians for revolute joints and metres for prismatic joints.
"""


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
