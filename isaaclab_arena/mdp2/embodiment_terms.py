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


def _reset_joint_targets(mask: torch.Tensor, default_joint_pos: torch.Tensor, joint_pos_target: torch.Tensor) -> None:
    joint_pos_target.copy_(torch.where(mask[:, None], default_joint_pos, joint_pos_target))


reset_joint_targets = Term(torch=_reset_joint_targets)
"""Set the joint position targets of the reset worlds to the default joint positions, as
``reset_scene_to_default(reset_joint_targets=True)`` does. Bind ``joint_pos_target`` as an output."""


def reset_joints_event(robot: mdp2.Entity, joint_names: str = ".*") -> mdp2.Event:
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


def reset_joint_targets_event(robot: mdp2.Entity) -> mdp2.Event:
    """Return an event that sets the joint position targets of ``robot`` to its default joint positions."""
    return mdp2.Event(
        reset_joint_targets,
        inputs={"default_joint_pos": robot.default_joint_pos},
        outputs={"joint_pos_target": robot.joint_pos_target},
    )
