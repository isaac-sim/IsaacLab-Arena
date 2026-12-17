# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import warp as wp
from isaaclab.managers import SceneEntityCfg

from isaaclab_arena.utils.math import joint_positions_with_gaussian_offset

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedEnv


def joint_acc(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """The joint accelerations of the asset.

    Note: Only the joints configured in :attr:`asset_cfg.joint_ids` will have their accelerations returned.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    return wp.to_torch(asset.data.joint_acc)[:, asset_cfg.joint_ids]


def reset_joints_with_gaussian_offset(
    env: ManagerBasedEnv, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg, std: float
) -> None:
    """Reset the articulation to its defaults with zero-mean Gaussian noise on the selected joints."""
    robot = env.scene[asset_cfg.name]
    joint_pos = robot.data.default_joint_pos.torch[env_ids].clone()
    joint_vel = robot.data.default_joint_vel.torch[env_ids]
    if std != 0.0:
        ids = asset_cfg.joint_ids
        defaults = joint_pos[:, ids]
        joint_pos[:, ids] = joint_positions_with_gaussian_offset(
            defaults,
            robot.data.soft_joint_pos_limits.torch[env_ids][:, ids],
            torch.randn_like(defaults),
            std=std,
        )
    robot.actuators.target_command.set_position_index(value=joint_pos, env_ids=env_ids)
    robot.actuators.target_command.set_velocity_index(value=joint_vel, env_ids=env_ids)
    robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
    robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)
