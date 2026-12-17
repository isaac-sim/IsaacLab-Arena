# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import torch

from isaaclab.utils.math import combine_frame_transforms


def normalize_value(value: torch.Tensor, min_value: float, max_value: float):
    return (value - min_value) / (max_value - min_value)


def unnormalize_value(value: float, min_value: float, max_value: float):
    return min_value + (max_value - min_value) * value


def joint_positions_with_gaussian_offset(
    default_joint_pos: torch.Tensor,
    soft_joint_pos_limits: torch.Tensor,
    standard_normal: torch.Tensor,
    std: float,
) -> torch.Tensor:
    """Add zero-mean Gaussian noise to the selected joints' defaults and clamp to their soft limits.

    Args:
        default_joint_pos: Default positions for the selected joints in each world.
        soft_joint_pos_limits: Lower and upper bounds for each position.
        standard_normal: One standard normal draw per selected joint and world.
        std: Standard deviation of the offset in joint units.
    """
    positions = default_joint_pos + std * standard_normal
    return positions.clamp(soft_joint_pos_limits[..., 0], soft_joint_pos_limits[..., 1])


def repeat_per_row(values: tuple[float, ...], reference: torch.Tensor) -> torch.Tensor:
    """Return ``values`` repeated once per row of ``reference``, with the dtype and device of ``reference``."""
    # Filling each column, rather than copying torch.tensor(values) from the host, lets CUDA graphs capture this on GPU.
    rows = reference.new_zeros((reference.shape[0], len(values)))
    for column, value in enumerate(values):
        rows[:, column] = value
    return rows


def pose_in_frame_to_world(T_W_F: torch.Tensor, T_F_O: tuple[float, ...]) -> torch.Tensor:
    """Return the world poses ``T_W_O = T_W_F * T_F_O`` of a frame O fixed at ``T_F_O`` in frames F.

    Poses are ``(x, y, z, qx, qy, qz, qw)``, with ``T_W_F`` one row per frame F.
    """
    t_W_O, q_W_O = combine_frame_transforms(
        T_W_F[:, :3], T_W_F[:, 3:7], repeat_per_row(T_F_O[:3], T_W_F), repeat_per_row(T_F_O[3:], T_W_F)
    )
    return torch.cat((t_W_O, q_W_O), dim=-1)


def pose_in_env_to_world(env_origins: torch.Tensor, T_E_O: tuple[float, ...]) -> torch.Tensor:
    """Return the world poses ``(x, y, z, qx, qy, qz, qw)`` of a frame O fixed at ``T_E_O`` in each environment frame E.

    Environment frames are translated by ``env_origins`` from the world frame, without rotation.
    """
    t_W_O = env_origins + repeat_per_row(T_E_O[:3], env_origins)
    return torch.cat((t_W_O, repeat_per_row(T_E_O[3:], env_origins)), dim=-1)
