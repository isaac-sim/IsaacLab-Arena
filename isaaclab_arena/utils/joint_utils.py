# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import warp as wp

# These types pull in USD through Isaac Lab; numerical helpers must remain safe before AppLauncher.
if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs.manager_based_env import ManagerBasedEnv
    from isaaclab.managers import SceneEntityCfg


def normalize_value(value: torch.Tensor, min_value: float, max_value: float) -> torch.Tensor:
    """Normalize a value to the range [0, 1] given min and max bounds."""
    return (value - min_value) / (max_value - min_value)


def unnormalize_value(value: float, min_value: float, max_value: float) -> float:
    """Unnormalize a value from [0, 1] back to the original range."""
    return min_value + (max_value - min_value) * value


def level_from_angle(theta: torch.Tensor, minimum: float, maximum: float, levels: int) -> torch.Tensor:
    """Map joint angles to discrete levels. The dead zone below the active range is level -1."""
    fraction = normalize_value(theta.clamp(minimum, maximum), minimum, maximum)
    return torch.where(theta < minimum, -1.0, torch.floor(fraction * (levels - 1))).to(int)


def normalize_joint_position(position: torch.Tensor, joint_min: float, joint_max: float) -> torch.Tensor:
    """Measure travel from the rest stop, including joints that open towards negative angles."""
    fraction = normalize_value(position, joint_min, joint_max)
    return 1 - fraction if joint_min < 0.0 else fraction


def unnormalize_joint_position(normalized_position: float, joint_min: float, joint_max: float) -> float:
    """Convert a normalized joint position to radians or meters."""
    if joint_min < 0.0:
        normalized_position = 1 - normalized_position
    return unnormalize_value(normalized_position, joint_min, joint_max)


def get_joint_index_from_asset_cfg(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> int:
    """Get the index of a joint from the asset config."""
    articulation = env.unwrapped.scene.articulations[asset_cfg.name]
    assert len(asset_cfg.joint_names) == 1, "Only one joint name is supported for now."
    joint_index = articulation.data.joint_names.index(asset_cfg.joint_names[0])
    return joint_index


def get_articulation_from_asset_cfg(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> Articulation:
    """Get the articulation from the asset config."""
    articulation = env.unwrapped.scene.articulations[asset_cfg.name]
    return articulation


def get_joint_position_limits_from_articulation(articulation: Articulation, joint_index: int) -> tuple[float, float]:
    """Get the position limits of a joint from the articulation."""
    joint_position_limits = wp.to_torch(articulation.data.joint_pos_limits)[0, joint_index, :]
    joint_min, joint_max = joint_position_limits[0], joint_position_limits[1]
    return joint_min, joint_max


def get_joint_position_from_articulation(articulation: Articulation, joint_name: str) -> torch.Tensor:
    """Return a named joint's position for every environment.

    Args:
        articulation: Articulation supplying live joint state.
        joint_name: Exact joint name within the articulation.

    Returns:
        Tensor of shape (num_envs,), in radians for revolute joints or meters
        for prismatic joints.
    """
    assert joint_name in articulation.data.joint_names, f"Articulation has no joint '{joint_name}'."
    joint_index = articulation.data.joint_names.index(joint_name)
    return articulation.data.joint_pos.torch[:, joint_index]


def get_unnormalized_joint_position(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Get a joint's position in radians (revolute) or meters (prismatic)."""
    articulation = get_articulation_from_asset_cfg(env, asset_cfg)
    assert len(asset_cfg.joint_names) == 1, "Only one joint name is supported for now."
    return get_joint_position_from_articulation(articulation, asset_cfg.joint_names[0])


def get_normalized_joint_position(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Get the normalized position of a joint (in range [0, 1])."""
    articulation = get_articulation_from_asset_cfg(env, asset_cfg)
    joint_index = get_joint_index_from_asset_cfg(env, asset_cfg)
    unnormalized_joint_position = get_unnormalized_joint_position(env, asset_cfg)

    joint_min, joint_max = get_joint_position_limits_from_articulation(articulation, joint_index)
    return normalize_joint_position(unnormalized_joint_position, joint_min, joint_max)


def set_unnormalized_joint_position(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    target_joint_position_unnormlized: float,
    env_ids: torch.Tensor | None = None,
) -> None:
    """Set the position of a joint using an unnormalized value (in radians)."""
    articulation = get_articulation_from_asset_cfg(env, asset_cfg)
    joint_index = get_joint_index_from_asset_cfg(env, asset_cfg)
    # Duplicate data for each environment
    num_envs = env.unwrapped.num_envs if env_ids is None else len(env_ids)
    position = torch.full((num_envs, 1), target_joint_position_unnormlized, device=env.unwrapped.device)
    joint_ids = torch.tensor([joint_index], dtype=torch.int32, device=env.unwrapped.device)
    # Move env_ids to the device
    env_ids = env_ids.to(env.unwrapped.device) if env_ids is not None else None
    # Write the data to the simulation
    articulation.write_joint_position_to_sim_index(
        position=position,
        joint_ids=joint_ids,
        env_ids=env_ids,
    )
    # Zero velocity such that prior motion doesn't continue at new position.
    articulation.write_joint_velocity_to_sim_index(
        velocity=torch.zeros_like(position),
        joint_ids=joint_ids,
        env_ids=env_ids,
    )


def set_normalized_joint_position(
    env: ManagerBasedEnv, asset_cfg: SceneEntityCfg, target_joint_position: float, env_ids: torch.Tensor | None = None
) -> None:
    """Set the position of a joint using a normalized value (in range [0, 1])."""
    articulation = get_articulation_from_asset_cfg(env, asset_cfg)
    joint_index = get_joint_index_from_asset_cfg(env, asset_cfg)
    joint_min, joint_max = get_joint_position_limits_from_articulation(articulation, joint_index)
    target_joint_position_unnormlized = unnormalize_joint_position(target_joint_position, joint_min, joint_max)
    set_unnormalized_joint_position(env, asset_cfg, target_joint_position_unnormlized, env_ids)
