# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import math
import torch
from enum import Enum
from typing import TYPE_CHECKING

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.mdp.terminations import root_height_below_minimum
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnv

_logger = logging.getLogger(__name__)


class SuccessMode(str, Enum):
    """How `check_success` combines its results."""

    ALL = "ALL"
    """Success needs every predicate to be True."""

    ANY = "ANY"
    """Success needs at least one predicate to be True."""

    CHOOSE = "CHOOSE"
    """Success needs at least k predicates to be True."""


def task_success_from_progress(env: IsaacLabArenaManagerBasedRLEnv) -> torch.Tensor:
    """Update task progress at most once per control step and return task success.

    Args:
        env: An Arena environment with task progress configured.

    Returns:
        Boolean success for each environment after the latest control step.
    """
    env.update_task_progress()
    tracker = env.progress_tracker
    assert tracker is not None, "Task progress is not configured."
    return tracker.is_complete()


def rows_with_non_finite_values(states: list[torch.Tensor]) -> torch.Tensor:
    """Return True for each row where any of the per-row ``states`` has a NaN or infinite value."""
    return ~torch.isfinite(torch.cat(states, dim=-1)).all(dim=-1)


def robot_state_non_finite(env: ManagerBasedRLEnv, asset_names: list[str]) -> torch.Tensor:
    """Return True for each environment where any of the articulations has a NaN or infinite joint or root state.

    Args:
        env: The RL environment instance.
        asset_names: Scene keys of the articulations to check.

    Returns:
        A boolean tensor of shape (num_envs,).
    """
    states = []
    for asset_name in asset_names:
        data = env.scene[asset_name].data
        states.extend([data.joint_pos.torch, data.joint_vel.torch, data.root_pose_w.torch])
    non_finite = rows_with_non_finite_values(states)
    if non_finite.any():
        env_ids = non_finite.nonzero().flatten().tolist()
        _logger.warning(
            "Robot state became NaN or infinite in envs %s at step %d; ending their episodes as failures.",
            env_ids,
            env.common_step_counter,
        )
    return non_finite


def check_success(
    env: ManagerBasedRLEnv,
    predicates: list[TerminationTermCfg],
    mode: SuccessMode | str = SuccessMode.ALL,
    k: int | None = None,
) -> torch.Tensor:
    """Compose multiple termination predicates into a single success signal.

    Each predicate is wrapped in a termination term and its `func` is evaluated with its
    `params` to produce a boolean tensor of shape (num_envs,). The results are then combined according to `mode`.

    - ALL: True where every predicate is True (logical AND).
    - ANY: True where at least one predicate is True (logical OR).
    - CHOOSE: True where at least k predicates are True.

    Args:
        env: The RL environment instance.
        predicates: Termination term configs to evaluate and combine.
        mode: How to combine the predicate results (SuccessMode or string).
        k: Number of predicates that must be True when `mode` is SuccessMode.CHOOSE.

    Returns:
        A boolean tensor of shape (num_envs,) indicating success.
    """

    if not predicates:
        raise ValueError("check_success requires at least one predicate.")
    results = torch.stack([predicate.func(env, **predicate.params) for predicate in predicates], dim=0)

    return combine_success_results(results, mode=mode, k=k)


def combine_success_results(
    results: torch.Tensor,
    mode: SuccessMode | str = SuccessMode.ALL,
    k: int | None = None,
) -> torch.Tensor:
    """Combine an already evaluated predicate tensor along its first dimension."""
    assert results.ndim >= 1 and results.shape[0] > 0, "results must contain at least one predicate."
    valid_modes = [m.value for m in SuccessMode]
    if not (isinstance(mode, str) and mode.upper() in valid_modes):
        raise ValueError(f"Unknown mode '{mode}'. Expected one of {valid_modes}.")
    mode = SuccessMode(mode.upper())

    if mode is SuccessMode.ALL:
        return results.all(dim=0)
    if mode is SuccessMode.ANY:
        return results.any(dim=0)

    if k is None:
        raise ValueError("mode SuccessMode.CHOOSE requires 'k' to be provided.")
    num_predicates = results.shape[0]
    if not (1 <= k <= num_predicates):
        raise ValueError(f"'k' must be in [1, {num_predicates}] for {num_predicates} predicates, got {k}.")
    return results.sum(dim=0) >= k


def goal_pose_task_termination(
    env: IsaacLabArenaManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    target_x_range: tuple[float, float] | None = None,
    target_y_range: tuple[float, float] | None = None,
    target_z_range: tuple[float, float] | None = None,
    target_orientation_xyzw: tuple[float, float, float, float] | None = None,
    target_orientation_tolerance_rad: float = 0.1,
) -> torch.Tensor:
    """Terminate when the object's pose is within the thresholds (BBox + Orientation).

    Args:
        env: The RL environment instance.
        object_cfg: The configuration of the object to track.
        target_x_range: Success zone x-range [min, max] in meters.
        target_y_range: Success zone y-range [min, max] in meters.
        target_z_range: Success zone z-range [min, max] in meters.
        target_orientation_xyzw: Target quaternion [x, y, z, w].
        target_orientation_tolerance_rad: Angular tolerance in radians (default: 0.1).

    Returns:
        A boolean tensor of shape (num_envs, )
    """
    T_W_O = env.arena_world.get_pose_w(object_cfg.name)
    t_W_O = T_W_O[:, :3]
    q_W_O = T_W_O[:, 3:]

    device = env.device
    num_envs = env.num_envs

    has_any_threshold = any([
        target_x_range is not None,
        target_y_range is not None,
        target_z_range is not None,
        target_orientation_xyzw is not None,
    ])

    if not has_any_threshold:
        return torch.zeros(num_envs, dtype=torch.bool, device=device)

    success = torch.ones(num_envs, dtype=torch.bool, device=device)

    # Position range checks
    ranges = [target_x_range, target_y_range, target_z_range]
    for idx, range_val in enumerate(ranges):
        if range_val is not None:
            range_min, range_max = range_val
            in_range = (t_W_O[:, idx] >= range_min) & (t_W_O[:, idx] <= range_max)
            success &= in_range

    # Orientation check
    if target_orientation_xyzw is not None:
        target_quat = torch.tensor(target_orientation_xyzw, device=device, dtype=torch.float32).unsqueeze(0)

        # Formula: |<q1, q2>| > cos(tolerance / 2)
        quat_dot = torch.sum(q_W_O * target_quat, dim=-1)
        abs_dot = torch.abs(quat_dot)
        min_cos = math.cos(target_orientation_tolerance_rad / 2.0)

        ori_success = abs_dot >= min_cos
        success &= ori_success

    return success


def root_height_below_minimum_multi_objects(
    env: ManagerBasedRLEnv,
    minimum_height: float,
    asset_cfg_list: list[SceneEntityCfg] = [SceneEntityCfg("robot")],
) -> torch.Tensor:
    """Terminate when any asset's root height is below the minimum height.

    Note:
        This is currently only supported for flat terrains, i.e. the minimum height is in the world frame.
    """
    asset_termination_results = [
        root_height_below_minimum(env=env, minimum_height=minimum_height, asset_cfg=asset_cfg)
        for asset_cfg in asset_cfg_list
    ]
    return torch.stack(asset_termination_results, dim=0).any(dim=0)
