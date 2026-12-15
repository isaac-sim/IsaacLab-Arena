# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Apply validated overrides to an Isaac Lab Arena environment configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar

from isaaclab_arena.hydra.config_override import apply_config_override

if TYPE_CHECKING:
    from isaaclab_experimental.envs import MDP2RLEnvCfg

    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import IsaacLabArenaManagerBasedRLEnvCfg


EnvCfg = TypeVar("EnvCfg", "IsaacLabArenaManagerBasedRLEnvCfg", "MDP2RLEnvCfg")


def apply_env_cfg_override(
    env_cfg: EnvCfg,
    override: dict[str, Any],
) -> EnvCfg:
    """Apply a validated ``env_cfg_override`` mapping in place."""
    from isaaclab_experimental.envs import MDP2RLEnvCfg

    if isinstance(env_cfg, MDP2RLEnvCfg):
        from isaaclab_arena.mdp2.env_builder import apply_arena_overrides

        override = apply_arena_overrides(env_cfg, override)
    apply_config_override(
        env_cfg,
        override,
        override_name="env_cfg_override",
        path="env",
    )
    return env_cfg
