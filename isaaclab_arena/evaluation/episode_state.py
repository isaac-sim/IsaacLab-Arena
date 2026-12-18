# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Access the episode state shared by Arena rollouts and policies."""

from __future__ import annotations

import gymnasium as gym
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import torch

    from isaaclab_arena.environments.arena_world import ArenaWorld


class EpisodeState(Protocol):
    """Episode information supplied by the manager-based environment or the MDP2 evaluation wrapper."""

    @property
    def active_episode_mask(self) -> torch.Tensor:
        """Environments that still need actions, including replacements started on the last step."""

    @property
    def completed_episode_count(self) -> int:
        """Total completed episodes across all environments."""

    @property
    def reset_env_ids(self) -> torch.Tensor:
        """Environments whose new episode needs fresh policy state."""

    def configure_episode_limit(self, num_episodes: int) -> None:
        """Set or verify the episode budget before the first reset."""

    def get_language_instruction(self) -> str | None:
        """Return the task instruction for the policy."""

    def get_episode_index(self, env_id: int) -> int:
        """Return the zero-based episode index in one environment."""


def get_episode_state(env: gym.Env) -> EpisodeState:
    """Find Arena's episode state even when a Gym wrapper sits above the evaluation."""
    if isinstance(env, gym.Wrapper) and env.has_wrapper_attr("arena_episode_state"):
        return env.get_wrapper_attr("arena_episode_state")
    return getattr(env, "arena_episode_state", env.unwrapped)


def get_arena_world(env: gym.Env) -> ArenaWorld:
    """Reuse the evaluation's scene view, or build one for a recorder given a bare Lab environment."""
    if isinstance(env, gym.Wrapper) and env.has_wrapper_attr("arena_world"):
        return env.get_wrapper_attr("arena_world")
    base = getattr(env, "unwrapped", env)
    if hasattr(base, "arena_world"):
        return base.arena_world

    from isaaclab_arena.environments.arena_world import ArenaWorld

    return ArenaWorld(base.scene)
