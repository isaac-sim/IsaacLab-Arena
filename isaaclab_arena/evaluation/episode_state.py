# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Access the episode state shared by Arena rollouts and policies."""

from __future__ import annotations

import gymnasium as gym
import torch
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from isaaclab_experimental.envs import MDP2RLEnv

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


class MDP2EpisodeState:
    """Expose Lab's counters and reset decisions to Arena policies and recorders.

    EpisodeState is a structural protocol. This implementation satisfies its read-only
    properties with live tensors that Lab updates in place.
    """

    def __init__(self, env: MDP2RLEnv, instruction: str | None):
        self.env = env
        self.instruction = instruction
        self.reset_env_ids = torch.empty(0, device=env.device, dtype=torch.long)
        self.step_results = getattr(env.cfg, "record_step_results", False)
        self.budgeted = env.cfg.episode_budget is not None
        if self.step_results:
            self.active_episode_mask = env.active_episode_mask
            self._restart_mask = env.episode_reset_mask
            self._episode_indices = env.episode_index
        elif self.budgeted:
            # TODO(peterd, 2026-12-18): Remove the private accessors once Arena pins IsaacLab#9821.
            self.active_episode_mask = env._active
            self._restart_mask = env._resets.torch
            self._episode_indices = env._episode_index
        else:
            # Without an episode limit, Lab resets every finished environment and keeps no episode IDs.
            self.active_episode_mask = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
            self._episode_indices = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    def finish_step(self) -> int:
        """Return the number of episodes that ended and mark which environments need a policy reset."""
        ended = self.env.transition.done.torch.nonzero().flatten()
        self.reset_env_ids = ended
        if len(ended):
            if self.step_results or self.budgeted:
                self.reset_env_ids = self._restart_mask.nonzero().flatten()
            else:
                self._episode_indices[ended] += 1
        return len(ended)

    @property
    def completed_episode_count(self) -> int:
        return self.env.episodes_completed if self.step_results or self.budgeted else int(self._episode_indices.sum())

    def configure_episode_limit(self, num_episodes: int) -> None:
        assert self.env.cfg.episode_budget == num_episodes, "The rollout must use the configured Lab episode budget"

    def get_language_instruction(self) -> str | None:
        return self.instruction

    def get_episode_index(self, env_id: int) -> int:
        return int(self._episode_indices[env_id])


def get_episode_state(env: gym.Env) -> EpisodeState:
    """Find Arena's episode state even when a Gym wrapper sits above the evaluation."""
    if isinstance(env, gym.Wrapper) and env.has_wrapper_attr("arena_episode_state"):
        return env.get_wrapper_attr("arena_episode_state")
    return getattr(env, "arena_episode_state", env.unwrapped)


def get_arena_world(env: gym.Env) -> ArenaWorld:
    """Find the scene view on the evaluation wrapper or the manager-based environment."""
    if isinstance(env, gym.Wrapper) and env.has_wrapper_attr("arena_world"):
        return env.get_wrapper_attr("arena_world")
    base = getattr(env, "unwrapped", env)
    if hasattr(base, "arena_world"):
        return base.arena_world

    from isaaclab_arena.environments.arena_world import ArenaWorld

    return ArenaWorld(base.scene)
