# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Skip inference for environments that finished their last episode.

With an episode limit, the Arena env stops replacing finished episodes once the limit is reached but keeps
stepping those envs until the remaining episodes end. The env holds their robots in place and discards their
actions, so a policy can skip inference for them and send any finite action in their rows.
"""

from __future__ import annotations

import gymnasium as gym
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def idle_env_ids(env: gym.Env) -> list[int]:
    """Return the envs that finished their last episode and were not assigned a new one.

    Without an episode limit every finished episode is replaced at once, so the list is empty.

    Args:
        env: Arena environment, optionally gym-wrapped.
    """
    state = getattr(env, "arena_episode_state", env.unwrapped)
    return (~state.active_episode_mask).nonzero(as_tuple=True)[0].tolist()


def last_applied_actions(env: gym.Env) -> torch.Tensor:
    """The most recent action applied by the manager-based or MDP2 environment."""
    base = env.unwrapped
    return base.action_manager.action if hasattr(base, "action_manager") else base.actions.torch
