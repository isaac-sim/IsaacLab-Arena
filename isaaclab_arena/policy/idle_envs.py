# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Skip inference for environments that finished their last episode.

Parallel environments can finish at different times. Once all episodes have been
assigned, some rows of the action batch are still required even though the policy
has no more work to do for them.
"""

from __future__ import annotations

import gymnasium as gym
from typing import TYPE_CHECKING

from isaaclab_arena.evaluation.episode_state import get_episode_state

if TYPE_CHECKING:
    import torch


def idle_env_ids(env: gym.Env) -> list[int]:
    """Return the indices of environments with no active episode.

    Without an episode limit every finished episode is replaced at once, so the list is empty.

    Args:
        env: Arena environment, optionally gym-wrapped.
    """
    state = get_episode_state(env)
    return (~state.active_episode_mask).nonzero(as_tuple=True)[0].tolist()


def last_applied_actions(env: gym.Env) -> torch.Tensor:
    """Return the last action batch so policies can fill idle rows without running inference."""
    base = env.unwrapped
    return base.action_manager.action if hasattr(base, "action_manager") else base.actions.torch
