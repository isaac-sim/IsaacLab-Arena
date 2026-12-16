# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Abstract base class for action scheduling strategies."""

from __future__ import annotations

import torch
from abc import ABC, abstractmethod
from collections.abc import Callable


class ActionScheduler(ABC):
    """Translates raw action outputs into per-step actions.

    The policy calls ``get_action(fetch_action_fn)`` at every environment step.
    The scheduler controls when to query the action and how to derive a single
    action from one or more action outputs.
    """

    @abstractmethod
    def get_action(
        self,
        fetch_action_tensor_fn: Callable[[torch.Tensor], torch.Tensor],
        hold_action: torch.Tensor | None = None,
        active_env_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return one action per env for the current timestep.

        Args:
            fetch_action_tensor_fn: Callable that receives a 1-D integer tensor of
                environment indices requiring a new chunk and returns an action tensor
                of shape ``(len(env_ids), horizon, action_dim)``.
            hold_action: Optional ``(num_envs, action_dim)`` tensor used for environments
                that are waiting for a synced fetch or are outside ``active_env_mask``.
            active_env_mask: Optional ``(num_envs,)`` boolean tensor marking environments
                with an active episode. When ``None``, every environment is active.

        Returns:
            Per-step action tensor of shape ``(num_envs, action_dim)``.
        """
        ...
