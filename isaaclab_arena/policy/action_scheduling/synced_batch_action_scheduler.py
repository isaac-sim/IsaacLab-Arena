# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""SyncedBatchActionScheduler: hold per-env state until every active env needs a new chunk."""

from __future__ import annotations

import torch
from collections.abc import Callable

from isaaclab_arena.policy.action_scheduling.action_chunk_scheduler import ActionChunkScheduler


class SyncedBatchActionScheduler(ActionChunkScheduler):
    """ActionChunkScheduler that waits until all active envs need a new chunk before calling inference.

    Active envs that exhaust their chunk early hold their current robot state until every active env is ready.
    Only then is one batched inference call made for all active envs together.

    Tradeoff vs ActionChunkScheduler:
    - Action tensor batch always covers all active envs (no fragmented per-env fetches)
    - Active envs that reset early hold their post-reset state for up to
      (action_chunk_length - 1) steps before receiving a fresh action tensor
    """

    def get_action(
        self,
        fetch_action_tensor_fn: Callable[[torch.Tensor], torch.Tensor],
        hold_action: torch.Tensor | None = None,
        active_env_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return one action per env, fetching only when all active envs need a new chunk.

        Args:
            fetch_action_tensor_fn: Callable accepting a 1-D integer tensor of active
                env indices and returning an action tensor of shape
                ``(len(env_ids), horizon, action_dim)``.
            hold_action: ``(num_envs, action_dim)`` current robot joint state applied
                to envs waiting for others to catch up or outside ``active_env_mask``.
                Required for this scheduler — defaulted to ``None`` only to match the base API.
            active_env_mask: Optional ``(num_envs,)`` boolean tensor marking envs with an
                active episode. When ``None``, every env is treated as active.

        Returns:
            Per-step action tensor of shape ``(num_envs, action_dim)``.
        """
        if hold_action is None:
            raise ValueError("SyncedBatchActionScheduler.get_action requires a hold_action tensor")

        active_mask = self._active_mask(active_env_mask)
        idle_mask = ~active_mask
        if idle_mask.any():
            self._clear_idle_envs(idle_mask)

        if active_mask.any() and self.env_requires_new_chunk[active_mask].all():
            active_env_ids = active_mask.nonzero(as_tuple=True)[0]
            new_chunk = fetch_action_tensor_fn(active_env_ids)
            self._store_fetched_chunks(active_env_ids, new_chunk)

        waiting_or_idle = self.env_requires_new_chunk | idle_mask
        batch_idx = torch.arange(self.num_envs, device=self.device)
        action = self.current_action_chunk[batch_idx, self.current_action_index.clamp(min=0)].clone()
        action[waiting_or_idle] = hold_action[waiting_or_idle]

        playing = ~waiting_or_idle
        self.current_action_index[playing] += 1
        exhausted = playing & (self.current_action_index >= self.action_chunk_length)
        self.current_action_chunk[exhausted] = 0.0
        self.current_action_index[exhausted] = -1
        self.env_requires_new_chunk[exhausted] = True

        return action
