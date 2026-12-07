# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""ActionChunkScheduler: buffer an action chunk and step through it sequentially."""

from __future__ import annotations

import torch
from collections.abc import Callable

from isaaclab_arena.policy.action_scheduling.action_scheduler import ActionScheduler


class ActionChunkScheduler(ActionScheduler):
    """Buffers one action chunk and replays it one step at a time.

    Fetches a new action tensor from the policy only when the current one is exhausted.
    Per-env tracking allows environments to refetch independently.
    """

    def __init__(
        self,
        num_envs: int,
        action_chunk_length: int,
        action_horizon: int,
        action_dim: int,
        device: str | torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.num_envs = num_envs
        self.action_chunk_length = action_chunk_length
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.device = device

        self.current_action_chunk = torch.zeros(
            (num_envs, action_horizon, action_dim),
            dtype=dtype,
            device=device,
        )
        # Use a bool list to indicate that the action chunk is not yet computed for each env
        # True means the action chunk is not yet computed, False means the action
        self.current_action_index = torch.zeros(num_envs, dtype=torch.int32, device=device)
        self.env_requires_new_chunk = torch.ones(num_envs, dtype=torch.bool, device=device)

        # Fetch-efficiency tracking: how many times each env triggered a chunk fetch,
        # and how many envs actually needed the fetch vs. total (wasted compute detection).
        self._n_fetch_calls: int = 0
        self._total_envs_needed: int = 0
        self._per_env_fetch_count = torch.zeros(num_envs, dtype=torch.int64, device=device)
        self.idle_steps = torch.zeros(num_envs, dtype=torch.int64, device=device)
        """Steps each env was skipped without fetching because it was outside ``active_env_mask``."""

    def _active_mask(self, active_env_mask: torch.Tensor | None) -> torch.Tensor:
        if active_env_mask is None:
            return torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        mask = active_env_mask.to(dtype=torch.bool, device=self.device)
        assert mask.shape == (self.num_envs,), f"active_env_mask shape {mask.shape} != ({self.num_envs},)"
        return mask

    def _clear_idle_envs(self, idle_mask: torch.Tensor) -> None:
        self.current_action_chunk[idle_mask] = 0.0
        self.current_action_index[idle_mask] = -1
        self.env_requires_new_chunk[idle_mask] = True
        self.idle_steps[idle_mask] += 1

    def _store_fetched_chunks(self, env_ids: torch.Tensor, new_chunk: torch.Tensor) -> None:
        expected_batch_size = len(env_ids)
        assert (
            new_chunk.shape[0] == expected_batch_size
        ), f"fetch_action_tensor_fn returned batch size {new_chunk.shape[0]}, expected {expected_batch_size}"
        assert (
            new_chunk.shape[1] >= self.action_horizon
        ), f"fetch_action_tensor_fn returned horizon {new_chunk.shape[1]}, expected >= {self.action_horizon}"
        assert (
            new_chunk.shape[2] == self.action_dim
        ), f"fetch_action_tensor_fn returned action_dim {new_chunk.shape[2]}, expected {self.action_dim}"
        self.current_action_chunk[env_ids] = new_chunk[:, : self.action_horizon]
        self.current_action_index[env_ids] = 0
        self.env_requires_new_chunk[env_ids] = False

        self._n_fetch_calls += 1
        self._total_envs_needed += expected_batch_size
        self._per_env_fetch_count[env_ids] += 1

    def get_action(
        self,
        fetch_action_tensor_fn: Callable[[torch.Tensor], torch.Tensor],
        hold_action: torch.Tensor | None = None,
        active_env_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return one action per env, refilling chunks only for active envs that need one.

        Args:
            fetch_action_tensor_fn: Callable accepting a 1-D integer tensor of requesting
                env indices and returning a tensor of shape ``(len(env_ids), horizon, action_dim)``
                with ``horizon >= action_horizon``.
            hold_action: Optional ``(num_envs, action_dim)`` fallback action for envs outside
                ``active_env_mask``. Inactive rows are zero-filled when omitted.
            active_env_mask: Optional ``(num_envs,)`` boolean tensor marking envs with an
                active episode. When ``None``, every env is treated as active.

        Returns:
            Per-step action tensor of shape ``(num_envs, action_dim)``.
        """
        active_mask = self._active_mask(active_env_mask)
        idle_mask = ~active_mask
        if idle_mask.any():
            self._clear_idle_envs(idle_mask)

        request_mask = self.env_requires_new_chunk & active_mask
        if request_mask.any():
            request_env_ids = request_mask.nonzero(as_tuple=True)[0]
            new_chunk = fetch_action_tensor_fn(request_env_ids)
            self._store_fetched_chunks(request_env_ids, new_chunk)

        if active_mask.any():
            active_indices = self.current_action_index[active_mask]
            assert active_indices.min() >= 0, "At least one env's action index is less than 0"
            assert (
                active_indices.max() < self.action_chunk_length
            ), "At least one env's action index is greater than the action chunk length"

        # Take one action per env at the current index (before incrementing)
        batch_idx = torch.arange(self.num_envs, device=self.device)
        action = self.current_action_chunk[batch_idx, self.current_action_index.clamp(min=0)].clone()
        if idle_mask.any():
            action[idle_mask] = hold_action[idle_mask] if hold_action is not None else 0.0
        assert action.shape == (
            self.num_envs,
            self.action_dim,
        ), f"{action.shape=} != ({self.num_envs}, {self.action_dim})"

        self.current_action_index[active_mask] += 1
        exhausted = active_mask & (self.current_action_index >= self.action_chunk_length)
        self.current_action_chunk[exhausted] = 0.0
        self.env_requires_new_chunk[exhausted] = True
        self.current_action_index[exhausted] = -1

        return action

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Reset chunking state for the given envs (all if None)."""
        if env_ids is None:
            env_ids = slice(None)
        self.current_action_chunk[env_ids] = 0.0
        self.current_action_index[env_ids] = -1
        self.env_requires_new_chunk[env_ids] = True
