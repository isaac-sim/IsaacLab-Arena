# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import warp as wp
from isaaclab.managers.recorder_manager import (
    DatasetExportMode,
    RecorderManager,
    RecorderManagerBaseCfg,
    RecorderTermCfg,
)

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnv


def env_ids_to_tensor(
    env_ids: Sequence[int] | torch.Tensor | slice | None,
    num_envs: int,
    device: str | torch.device,
) -> torch.Tensor:
    """Return environment IDs as a long tensor on the requested device.

    Args:
        env_ids: Environment IDs, a slice into all IDs, or None to select all IDs.
        num_envs: Total number of environments used to expand slices.
        device: Device for the returned tensor.
    """
    if env_ids is None:
        env_ids = slice(None)
    if isinstance(env_ids, slice):
        return torch.arange(num_envs, dtype=torch.long, device=device)[env_ids]
    return torch.as_tensor(env_ids, dtype=torch.long, device=device)


class ArenaRecorderManager(RecorderManager):
    """Keep recordings aligned with Arena's active episodes and actual resets.

    Isaac Lab calls the recorder manager's record_pre_step() and record_post_step() methods
    to collect samples, and record_pre_reset() and record_post_reset() to record episode results
    and initial states. These calls can include environments that Arena leaves inactive.
    This manager excludes those environments and records initial states only after actual resets.
    """

    def __init__(
        self,
        cfg: RecorderManagerBaseCfg | dict[str, RecorderTermCfg | None] | None,
        env: IsaacLabArenaManagerBasedRLEnv,
    ) -> None:
        """Bind the environment for post-step updates even when trajectory recording is disabled."""
        # Lab skips ManagerBase.__init__ for None and empty dictionaries.
        self._env = env
        if isinstance(cfg, dict) and cfg:
            # Lab requires a typed configuration for any active trajectory terms.
            recorder_cfg = RecorderManagerBaseCfg(dataset_export_mode=DatasetExportMode.EXPORT_NONE)
            for name, term in cfg.items():
                setattr(recorder_cfg, name, term)
            cfg = recorder_cfg
        super().__init__(cfg, env)

    def record_post_step(self) -> None:
        """Advance task progress and the episode recorder terms, then run the Isaac Lab recorder terms for this step."""
        self._env.update_task_progress()
        self._env.episode_recorder_manager.post_step()
        super().record_post_step()

    def add_to_episodes(
        self,
        key: str | None,
        value: torch.Tensor | wp.array | dict | None,
        env_ids: Sequence[int] | torch.Tensor | None = None,
    ) -> None:
        """Append rows belonging to active episodes, preserving their incoming order.

        Args:
            key: Dataset key, or None when a recorder term has no data.
            value: Nested tensors whose leading dimension follows env_ids.
            env_ids: Corresponding environment IDs, or None for all environments.
        """
        if not self.active_terms or key is None:
            return
        if isinstance(value, dict):
            # RecorderManager recurses through self.add_to_episodes, so filter only tensor leaves.
            super().add_to_episodes(key, value, env_ids)
            return

        requested_env_ids = env_ids_to_tensor(env_ids, self._env.num_envs, self._env.device)
        active_row_indices = self._env.active_episode_mask[requested_env_ids].nonzero(as_tuple=False).flatten()
        if active_row_indices.numel() == 0:
            return
        if isinstance(value, wp.array):
            value = wp.to_torch(value)
        super().add_to_episodes(
            key,
            value[active_row_indices.to(device=value.device)],
            requested_env_ids[active_row_indices],
        )

    def record_pre_reset(
        self,
        env_ids: Sequence[int] | torch.Tensor | slice | None,
        force_export_or_skip: bool | None = None,
    ) -> None:
        """Record episode results before Arena resets or deactivates environments.

        Args:
            env_ids: Environments requesting a reset, or None for all environments.
            force_export_or_skip: Override the configured export behavior when provided.
        """
        if not self.active_terms:
            return
        requested_env_ids = env_ids_to_tensor(env_ids, self._env.num_envs, self._env.device)
        finishing_env_ids = requested_env_ids[self._env.active_episode_mask[requested_env_ids]]
        if finishing_env_ids.numel() > 0:
            super().record_pre_reset(finishing_env_ids, force_export_or_skip)

    def record_post_reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None) -> None:
        """Record initial states only for environments Arena actually reset.

        Args:
            env_ids: Environments requesting a reset, or None for all environments.
        """
        if not self.active_terms:
            return
        requested_env_ids = env_ids_to_tensor(env_ids, self._env.num_envs, self._env.device)
        reset_mask = torch.isin(requested_env_ids, self._env.reset_env_ids)
        reset_mask &= self._env.active_episode_mask[requested_env_ids]
        reset_env_ids = requested_env_ids[reset_mask]
        if reset_env_ids.numel() > 0:
            super().record_post_reset(reset_env_ids)
