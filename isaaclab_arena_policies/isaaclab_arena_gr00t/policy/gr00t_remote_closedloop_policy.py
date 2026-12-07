# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""GR00T remote closed-loop policy using GR00T's native PolicyClient.

This policy connects to a GR00T policy server (launched via
``gr00t/eval/run_gr00t_server.py``) and uses its own observation/action translation pipeline.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
from dataclasses import dataclass
from enum import Enum
from typing import Any

from isaaclab_arena.assets.register import register_policy
from isaaclab_arena.policy.action_scheduling import ActionChunkScheduler, ActionScheduler, SyncedBatchActionScheduler
from isaaclab_arena.policy.idle_envs import idle_env_ids
from isaaclab_arena.policy.policy_base import PolicyBase
from isaaclab_arena_gr00t.policy.config.gr00t_closedloop_policy_config import Gr00tClosedloopPolicyCfg
from isaaclab_arena_gr00t.policy.embodiment_adapters.gr00t_embodiment_adapter import (
    import_gr00t_embodiment_adapter_class,
)
from isaaclab_arena_gr00t.policy.gr00t_core import (
    Gr00tBasePolicyCfg,
    build_gr00t_policy_observations,
    extract_rgb_numpy_from_torch,
)
from isaaclab_arena_gr00t.utils.io_utils import create_config_from_yaml, load_gr00t_modality_config_from_file, to_tensor


class ActionSchedulerType(str, Enum):
    """Action scheduler used to consume a policy's inference chunks."""

    CHUNK = "chunk"
    SYNCED_BATCH = "synced_batch"

    def get_scheduler_cls(self) -> type[ActionScheduler]:
        """Return the action-scheduler class this type selects."""
        return {
            ActionSchedulerType.CHUNK: ActionChunkScheduler,
            ActionSchedulerType.SYNCED_BATCH: SyncedBatchActionScheduler,
        }[self]


# TODO(xinjieyao, 2026-04-27): Consider adding RemotePolicyCfg and deriving this config from it.
@dataclass
class Gr00tRemoteClosedloopPolicyCfg(Gr00tBasePolicyCfg):
    """Configuration for Gr00tRemoteClosedloopPolicy.

    Inherits policy_config_yaml_path and policy_device from Gr00tBasePolicyCfg,
    and adds remote server connection parameters and num_envs.
    """

    num_envs: int = 1
    """Number of parallel environments served by the policy."""

    remote_host: str = "localhost"
    """GR00T policy server hostname."""

    remote_port: int = 5555
    """GR00T policy server port."""

    remote_api_token: str | None = None
    """Optional policy-server API token."""

    scheduler: ActionSchedulerType = ActionSchedulerType.CHUNK
    """Action scheduler used to consume inference chunks."""


@register_policy
class Gr00tRemoteClosedloopPolicy(PolicyBase[Gr00tRemoteClosedloopPolicyCfg]):
    """GR00T closed-loop policy that delegates inference to a remote GR00T server.

    Uses GR00T's native ``PolicyClient`` (from ``gr00t.policy.server_client``)
    to communicate with a GR00T policy server.
    """

    name = "gr00t_remote_closedloop"

    @classmethod
    def default_image_size(cls, config: Gr00tRemoteClosedloopPolicyCfg) -> tuple[int, int]:
        """Return twice the (height, width) the GR00T policy config pads and resizes camera images to.

        GR00T's preprocessing pads each frame to a square and resizes it to ``target_image_size``, but skips
        both when the frame already has that size. Fitting cameras into twice the target keeps that step
        running, so the policy sees the same padded view as with full-resolution cameras at a quarter of
        the pixels.
        """
        policy_config = create_config_from_yaml(config.policy_config_yaml_path, Gr00tClosedloopPolicyCfg)
        height, width = policy_config.target_image_size[:2]
        return 2 * int(height), 2 * int(width)

    def __init__(self, config: Gr00tRemoteClosedloopPolicyCfg):
        super().__init__(config)

        action_scheduler_cls = ActionSchedulerType(config.scheduler).get_scheduler_cls()

        # Policy config (for obs/action translation — no model loading)
        # TODO(xinjieyao, 2026-04-27): to be refactored
        self.policy_config: Gr00tClosedloopPolicyCfg = create_config_from_yaml(
            config.policy_config_yaml_path, Gr00tClosedloopPolicyCfg
        )
        self.num_envs = config.num_envs
        self.device = config.policy_device

        # Embodiment adapter (Arena observations/actions to and from GR00T state/action dicts)
        adapter_type = import_gr00t_embodiment_adapter_class(self.policy_config.gr00t_embodiment_adapter)
        self.embodiment_adapter = adapter_type()

        self.modality_configs = load_gr00t_modality_config_from_file(
            self.policy_config.modality_config_path,
            self.embodiment_adapter.embodiment_tag,
        )

        # Action / chunk shapes
        self.action_dim = self.embodiment_adapter.action_dim
        self.action_chunk_length = self.policy_config.action_chunk_length

        self._chunking_state: ActionScheduler | None = action_scheduler_cls(
            num_envs=self.num_envs,
            action_chunk_length=self.action_chunk_length,
            action_horizon=self.policy_config.action_horizon,
            action_dim=self.action_dim,
            device=self.device,
            dtype=torch.float,
        )

        # Connect to GR00T's native PolicyClient
        from gr00t.policy.server_client import PolicyClient

        client = PolicyClient(
            host=config.remote_host,
            port=config.remote_port,
            api_token=config.remote_api_token,
            strict=False,
        )
        self._client: Any | None = client
        if not client.ping():
            raise ConnectionError(f"Cannot reach GR00T policy server at {config.remote_host}:{config.remote_port}")

        self.task_description: str | None = None

    # ---------------------- Policy interface -------------------

    def set_task_description(self, task_description: str | None) -> str:
        if task_description is None:
            task_description = self.policy_config.language_instruction
        if not task_description:
            raise ValueError(
                "No language instruction provided. Set 'language_instruction' in the job config, "
                "pass --language_instruction on the CLI, or define 'task_description' on the task class."
            )
        self.task_description = task_description
        return self.task_description

    def get_action(self, env: gym.Env, observation: dict[str, Any]) -> torch.Tensor:
        assert self._chunking_state is not None, "GR00T remote policy has been closed"

        active_env_mask: torch.Tensor | None = None
        idle_ids = idle_env_ids(env) if env is not None else []
        if idle_ids:
            active_env_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            active_env_mask[idle_ids] = False

        def fetch_chunk(env_ids: torch.Tensor) -> torch.Tensor:
            return self._get_action_chunk(observation, self.policy_config.pov_cam_name_sim, env_ids=env_ids)

        hold_action: torch.Tensor | None = None
        if isinstance(self._chunking_state, SyncedBatchActionScheduler):
            hold_action = self._extract_hold_action(observation)
        elif idle_ids:
            hold_action = env.unwrapped.action_manager.action.to(device=self.device, dtype=torch.float)

        return self._chunking_state.get_action(
            fetch_chunk,
            hold_action=hold_action,
            active_env_mask=active_env_mask,
        )

    def _extract_hold_action(self, observation: dict[str, Any]) -> torch.Tensor:
        """Build the (num_envs, action_dim) action that holds waiting envs at their current state."""
        hold_action = self.embodiment_adapter.build_hold_action(observation)
        return hold_action.to(device=self.device, dtype=torch.float)

    def _get_action_chunk(
        self,
        observation: dict[str, Any],
        camera_names: list[str] | str = "robot_head_cam_rgb",
        env_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Get an action chunk from the remote GR00T server.

        Calls GR00T's PolicyClient to get the action chunk for ``env_ids`` (or all envs when ``None``).
        """
        if isinstance(camera_names, str):
            camera_names = [camera_names]

        if env_ids is not None:
            expected_batch_size = int(env_ids.numel())
            assert expected_batch_size > 0, "env_ids must be non-empty when requesting an action chunk"
            is_full_identity = expected_batch_size == self.num_envs and torch.equal(
                env_ids, torch.arange(self.num_envs, device=env_ids.device, dtype=env_ids.dtype)
            )
            obs_for_fetch = observation if is_full_identity else _slice_observation(observation, env_ids)
        else:
            expected_batch_size = self.num_envs
            obs_for_fetch = observation

        # 1. Reuse the same obs translation as local policy
        assert self.task_description is not None, "Task description is not set"
        assert self._client is not None, "GR00T remote policy has been closed"
        rgb_list_np = extract_rgb_numpy_from_torch(nested_obs=obs_for_fetch, camera_names=camera_names)
        state_np = self.embodiment_adapter.extract_state_np(obs_for_fetch)
        policy_observations = build_gr00t_policy_observations(
            rgb_list_np=rgb_list_np,
            state_np=state_np,
            task_description=self.task_description,
            policy_config=self.policy_config,
            modality_configs=self.modality_configs,
        )

        # 2. Call GR00T's own client
        robot_action_policy, _ = self._client.get_action(policy_observations)

        # 3. Action translation from policy output to sim action tensor
        action_tensor = to_tensor(self.embodiment_adapter.build_action_np(robot_action_policy), self.device)

        assert action_tensor.shape[0] == expected_batch_size and action_tensor.shape[1] >= self.action_chunk_length
        assert action_tensor.shape[2] == self.action_dim, (
            f"{type(self.embodiment_adapter).__name__}.build_action_np returned width {action_tensor.shape[2]},"
            f" expected action_dim {self.action_dim}"
        )
        return action_tensor

    def reset(self, env_ids: torch.Tensor | None = None):
        if env_ids is None:
            env_ids = slice(None)
        assert self._client is not None, "GR00T remote policy has been closed"
        assert self._chunking_state is not None, "GR00T remote policy has been closed"
        self._client.reset()
        self._chunking_state.reset(env_ids)

    def close(self) -> None:
        """Release Arena-side resources for the remote GR00T policy client."""
        client = self._client
        chunking_state = self._chunking_state
        try:
            if client is not None:
                socket = getattr(client, "socket", None)
                context = getattr(client, "context", None)
                try:
                    if socket is not None:
                        socket.close(linger=0)
                finally:
                    if context is not None:
                        context.term()
        finally:
            self._client = None
            self._chunking_state = None
            self.modality_configs = None
            if chunking_state is not None and hasattr(chunking_state, "idle_steps"):
                total_idle_steps = int(chunking_state.idle_steps.sum().item())
                if total_idle_steps > 0:
                    print(
                        f"[{type(self).__name__}] {total_idle_steps} env-steps held without inference after the"
                        " envs' last episode ended"
                    )


def _slice_observation(observation: dict[str, Any], env_ids: torch.Tensor) -> dict[str, Any]:
    """Return a shallow view of ``observation`` restricted to ``env_ids`` along dimension 0."""
    sliced: dict[str, Any] = {}
    for key, value in observation.items():
        if isinstance(value, dict):
            sliced[key] = _slice_observation(value, env_ids)
        elif isinstance(value, torch.Tensor):
            sliced[key] = value[env_ids.to(value.device)]
        elif isinstance(value, np.ndarray):
            sliced[key] = value[env_ids.cpu().numpy()]
        else:
            sliced[key] = value
    return sliced
