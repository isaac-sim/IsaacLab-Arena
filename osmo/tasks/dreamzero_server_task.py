# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""DreamZero inference-server task for OSMO Experiment workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from isaaclab_arena.policy.policy_base import PolicyCfg
from isaaclab_arena_dreamzero.policy.dreamzero_remote_config import DreamZeroRemotePolicyConfig
from isaaclab_arena_dreamzero.policy.dreamzero_remote_policy import DreamZeroRemotePolicy
from osmo.tasks.base_task import TaskCfg
from osmo.tasks.policy_server_task import PolicyServerTask, PolicyServerWorkflowResources
from osmo.workflows.server_task_registry import register_server_task
from osmo.workflows.workflow_constants import POLICY_SERVER_PORT

APP_DIR = "/workspace/dreamzero"
# The first connection goes through a tunnel that accepts connections before the server is reachable, and the
# server may still be loading its checkpoint, so the client waits much longer than its default.
INITIAL_CONNECT_WAIT_SECONDS = 3600


@dataclass
class DreamZeroServerTaskCfg(TaskCfg):
    """Config for the DreamZero inference-server task."""

    image: str = "nvcr.io/nvstaging/isaac-amr/isaaclab_arena:dreamzero-server-commit-checkpoints-20260709-130610"
    """DreamZero server image, with the DreamZero-DROID checkpoint baked in."""

    model_path: str = "${DREAMZERO_MODEL_PATH:-${MODELS_DIR:-/workspace/dreamzero/checkpoints}/DreamZero-DROID}"
    """Checkpoint path expression evaluated inside the task's entry script."""


@register_server_task
class DreamZeroServerTask(PolicyServerTask):
    """OSMO task that serves a DreamZero policy from its own workflow in an H100 pool.

    The server needs an H100-class GPU (it runs out of memory on an L40's 48 GiB), while Isaac Sim rendering needs
    an RTX-capable GPU (the RTX renderer crashes on dgx-h100 nodes). No OSMO pool offers both, and a group runs in
    one pool, so the server runs in its own workflow and the Experiment Runner task tunnels to it.
    """

    policy_type = DreamZeroRemotePolicy
    task_cfg_type = DreamZeroServerTaskCfg
    separate_workflow_resources = PolicyServerWorkflowResources(
        pool="isaac-dev-h100-01",
        platform="dgx-h100",
        cpus=11,
        gpus=1,
        memory="128Gi",
        storage="100Gi",
    )

    @classmethod
    def connect_client_policy(cls, policy_cfg: PolicyCfg, remote_host: str) -> None:
        """Point the client at the server and give its first connection at least ``INITIAL_CONNECT_WAIT_SECONDS``."""
        assert isinstance(policy_cfg, DreamZeroRemotePolicyConfig)
        super().connect_client_policy(policy_cfg, remote_host)
        policy_cfg.initial_connect_wait_s = max(policy_cfg.initial_connect_wait_s, INITIAL_CONNECT_WAIT_SECONDS)

    def __init__(
        self,
        task_cfg: DreamZeroServerTaskCfg | None = None,
        lead: bool | None = None,
        *,
        task_name: str,
    ) -> None:
        super().__init__(task_name=task_name, task_cfg=task_cfg or self.task_cfg_type(), lead=lead)

    def _get_image(self) -> str:
        return self.task_cfg.image

    def _get_inputs(self) -> list[dict[str, Any]]:
        return []

    def _get_outputs(self) -> list[dict[str, Any]]:
        return []

    def _get_environment(self) -> dict[str, str]:
        return {
            **super()._get_environment(),
            "NCCL_DEBUG": "INFO",
            "NO_ALBUMENTATIONS_UPDATE": "1",
        }

    def _get_run_script(self) -> str:
        return (
            "set -euxo pipefail\n"
            "nvidia-smi\n"
            f"cd {APP_DIR}\n"
            "exec env CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run \\\n"
            "  --standalone \\\n"
            "  --nproc_per_node=1 \\\n"
            "  socket_test_optimized_AR.py \\\n"
            f"  --port {POLICY_SERVER_PORT} \\\n"
            "  --enable-dit-cache \\\n"
            f'  --model-path "{self.task_cfg.model_path}"\n'
        )
