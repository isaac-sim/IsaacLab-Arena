# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""FLUX 3 Action inference-server task."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from isaaclab_arena_flux.policy.flux_remote_policy import FluxRemotePolicy
from osmo.tasks.base_task import TaskCfg
from osmo.tasks.policy_server_task import PolicyServerTask
from osmo.workflows.server_task_registry import register_server_task
from osmo.workflows.workflow_constants import POLICY_SERVER_PORT


@dataclass
class FluxServerTaskCfg(TaskCfg):
    """Config for the FLUX 3 Action inference-server task."""

    image: str = "nvcr.io/nvstaging/isaac-amr/isaaclab_arena:flux_server"
    """FLUX server image (built by isaaclab_arena_policies/isaaclab_arena_flux/docker/build_server_image.sh)."""


@register_server_task
class FluxServerTask(PolicyServerTask):
    """OSMO task that serves the FLUX 3 Action DROID policy for an eval/policy-runner task to connect to."""

    policy_type = FluxRemotePolicy
    task_cfg_type = FluxServerTaskCfg

    def __init__(
        self,
        task_cfg: FluxServerTaskCfg | None = None,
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

    def _get_run_script(self) -> str:
        # The image bakes in the policy package and its encoders and sets POLICY_REPO, POLICY_REVISION and
        # POLICY_SUBFOLDER.
        # Unlike run_flux_server.sh, this omits --offload-text-encoder: the server task has a GPU to itself.
        # --no-compile-dit: run the DiT without torch.compile, because the compiled path fails during
        # warm-up at the pinned flux-action commit (see run_flux_server.sh).
        return (
            "set -euxo pipefail\n"
            "nvidia-smi\n"
            'exec flux-action serve-robolab --checkpoint "${POLICY_REPO}" --revision "${POLICY_REVISION}"'
            f' --subfolder "${{POLICY_SUBFOLDER}}" --port {POLICY_SERVER_PORT} --no-compile-dit\n'
        )
