# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""OSMO workflows for policy servers that cannot run in the same pool as their Experiment Runner."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from isaaclab_arena.evaluation.arena_experiment import ArenaExperimentCfg
from osmo.tasks.policy_server_task import PolicyServerSubmissionCfg, PolicyServerTask, PolicyServerWorkflowResources
from osmo.workflows.server_task_registry import ServerTaskRegistry
from osmo.workflows.workflow import Workflow, WorkflowCfg

# Names of the group and the policy server task in a server workflow; the Experiment Runner task port-forwards to
# that task. As in the Experiment workflow, group and task names differ.
POLICY_SERVER_WORKFLOW_GROUP_NAME = "arena-policy-server"
POLICY_SERVER_WORKFLOW_TASK_NAME = "policy-server"


@dataclass
class PolicyServerWorkflowCfg:
    """Pool and resource overrides for policy servers that run in their own OSMO workflow, such as DreamZero's.

    A field left unset keeps the server type's default. The image comes from ``policy_servers.<policy>.image``, as for
    every policy server. The other workflow settings (priority, timeouts, labels and dry-run) come from the Experiment
    workflow.
    """

    pool: str | None = None
    """OSMO pool of each server workflow."""

    platform: str | None = None
    """Hardware platform of each server task."""

    cpus: int | None = None
    """CPU cores of each server task."""

    memory: str | None = None
    """Memory of each server task."""

    storage: str | None = None
    """Storage of each server task."""

    def apply_to_resources(self, default_resources: PolicyServerWorkflowResources) -> PolicyServerWorkflowResources:
        """Return the server type's default resources with every resource field set here replacing its default."""
        resource_overrides = {
            "pool": self.pool,
            "platform": self.platform,
            "cpus": self.cpus,
            "memory": self.memory,
            "storage": self.storage,
        }
        set_resource_overrides = {name: value for name, value in resource_overrides.items() if value is not None}
        return replace(default_resources, **set_resource_overrides)


class PolicyServerWorkflow(Workflow):
    """OSMO workflow that runs the policy server of one Run of an Experiment workflow."""

    constructs_groups_directly = True

    def __init__(self, workflow_cfg: WorkflowCfg, server_task: PolicyServerTask) -> None:
        super().__init__(workflow_cfg=workflow_cfg, task_cfg=server_task.task_cfg)
        self.server_task = server_task

    def _get_group_dicts(self) -> list[dict[str, Any]]:
        """Create the single group that runs the server task."""
        return [{"name": POLICY_SERVER_WORKFLOW_GROUP_NAME, "tasks": [self.server_task.create_task_dict()]}]


def create_policy_server_workflows(
    experiment_cfg: ArenaExperimentCfg,
    experiment_workflow_cfg: WorkflowCfg,
    policy_server_workflow_cfg: PolicyServerWorkflowCfg,
    policy_servers: Mapping[str, PolicyServerSubmissionCfg] | None = None,
) -> dict[str, PolicyServerWorkflow]:
    """Create one server workflow for each Run whose policy server runs in its own workflow.

    Each server workflow is named ``<experiment workflow name>-server-<Run index>``. It takes its pool and resources
    from the server type's defaults and the overrides, its image from ``policy_servers``, and everything else from
    the Experiment workflow.

    Args:
        experiment_cfg: Experiment whose Runs are submitted in the Experiment workflow.
        experiment_workflow_cfg: Settings of the Experiment workflow.
        policy_server_workflow_cfg: Pool and resource overrides for the server workflows.
        policy_servers: Settings for the policy servers of each client policy, keyed by the registered policy name.
            Policies left out use their server's defaults.

    Returns:
        The server workflows by Run name, in Run order. Runs without such a server are left out.
    """
    policy_server_workflows_by_run_name: dict[str, PolicyServerWorkflow] = {}
    for run_index, (run_name, run_cfg) in enumerate(experiment_cfg.runs.items()):
        server_type = ServerTaskRegistry().get_server_type_for_policy_cfg(run_cfg.policy)
        if server_type is None or server_type.separate_workflow_resources is None:
            continue
        server_task_cfg = server_type.task_cfg_for_policy(run_cfg.policy)
        policy_server_settings = (policy_servers or {}).get(server_type.policy_type.name)
        if policy_server_settings is not None:
            server_task_cfg = replace(server_task_cfg, image=policy_server_settings.image)
        server_task = server_type(server_task_cfg, lead=True, task_name=POLICY_SERVER_WORKFLOW_TASK_NAME)
        resources = policy_server_workflow_cfg.apply_to_resources(server_type.separate_workflow_resources)
        server_workflow_cfg = WorkflowCfg(
            workflow_name=f"{experiment_workflow_cfg.workflow_name}-server-{run_index}",
            pool=resources.pool,
            platform=resources.platform,
            cpus=resources.cpus,
            gpus=resources.gpus,
            memory=resources.memory,
            storage=resources.storage,
            priority=experiment_workflow_cfg.priority,
            exec_timeout=experiment_workflow_cfg.exec_timeout,
            queue_timeout=experiment_workflow_cfg.queue_timeout,
            labels=list(experiment_workflow_cfg.labels),
            dry_run=experiment_workflow_cfg.dry_run,
        )
        policy_server_workflows_by_run_name[run_name] = PolicyServerWorkflow(server_workflow_cfg, server_task)
    return policy_server_workflows_by_run_name
