# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""OSMO workflow for evaluating complete Arena Experiments."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from isaaclab_arena.evaluation.arena_experiment import ArenaExperimentCfg
from isaaclab_arena.evaluation.arena_experiment_result import ArenaExperimentResult
from isaaclab_arena.evaluation.arena_run import ArenaRunCfg
from osmo.tasks.base_task import BaseTask
from osmo.tasks.collect_experiment_outputs_task import CollectExperimentOutputsTask
from osmo.tasks.experiment_runner_task import ExperimentRunnerTask, ExperimentRunnerTaskCfg
from osmo.tasks.policy_server_task import PolicyServerSubmissionCfg, PolicyServerTask
from osmo.tasks.policy_server_tunnel import TUNNEL_HOST, PolicyServerTunnel
from osmo.workflows.server_task_registry import ServerTaskRegistry
from osmo.workflows.workflow import Workflow, WorkflowCfg, osmo_duration_to_seconds

# Part of each Run group's OSMO exec timeout reserved for stopping the Experiment Runner and uploading its output.
# A Run that would otherwise time out is recorded as failed instead, so the Experiment output is still collected.
EXPERIMENT_RUNNER_TIMEOUT_MARGIN_SECONDS = 30 * 60


class ArenaExperimentWorkflow(Workflow):
    """Run every Arena Experiment Run in its own OSMO group, co-scheduling each Run's server.

    A server that runs in its own workflow, such as DreamZero's, is not part of this workflow: its Run's Experiment
    Runner task tunnels to the server workflow that ``submit_arena_experiment`` submitted first.
    """

    constructs_groups_directly = True
    task_cfg_type = ExperimentRunnerTaskCfg
    experiment_output_resource_name = "experiment-output"

    def __init__(
        self,
        workflow_cfg: WorkflowCfg,
        experiment_cfg: ArenaExperimentCfg,
        task_cfg: ExperimentRunnerTaskCfg | None = None,
        policy_servers: Mapping[str, PolicyServerSubmissionCfg] | None = None,
        policy_server_tunnels_by_run_name: Mapping[str, PolicyServerTunnel] | None = None,
    ) -> None:
        """Create the workflow.

        Args:
            workflow_cfg: OSMO scheduling, resource, and timeout configuration.
            experiment_cfg: Experiment whose Runs become OSMO groups.
            task_cfg: Experiment Runner task configuration; its image also runs the output collector.
            policy_servers: Settings for the policy servers of each client policy, keyed by the registered policy
                name, for example ``pi0_remote``. Policies left out use their server's defaults.
            policy_server_tunnels_by_run_name: Tunnel to the submitted server workflow of each Run whose policy
                server runs in its own workflow.
        """
        assert isinstance(experiment_cfg, ArenaExperimentCfg)
        self.experiment_cfg = deepcopy(experiment_cfg)
        self.policy_servers = dict(policy_servers or {})
        self.policy_server_tunnels_by_run_name = dict(policy_server_tunnels_by_run_name or {})
        policy_names_with_servers = sorted(ServerTaskRegistry().get_server_types_by_policy_name())
        policy_names_without_servers = sorted(set(self.policy_servers) - set(policy_names_with_servers))
        assert not policy_names_without_servers, (
            f"policy_servers names policies without a policy server: {policy_names_without_servers}."
            f" Policies with a policy server: {policy_names_with_servers}"
        )
        super().__init__(
            workflow_cfg=workflow_cfg,
            task_cfg=task_cfg or ExperimentRunnerTaskCfg(),
        )

    def _get_group_dicts(self) -> list[dict[str, Any]]:
        """Create one independently scheduled group per Run, then collect their outputs into one Experiment output."""
        run_group_dicts: list[dict[str, Any]] = []
        experiment_runner_task_names_by_run_name: dict[str, str] = {}
        for run_index, (run_name, run_config) in enumerate(self.experiment_cfg.runs.items()):
            ArenaExperimentResult.assert_run_name_is_safe_path_component(run_name)
            run_group_dict, experiment_runner_task_name = self._create_run_group_dict(
                run_index,
                run_name,
                run_config,
            )
            run_group_dicts.append(run_group_dict)
            experiment_runner_task_names_by_run_name[run_name] = experiment_runner_task_name

        experiment_output_group_dict = self._create_experiment_output_group_dict(
            experiment_runner_task_names_by_run_name
        )
        return [*run_group_dicts, experiment_output_group_dict]

    def _create_run_group_dict(
        self,
        run_index: int,
        run_name: str,
        run_config: ArenaRunCfg,
    ) -> tuple[dict[str, Any], str]:
        """Create one OSMO group that executes a single-Run Arena Experiment, plus its server if any."""
        experiment_runner_task_name = f"experiment-runner-{run_index}"
        # Snapshot this Run alone so the Experiment Runner task embeds a single-Run Experiment. It exports no KPIs,
        # because the collector task writes and publishes the KPI files of the whole Experiment.
        single_run_experiment_config = ArenaExperimentCfg(
            runs={run_name: deepcopy(run_config)}, name=self.experiment_cfg.name, kpi_exporters=[]
        )

        policy_server_tasks: list[BaseTask] = []
        policy_server_tunnel: PolicyServerTunnel | None = None
        run_policy_config = single_run_experiment_config.runs[run_name].policy
        # Look up whether this client policy needs an OSMO inference server.
        server_type: type[PolicyServerTask] | None = ServerTaskRegistry().get_server_type_for_policy_cfg(
            run_policy_config
        )
        if server_type is not None and server_type.separate_workflow_resources is not None:
            # The server runs in its own workflow; the Experiment Runner task reaches it through a local tunnel.
            policy_server_tunnel = self.policy_server_tunnels_by_run_name.get(run_name)
            assert policy_server_tunnel is not None, (
                f"Run '{run_name}' needs its {server_type.__name__} in a separate OSMO workflow. Submit the"
                " Experiment with submit_arena_experiment, which submits that workflow first."
            )
            server_type.connect_client_policy(run_policy_config, remote_host=TUNNEL_HOST)
        elif server_type is not None:
            server_task_name = f"policy-server-{run_index}"
            # Point the client policy at this group's dedicated server task host/port.
            server_type.connect_client_policy(run_policy_config, remote_host=server_type.host_token(server_task_name))
            # Build the server deployment config from the Run's client policy (e.g. pi0 variant).
            server_cfg = server_type.task_cfg_for_policy(run_policy_config)
            policy_server_settings = self.policy_servers.get(server_type.policy_type.name)
            if policy_server_settings is not None:
                server_cfg = dataclasses.replace(server_cfg, image=policy_server_settings.image)
            # Instantiate the OSMO server task associated with the client policy.
            server_task = server_type(server_cfg, lead=False, task_name=server_task_name)
            policy_server_tasks.append(server_task)

        # Construct this after connecting the policy because the task snapshots the Experiment.
        experiment_runner_task = ExperimentRunnerTask(
            task_cfg=self.task_cfg,
            experiment_cfg=single_run_experiment_config,
            lead=True,
            task_name=experiment_runner_task_name,
            published_output_url=None,
            timeout_seconds=self._experiment_runner_timeout_seconds(),
            policy_server_tunnel=policy_server_tunnel,
        )
        run_group_tasks = [experiment_runner_task, *policy_server_tasks]

        run_group_dict = {
            "name": f"arena-run-{run_index}",
            "tasks": [run_group_task.create_task_dict() for run_group_task in run_group_tasks],
        }
        return run_group_dict, experiment_runner_task_name

    def _experiment_runner_timeout_seconds(self) -> int:
        """Return the Experiment Runner time budget that ends a Run before OSMO times out its group."""
        exec_timeout_seconds = osmo_duration_to_seconds(self.workflow_cfg.exec_timeout)
        assert exec_timeout_seconds > EXPERIMENT_RUNNER_TIMEOUT_MARGIN_SECONDS, (
            f"OSMO exec_timeout '{self.workflow_cfg.exec_timeout}' must exceed the"
            f" {EXPERIMENT_RUNNER_TIMEOUT_MARGIN_SECONDS}s reserved to stop the Experiment Runner and upload its output"
        )
        return exec_timeout_seconds - EXPERIMENT_RUNNER_TIMEOUT_MARGIN_SECONDS

    def _create_experiment_output_group_dict(
        self,
        experiment_runner_task_names_by_run_name: dict[str, str],
    ) -> dict[str, Any]:
        """Collect every Experiment Runner task output into one published Experiment output."""
        collect_experiment_outputs_task = CollectExperimentOutputsTask(
            task_name="collect-experiment-outputs",
            image=self.task_cfg.image,
            experiment_runner_task_names_by_run_name=experiment_runner_task_names_by_run_name,
            experiment_cfg=self.experiment_cfg,
            lead=True,
            resource=self.experiment_output_resource_name,
            output_url=self.workflow_cfg.output_url,
        )
        return {
            "name": "arena-experiment-output",
            "tasks": [collect_experiment_outputs_task.create_task_dict()],
        }

    def _create_resources_dict(self) -> dict[str, dict[str, Any]]:
        """Use configured resources for Runs and a CPU-only resource for collecting the Experiment output."""
        run_task_resource = self._create_resource_dict()
        experiment_output_task_resource = {**run_task_resource, "gpu": 0}
        return {
            "default": run_task_resource,
            self.experiment_output_resource_name: experiment_output_task_resource,
        }
