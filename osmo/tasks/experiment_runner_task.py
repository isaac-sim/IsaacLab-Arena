# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""OSMO task that executes a complete Arena Experiment through ``experiment_runner.py``."""

from __future__ import annotations

import json
import shlex
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from isaaclab_arena.evaluation.arena_experiment import ArenaExperimentCfg
from isaaclab_arena.evaluation.arena_experiment_result import build_arena_run_result_metadata
from isaaclab_arena.evaluation.run_status import RunStatus
from isaaclab_arena.hydra.typed_experiment_serializer import serialize_arena_experiment_to_yaml
from isaaclab_arena.utils.git_stamp import ARENA_GIT_BRANCH_ENV_VAR, ARENA_GIT_SHA_ENV_VAR, UNKNOWN_GIT_STAMP_VALUE
from osmo.tasks.base_task import BaseTask, TaskCfg
from osmo.tasks.policy_server_tunnel import (
    OSMO_LOGIN_YAML_CREDENTIAL_FIELD,
    OSMO_LOGIN_YAML_ENV_VAR,
    START_TUNNEL_FUNCTION_NAME,
    PolicyServerTunnel,
)
from osmo.workflows.utils.yaml_utils import block_literal_str
from osmo.workflows.workflow_constants import DATASET_SWIFT_URL, OSMO_TASK_OUTPUT_DIR

# Repository-relative entry point executed inside the task container.
EXPERIMENT_RUNNER_SCRIPT = "isaaclab_arena/evaluation/experiment_runner.py"
# Default container image containing Arena and its runtime dependencies.
DEFAULT_EXPERIMENT_RUNNER_IMAGE = "nvcr.io/nvstaging/isaac-amr/isaaclab_arena:latest"
# Location where OSMO creates the effective Experiment YAML for the runner.
REMOTE_EXPERIMENT_PATH = "/tmp/arena_experiment.yaml"
# Result interpreted by the downstream Experiment output collector.
EXPERIMENT_RUNNER_RESULT_FILE_NAME = "experiment_runner_result.json"
# Grace period between SIGTERM and SIGKILL when the Experiment Runner exceeds its time budget.
EXPERIMENT_RUNNER_KILL_AFTER_SECONDS = 60
# Exit code recorded when the time budget runs out, as GNU timeout reports it.
EXPERIMENT_RUNNER_TIMEOUT_EXIT_CODE = 124
# Name of the bash function that runs the Experiment Runner after starting the tunnel to its policy server.
RUN_THROUGH_TUNNEL_FUNCTION_NAME = "run_experiment_runner_through_tunnel"


@dataclass
class ExperimentRunnerTaskCfg(TaskCfg):
    """Configuration for an OSMO Experiment Runner task."""

    image: str = DEFAULT_EXPERIMENT_RUNNER_IMAGE
    """Container image that runs the Arena Experiment."""

    record_camera_video: bool = False
    """Record one mp4 per (env, camera, episode) from each Run's camera observations.

    Off by default, so a Run that leaves its cameras off, such as a timing benchmark, does not render them. When on,
    the Experiment Runner turns on the cameras of every Run, also one that sets ``environment.enable_cameras: false``.
    """

    record_viewport_video: bool = False
    """Record a viewport video for each Run from a headless Kit visualizer; the runner then omits ``--viz none``."""

    osmo_token_credential: str = "osmo-token"
    """GENERIC OSMO credential whose ``login_yaml_b64`` field holds a base64-encoded OSMO ``login.yaml``. Only a Run
    whose policy server runs in its own workflow uses it, to tunnel to that workflow and cancel it."""


class ExperimentRunnerTask(BaseTask):
    """Lead OSMO task that runs every Run in one effective Arena Experiment."""

    def __init__(
        self,
        task_cfg: ExperimentRunnerTaskCfg,
        experiment_cfg: ArenaExperimentCfg,
        lead: bool | None = None,
        *,
        task_name: str,
        published_output_url: str | None = DATASET_SWIFT_URL,
        timeout_seconds: int | None = None,
        policy_server_tunnel: PolicyServerTunnel | None = None,
    ) -> None:
        """Create the task.

        Args:
            task_cfg: Experiment Runner task configuration.
            experiment_cfg: Experiment executed by this task.
            lead: Whether this is the lead task of its OSMO group.
            task_name: OSMO task name.
            published_output_url: URL the task output is published to, or None to keep it workflow-local.
            timeout_seconds: Time budget for ``experiment_runner.py``, including the wait for a policy server
                tunnel. When exceeded, the runner is killed and recorded as failed while the task still succeeds, so
                downstream tasks keep running. None means no budget.
            policy_server_tunnel: Tunnel to a policy server in another OSMO workflow, which the task opens before
                the Experiment Runner starts and whose workflow it cancels on exit. None when the policy needs no
                server or the server runs in the same group.
        """
        super().__init__(task_name=task_name, task_cfg=task_cfg, lead=lead)
        assert isinstance(experiment_cfg, ArenaExperimentCfg)
        assert timeout_seconds is None or timeout_seconds > 0, "Experiment Runner timeout must be positive"
        self.experiment_cfg = deepcopy(experiment_cfg)
        self.published_output_url = published_output_url
        self.timeout_seconds = timeout_seconds
        self.policy_server_tunnel = policy_server_tunnel

    def _get_image(self) -> str:
        return self.task_cfg.image

    def _get_inputs(self) -> list[dict[str, Any]]:
        return []

    def _get_outputs(self) -> list[dict[str, Any]]:
        """Publish this output externally, or leave it workflow-local for a downstream task."""
        return [] if self.published_output_url is None else [{"url": self.published_output_url}]

    def _get_credentials(self) -> dict[str, dict[str, str]]:
        """Add the OSMO login credential when the task tunnels to a policy server workflow."""
        credentials = super()._get_credentials()
        if self.policy_server_tunnel is not None:
            credentials[self.task_cfg.osmo_token_credential] = {
                OSMO_LOGIN_YAML_ENV_VAR: OSMO_LOGIN_YAML_CREDENTIAL_FIELD
            }
        return credentials

    def _get_files_to_create(self) -> list[dict[str, Any]]:
        """Embed the effective Experiment at the path consumed by ``experiment_runner.py``."""
        experiment_yaml = serialize_arena_experiment_to_yaml(self.experiment_cfg)
        return [
            *super()._get_files_to_create(),
            {"path": REMOTE_EXPERIMENT_PATH, "contents": block_literal_str(experiment_yaml)},
        ]

    def _get_run_script(self) -> str:
        """Build the shell entry point for the Experiment Runner task."""
        experiment_runner_command_arguments = [
            "isaaclab.sh",
            "-p",
            EXPERIMENT_RUNNER_SCRIPT,
            "--experiment_config",
            REMOTE_EXPERIMENT_PATH,
            "--experiment_output_directory",
            OSMO_TASK_OUTPUT_DIR,
            "--enable_cameras",
        ]
        # Viewport recording adds a headless Kit visualizer, which --viz none would disable.
        if not self.task_cfg.record_viewport_video:
            experiment_runner_command_arguments += ["--viz", "none"]
        if self.task_cfg.record_camera_video:
            experiment_runner_command_arguments.append("--record_camera_video")
        if self.task_cfg.record_viewport_video:
            experiment_runner_command_arguments.append("--record_viewport_video")
        experiment_runner_command = shlex.join(experiment_runner_command_arguments)
        if self.policy_server_tunnel is None:
            experiment_runner_setup_lines = []
            experiment_runner_condition = self._with_time_budget(experiment_runner_command, str(self.timeout_seconds))
        else:
            experiment_runner_setup_lines = self._create_run_through_tunnel_lines(experiment_runner_command)
            experiment_runner_condition = RUN_THROUGH_TUNNEL_FUNCTION_NAME
        experiment_runner_result_path = shlex.quote(f"{OSMO_TASK_OUTPUT_DIR}/{EXPERIMENT_RUNNER_RESULT_FILE_NAME}")
        run_metadata_json = shlex.quote(
            json.dumps({
                run_name: build_arena_run_result_metadata(run_cfg)
                for run_name, run_cfg in self.experiment_cfg.runs.items()
            })
        )
        write_experiment_runner_result_command = (
            'printf \'{"execution_status":"%s","process_exit_code":%d,'
            '"start_timestamp_ns":%d,"end_timestamp_ns":%d,'
            '"git_sha":"%s","git_branch":"%s","runs":%s}\\n\' '
            '"$experiment_runner_execution_status" "$experiment_runner_process_exit_code" '
            '"$experiment_runner_start_timestamp_ns" "$experiment_runner_end_timestamp_ns" '
            f'"${{{ARENA_GIT_SHA_ENV_VAR}:-{UNKNOWN_GIT_STAMP_VALUE}}}" '
            f'"${{{ARENA_GIT_BRANCH_ENV_VAR}:-{UNKNOWN_GIT_STAMP_VALUE}}}" '
            f"{run_metadata_json} > {experiment_runner_result_path}"
        )
        return "\n".join([
            "# Record the application result without failing the OSMO task.",
            "experiment_runner_start_timestamp_ns=$(date +%s%N)",
            *experiment_runner_setup_lines,
            f"if {experiment_runner_condition}; then",
            "  experiment_runner_process_exit_code=0",
            f"  experiment_runner_execution_status={RunStatus.COMPLETED.value}",
            "else",
            "  experiment_runner_process_exit_code=$?",
            f"  experiment_runner_execution_status={RunStatus.FAILED.value}",
            "fi",
            "experiment_runner_end_timestamp_ns=$(date +%s%N)",
            "",
            "# Publish the result for the collector, then always report success to OSMO.",
            write_experiment_runner_result_command,
            "exit 0",
            "",
        ])

    def _with_time_budget(self, command: str, timeout_seconds_word: str) -> str:
        """Return ``command`` run under GNU timeout, or unchanged without a time budget.

        Args:
            command: Shell command to run.
            timeout_seconds_word: Shell word for the time left in the budget, in seconds.
        """
        if self.timeout_seconds is None:
            return command
        # GNU timeout exits 124 after SIGTERM, or 137 when SIGKILL was needed; both count as failed.
        return f"timeout --kill-after={EXPERIMENT_RUNNER_KILL_AFTER_SECONDS} {timeout_seconds_word} {command}"

    def _create_run_through_tunnel_lines(self, experiment_runner_command: str) -> list[str]:
        """Return bash lines that define a function starting the policy server tunnel, then the Experiment Runner.

        The function fails without starting the Experiment Runner when the tunnel cannot start. With a time budget,
        the wait for the tunnel counts against it, so the Run ends before OSMO times out its group.
        """
        tunnel_lines = [
            "# Cancel the policy server workflow and stop the tunnel to it when this task exits.",
            self.policy_server_tunnel.create_exit_trap_command(),
            self.policy_server_tunnel.create_start_function(),
        ]
        if self.timeout_seconds is None:
            return [
                *tunnel_lines,
                f"{RUN_THROUGH_TUNNEL_FUNCTION_NAME}() {{",
                f"  {START_TUNNEL_FUNCTION_NAME} || return",
                f"  {experiment_runner_command}",
                "}",
            ]
        budgeted_experiment_runner_command = self._with_time_budget(
            experiment_runner_command, '"$experiment_runner_remaining_seconds"'
        )
        return [
            f"experiment_runner_deadline_seconds=$(( $(date +%s) + {self.timeout_seconds} ))",
            *tunnel_lines,
            f"{RUN_THROUGH_TUNNEL_FUNCTION_NAME}() {{",
            f'  {START_TUNNEL_FUNCTION_NAME} "$experiment_runner_deadline_seconds" || return',
            "  local experiment_runner_remaining_seconds=$(( experiment_runner_deadline_seconds - $(date +%s) ))",
            "  if (( experiment_runner_remaining_seconds <= 0 )); then",
            '    echo "The time budget ran out while waiting for the policy server tunnel" >&2',
            f"    return {EXPERIMENT_RUNNER_TIMEOUT_EXIT_CODE}",
            "  fi",
            f"  {budgeted_experiment_runner_command}",
            "}",
        ]
