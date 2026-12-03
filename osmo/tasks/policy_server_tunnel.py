# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tunnel from an Experiment Runner task to a policy server that runs in another OSMO workflow."""

from __future__ import annotations

import shlex
from dataclasses import dataclass

from osmo.workflows.utils.workflow_id import is_valid_workflow_id
from osmo.workflows.workflow_constants import POLICY_SERVER_PORT

# Host the Experiment Runner task reaches a tunnelled policy server at.
TUNNEL_HOST = "localhost"
# Environment variable that holds the base64-encoded OSMO login.yaml inside the task.
OSMO_LOGIN_YAML_ENV_VAR = "OSMO_LOGIN_YAML_B64"
# Field of the GENERIC OSMO credential that holds the base64-encoded login.yaml.
OSMO_LOGIN_YAML_CREDENTIAL_FIELD = "login_yaml_b64"
# Name of the bash function that starts the tunnel; it takes an optional deadline in seconds since the epoch.
START_TUNNEL_FUNCTION_NAME = "start_policy_server_tunnel"
# The task checks this many times, this many seconds apart, whether the tunnel's local port accepts connections.
TUNNEL_WAIT_ATTEMPTS = 240
TUNNEL_WAIT_INTERVAL_SECONDS = 15


@dataclass(frozen=True)
class PolicyServerTunnel:
    """Port-forward tunnel from an Experiment Runner task to a policy server task in another OSMO workflow.

    The task logs in to OSMO with a ``login.yaml`` from a GENERIC credential, which carries a refresh token, keeps
    ``osmo workflow port-forward`` running in the background, and reaches the server at ``TUNNEL_HOST``. When the
    task exits, it cancels the server workflow. A hard-killed task (OOM kill, node loss) skips that, and a task whose
    OSMO login failed cannot authenticate the cancel; the server workflow then runs until its own exec timeout.
    """

    server_workflow_id: str
    """OSMO workflow ID of the policy server workflow."""

    server_task_name: str
    """Name of the policy server task in that workflow."""

    def __post_init__(self) -> None:
        # The ID is spliced unquoted into the task's bash script, including a single-quoted trap, so reject any
        # value that could word-split, end the quoting, or inject a command.
        assert is_valid_workflow_id(self.server_workflow_id), f"Invalid OSMO workflow ID: {self.server_workflow_id!r}"
        assert self.server_task_name, "Policy server task name must be a non-empty string"

    def create_exit_trap_command(self) -> str:
        """Return the bash trap that cancels the server workflow and stops the tunnel when the task exits."""
        # Kill the background loop and the port-forward process it started: that process outlives the loop and
        # keeps the task's output pipes open, so the task would stay RUNNING. Never `kill 0`, which would also end
        # the entry script and fail the task.
        return (
            f"trap 'timeout 60 osmo workflow cancel {self.server_workflow_id}"
            ' --message "Experiment Runner task exited" || true;'
            " kill $(jobs -p) 2>/dev/null || true;"
            ' pkill -f "workflow port-forward" 2>/dev/null || true\' EXIT'
        )

    def create_start_function(self) -> str:
        """Return the bash function that logs in to OSMO, starts the tunnel, and waits for its local port.

        The function fails when the OSMO login cannot be written. The exit trap then cannot cancel the server
        workflow, so the function prints the command that does. It returns once the local port accepts
        connections, after ``TUNNEL_WAIT_ATTEMPTS`` checks, or at the deadline given as its optional first argument
        (seconds since the epoch). The tunnel keeps retrying in the background after the wait ends.
        """
        port_forward_command = shlex.join([
            "osmo",
            "workflow",
            "port-forward",
            self.server_workflow_id,
            self.server_task_name,
            "--port",
            str(POLICY_SERVER_PORT),
        ])
        manual_cancel_hint_line = (
            f'    echo "Without an OSMO login, this task cannot cancel policy server workflow {self.server_workflow_id}'
            " when it exits, so that workflow runs until its exec timeout. Cancel it with: osmo workflow cancel"
            f' {self.server_workflow_id}" >&2'
        )
        return "\n".join([
            f"{START_TUNNEL_FUNCTION_NAME}() {{",
            '  local deadline_seconds="${1:-}"',
            f'  if [ -z "${{{OSMO_LOGIN_YAML_ENV_VAR}:-}}" ]; then',
            (
                f'    echo "{OSMO_LOGIN_YAML_ENV_VAR} is empty: the OSMO credential of this task has no'
                f' {OSMO_LOGIN_YAML_CREDENTIAL_FIELD}" >&2'
            ),
            manual_cancel_hint_line,
            "    return 1",
            "  fi",
            (
                '  if ! { mkdir -p "$HOME/.config/osmo" &&'
                f' printf \'%s\' "${OSMO_LOGIN_YAML_ENV_VAR}" | base64 -d > "$HOME/.config/osmo/login.yaml"; }}; then'
            ),
            f'    echo "Could not write the OSMO login from {OSMO_LOGIN_YAML_ENV_VAR}" >&2',
            manual_cancel_hint_line,
            "    return 1",
            "  fi",
            "  # Restart the port-forward when it drops, for example during a long rollout.",
            "  (",
            "    while true; do",
            f"      {port_forward_command} || true",
            (
                f'      echo "Tunnel to policy server workflow {self.server_workflow_id} exited; restarting in'
                f' {TUNNEL_WAIT_INTERVAL_SECONDS}s ..."'
            ),
            f"      sleep {TUNNEL_WAIT_INTERVAL_SECONDS}",
            "    done",
            "  ) &",
            "  # The local port accepts connections before the server is reachable through it, so the policy's",
            "  # initial connection still waits for the server.",
            f"  for _ in $(seq 1 {TUNNEL_WAIT_ATTEMPTS}); do",
            f"    if (exec 3<>/dev/tcp/{TUNNEL_HOST}/{POLICY_SERVER_PORT}) 2>/dev/null; then return 0; fi",
            '    if [ -n "$deadline_seconds" ] && (( $(date +%s) >= deadline_seconds )); then break; fi',
            f'    echo "Waiting for the tunnel to policy server workflow {self.server_workflow_id} ..."',
            f"    sleep {TUNNEL_WAIT_INTERVAL_SECONDS}",
            "  done",
            f'  echo "The tunnel to policy server workflow {self.server_workflow_id} has not opened yet" >&2',
            "}",
        ])
