# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Smoke tests of the Experiment Runner with a live GR00T remote closed-loop server.

CI starts a GR00T sidecar service, waits until it answers ping, then runs these tests
against that service. Any runner, env, camera, RPC, observation conversion, or
action conversion exception should surface as a nonzero subprocess exit.
"""

import os
import yaml

import pytest

from isaaclab_arena.tests.test_experiment_runner import read_run_statuses, run_experiment_runner

pytestmark = [
    pytest.mark.with_cameras,
    pytest.mark.with_subprocess,
    pytest.mark.gr00t_remote_e2e,
]

REMOTE_HOST_ENV = "GR00T_REMOTE_HOST"
REMOTE_PORT_ENV = "GR00T_REMOTE_PORT"
TIMEOUT_ENV = "GR00T_REMOTE_E2E_TIMEOUT"
DEFAULT_TIMEOUT_SEC = 900

POLICY_TYPE = "isaaclab_arena_gr00t.policy.gr00t_remote_closedloop_policy.Gr00tRemoteClosedloopPolicy"
POLICY_CONFIG = "isaaclab_arena_policies/isaaclab_arena_gr00t/policy/config/g1_locomanip_gr00t_closedloop_config.yaml"
ENVIRONMENT = "galileo_g1_locomanip_pick_and_place"
OBJECT_NAME = "brown_box"
EMBODIMENT = "g1_wbc_joint"
NUM_STEPS = 17


def _get_gr00t_remote_server() -> tuple[str, int, int]:
    """Return live GR00T server settings or skip when no sidecar is configured."""
    remote_host = os.environ.get(REMOTE_HOST_ENV)
    if not remote_host:
        pytest.skip(f"Set {REMOTE_HOST_ENV} to run this test against a live GR00T policy server.")

    remote_port = int(os.environ.get(REMOTE_PORT_ENV, "5555"))
    timeout_sec = int(os.environ.get(TIMEOUT_ENV, str(DEFAULT_TIMEOUT_SEC)))
    return remote_host, remote_port, timeout_sec


def _write_experiment_config(tmp_path, remote_host: str, remote_port: int, run_name: str, num_envs: int) -> str:
    """Write an Experiment with one Run of the GR00T remote closed-loop policy and return its path."""
    experiment_config = {
        "runs": {
            run_name: {
                "environment": {
                    "type": ENVIRONMENT,
                    "enable_cameras": True,
                    "object": OBJECT_NAME,
                    "embodiment": EMBODIMENT,
                },
                "environment_builder": {"num_envs": num_envs},
                "policy": {
                    "type": POLICY_TYPE,
                    "policy_config_yaml_path": POLICY_CONFIG,
                    "policy_device": "cuda",
                    "remote_host": remote_host,
                    "remote_port": remote_port,
                },
                "rollout_limit": {"num_steps": NUM_STEPS},
            },
        },
    }
    config_path = tmp_path / "test_gr00t_remote_closedloop_experiment_runner.yaml"
    config_path.write_text(yaml.safe_dump(experiment_config, sort_keys=False), encoding="utf-8")
    return str(config_path)


# Each environment count runs in its own Experiment Runner process, so each has the full GR00T_REMOTE_E2E_TIMEOUT.
@pytest.mark.parametrize(("run_name", "num_envs"), [("single_env", 1), ("multi_env", 3)])
def test_experiment_runner_with_gr00t_remote_closedloop_policy(tmp_path, run_name, num_envs):
    """Run a short closed-loop rollout against the live GR00T server."""
    remote_host, remote_port, timeout_sec = _get_gr00t_remote_server()
    config_path = _write_experiment_config(tmp_path, remote_host, remote_port, run_name, num_envs)
    experiment_output_directory = tmp_path / "output"

    run_experiment_runner(
        config_path,
        extra_args=["--experiment_output_directory", str(experiment_output_directory)],
        timeout_sec=timeout_sec,
    )

    assert read_run_statuses(experiment_output_directory) == {run_name: "completed"}
