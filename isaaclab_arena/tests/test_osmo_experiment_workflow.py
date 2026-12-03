# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Verify distributed OSMO workflows for Arena Experiments."""

import json
import os
import subprocess
import time
import yaml
from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra.errors import ConfigCompositionException

from isaaclab_arena.evaluation.arena_experiment import ArenaExperimentCfg
from isaaclab_arena.evaluation.arena_experiment_config_loader import load_arena_experiment_from_config_file
from isaaclab_arena.evaluation.arena_run import ArenaRunCfg
from isaaclab_arena.evaluation.legacy_graph_environment_cli import LegacyGraphEnvironmentCfg
from isaaclab_arena.evaluation.run_status import RunStatus
from isaaclab_arena.policy.zero_action_policy import ZeroActionPolicyCfg
from isaaclab_arena.tests.utils.constants import TestConstants
from isaaclab_arena.utils.git_stamp import GitStamp
from isaaclab_arena_cosmos.policy import cosmos_remote_policy  # noqa: F401
from isaaclab_arena_cosmos.policy.cosmos_remote_config import CosmosPolicyVariant, CosmosRemotePolicyCfg
from isaaclab_arena_dreamzero.policy import dreamzero_remote_policy  # noqa: F401
from isaaclab_arena_dreamzero.policy.dreamzero_remote_config import DreamZeroRemotePolicyConfig
from isaaclab_arena_environments.pick_and_place_maple_table_environment import PickAndPlaceMapleTableEnvironmentCfg
from isaaclab_arena_flux.policy.flux_remote_config import FluxRemotePolicyCfg
from isaaclab_arena_gr00t.policy.gr00t_remote_closedloop_policy import Gr00tRemoteClosedloopPolicyCfg
from isaaclab_arena_openpi.policy import pi0_remote_policy  # noqa: F401
from isaaclab_arena_openpi.policy.pi0_remote_config import Pi0RemotePolicyCfg
from osmo.scripts.build_experiment_output import ARENA_EXPERIMENT_DEFINITION_FILENAME, load_experiment_runner_result
from osmo.submit_arena_experiment import (
    ArenaExperimentSubmissionCfg,
    build_arena_experiment_submission_cfg,
    main,
    submission_cfg_to_str,
    submit_arena_experiment,
    submit_arena_experiment_from_file,
)
from osmo.tasks.collect_experiment_outputs_task import (
    _REMOTE_BUILD_EXPERIMENT_OUTPUT_SCRIPT_PATH,
    _REMOTE_EXPERIMENT_DEFINITION_FILE_PATH,
    _REMOTE_EXPERIMENT_RUNNER_OUTPUT_DIRECTORIES_FILE_PATH,
    experiment_runner_output_directory_input_token,
)
from osmo.tasks.cosmos_server_task import CosmosServerTask, CosmosServerTaskCfg
from osmo.tasks.dreamzero_server_task import DreamZeroServerTaskCfg
from osmo.tasks.experiment_runner_task import (
    EXPERIMENT_RUNNER_RESULT_FILE_NAME,
    REMOTE_EXPERIMENT_PATH,
    ExperimentRunnerTask,
    ExperimentRunnerTaskCfg,
)
from osmo.tasks.flux_server_task import FluxServerTask, FluxServerTaskCfg
from osmo.tasks.gr00t_server_task import Gr00tServerTask, Gr00tServerTaskCfg
from osmo.tasks.pi0_server_task import Pi0ServerTask, Pi0ServerTaskCfg
from osmo.tasks.policy_server_task import PolicyServerSubmissionCfg
from osmo.tasks.policy_server_tunnel import PolicyServerTunnel
from osmo.workflows.arena_experiment_workflow import EXPERIMENT_RUNNER_TIMEOUT_MARGIN_SECONDS, ArenaExperimentWorkflow
from osmo.workflows.policy_server_workflow import PolicyServerWorkflowCfg
from osmo.workflows.server_task_registry import ServerTaskRegistry
from osmo.workflows.workflow import WorkflowCfg, WorkflowPriority, osmo_duration_to_seconds, parse_labels
from osmo.workflows.workflow_constants import DATASET_SWIFT_URL, OSMO_TASK_OUTPUT_DIR, POLICY_SERVER_PORT

# Composing complete Arena Experiments loads Isaac runtime modules, so these tests
# must not share a pytest process with the persistent SimulationApp tests.
pytestmark = pytest.mark.with_subprocess

REPOSITORY_ROOT = Path(__file__).parents[2]
OPENPI_EXPERIMENT_CFG_PATH = (
    REPOSITORY_ROOT / "isaaclab_arena_environments/experiment_configs/droid_pnp_srl_openpi_experiment.yaml"
)
OPENPI_RUN_NAME = "droid_pnp_srl_openpi_billiard_hall"
GETTING_STARTED_EXPERIMENT_CFG_PATH = (
    REPOSITORY_ROOT / "isaaclab_arena_environments/experiment_configs/getting_started_experiment.yaml"
)
DREAMZERO_EXPERIMENT_CFG_PATH = (
    REPOSITORY_ROOT / "isaaclab_arena_environments/experiment_configs/droid_pnp_dreamzero_experiment.yaml"
)
DREAMZERO_RUN_NAME = "droid_pnp_dreamzero"
ROBOLAB_PI0_AND_COSMOS_EXPERIMENT_CFG_PATH = (
    REPOSITORY_ROOT / "isaaclab_arena_environments/robolab/experiment_configs/robolab_2_tasks_pi0_and_cosmos.yaml"
)
DRY_RUN_OUTPUT_MARKER = "[dry-run] Rendered workflow YAML:"
# Shape of the ``osmo workflow submit`` stdout that the submission result is parsed from.
FAKE_OSMO_SUBMIT_STDOUT = """Workflow submit successful.
    Workflow ID        - arena-kpi-run-7
    Workflow Overview  - https://osmo.example.com/workflows/arena-kpi-run-7
"""
EXPERIMENT_NAME = "pnp_benchmark"
GR00T_CONFIG_YAML_PATH = (
    "isaaclab_arena_policies/isaaclab_arena_gr00t/policy/config/droid_manip_gr00t_closedloop_config.yaml"
)


def _pi0_experiment_cfg(first_variant: str = "pi05") -> ArenaExperimentCfg:
    return ArenaExperimentCfg(
        runs={
            "first": ArenaRunCfg(
                name="first",
                environment=PickAndPlaceMapleTableEnvironmentCfg(),
                policy=Pi0RemotePolicyCfg(
                    policy_variant=first_variant,
                    remote_host="user-host",
                    remote_port=9999,
                    ping_timeout=10,
                ),
            ),
            "second": ArenaRunCfg(
                name="second",
                environment=PickAndPlaceMapleTableEnvironmentCfg(),
                policy=Pi0RemotePolicyCfg(),
            ),
            "local": ArenaRunCfg(
                name="local",
                environment=PickAndPlaceMapleTableEnvironmentCfg(),
                policy=ZeroActionPolicyCfg(),
            ),
        },
        name=EXPERIMENT_NAME,
    )


def _mixed_experiment_cfg() -> ArenaExperimentCfg:
    return ArenaExperimentCfg(
        runs={
            "pi0_run": ArenaRunCfg(
                name="pi0_run",
                environment=PickAndPlaceMapleTableEnvironmentCfg(),
                policy=Pi0RemotePolicyCfg(),
            ),
            "gr00t_run": ArenaRunCfg(
                name="gr00t_run",
                environment=PickAndPlaceMapleTableEnvironmentCfg(),
                policy=Gr00tRemoteClosedloopPolicyCfg(policy_config_yaml_path=GR00T_CONFIG_YAML_PATH),
            ),
            "local": ArenaRunCfg(
                name="local",
                environment=PickAndPlaceMapleTableEnvironmentCfg(),
                policy=ZeroActionPolicyCfg(),
            ),
        },
        name=EXPERIMENT_NAME,
    )


def _zero_action_experiment_cfg() -> ArenaExperimentCfg:
    return ArenaExperimentCfg(
        runs={
            "baseline": ArenaRunCfg(
                name="baseline",
                environment=PickAndPlaceMapleTableEnvironmentCfg(),
                policy=ZeroActionPolicyCfg(),
            )
        },
        name=EXPERIMENT_NAME,
    )


def _dreamzero_experiment_cfg() -> ArenaExperimentCfg:
    return ArenaExperimentCfg(
        runs={
            "dreamzero_first": ArenaRunCfg(
                name="dreamzero_first",
                environment=PickAndPlaceMapleTableEnvironmentCfg(),
                policy=DreamZeroRemotePolicyConfig(),
            ),
            "local": ArenaRunCfg(
                name="local",
                environment=PickAndPlaceMapleTableEnvironmentCfg(),
                policy=ZeroActionPolicyCfg(),
            ),
            "dreamzero_second": ArenaRunCfg(
                name="dreamzero_second",
                environment=PickAndPlaceMapleTableEnvironmentCfg(),
                policy=DreamZeroRemotePolicyConfig(initial_connect_wait_s=7200),
            ),
        },
        name=EXPERIMENT_NAME,
    )


def _local_and_dreamzero_experiment_cfg(dreamzero_run_name: str) -> ArenaExperimentCfg:
    """Return an Experiment with a zero-action Run, then a DreamZero Run named ``dreamzero_run_name``."""
    return ArenaExperimentCfg(
        runs={
            "local": ArenaRunCfg(
                name="local",
                environment=PickAndPlaceMapleTableEnvironmentCfg(),
                policy=ZeroActionPolicyCfg(),
            ),
            dreamzero_run_name: ArenaRunCfg(
                name=dreamzero_run_name,
                environment=PickAndPlaceMapleTableEnvironmentCfg(),
                policy=DreamZeroRemotePolicyConfig(),
            ),
        },
        name=EXPERIMENT_NAME,
    )


def _fake_osmo_submit_stdout(workflow_id: str) -> str:
    return FAKE_OSMO_SUBMIT_STDOUT.replace("arena-kpi-run-7", workflow_id)


_run_subprocess = subprocess.run


def _patch_osmo_workflow_submit(monkeypatch, fake_osmo_submit) -> None:
    """Fake ``osmo workflow submit`` with ``fake_osmo_submit`` and run every other command for real.

    Other commands run during a submission, such as the ``uname -p`` that Warp runs when it initializes.
    """

    def run_or_fake_osmo_submit(command, **kwargs):
        if list(command[:3]) == ["osmo", "workflow", "submit"]:
            return fake_osmo_submit(command, **kwargs)
        return _run_subprocess(command, **kwargs)

    monkeypatch.setattr("osmo.workflows.workflow.subprocess.run", run_or_fake_osmo_submit)


def _task_file(task: dict, remote_path: str) -> dict:
    return next(file for file in task["files"] if file["path"] == remote_path)


def _embedded_experiment(task: dict) -> dict:
    experiment_file = _task_file(task, REMOTE_EXPERIMENT_PATH)
    assert "localpath" not in experiment_file
    return yaml.safe_load(experiment_file["contents"])


def _rendered_workflow(output: str) -> dict:
    return yaml.safe_load(output[output.index("version: 2\n") :])


def _rendered_workflows(output: str) -> list[dict]:
    """Return every workflow a dry-run printed, in submission order."""
    return [yaml.safe_load(rendered_yaml) for rendered_yaml in output.split(DRY_RUN_OUTPUT_MARKER)[1:]]


def _workflow_groups(workflow: dict) -> list[dict]:
    return workflow["workflow"]["groups"]


def _workflow_tasks(workflow: dict, group_index: int = 0) -> list[dict]:
    return _workflow_groups(workflow)[group_index]["tasks"]


def _compose_submission(
    overrides: list[str] | None = None,
    experiment_cfg_path: Path = OPENPI_EXPERIMENT_CFG_PATH,
) -> ArenaExperimentSubmissionCfg:
    return build_arena_experiment_submission_cfg(experiment_cfg_path, overrides)


def _compose_and_submit(
    overrides: list[str],
    experiment_cfg_path: Path = OPENPI_EXPERIMENT_CFG_PATH,
) -> int:
    return submit_arena_experiment(_compose_submission(overrides, experiment_cfg_path)).returncode


def test_explicit_experiment_composes_typed_defaults():
    """Compose an explicit Experiment path with derived OSMO defaults."""
    submission_cfg = _compose_submission()

    assert isinstance(submission_cfg.experiment_cfg, ArenaExperimentCfg)
    assert len(submission_cfg.experiment_cfg.runs) == 9
    assert isinstance(submission_cfg.experiment_cfg.runs[OPENPI_RUN_NAME].policy, Pi0RemotePolicyCfg)
    assert submission_cfg.osmo == WorkflowCfg()
    assert submission_cfg.osmo.pool == "isaac-dev-l40s-04"
    assert submission_cfg.osmo.platform == "ovx-l40s"
    assert submission_cfg.experiment_runner == ExperimentRunnerTaskCfg()
    assert submission_cfg.experiment_runner.image == "nvcr.io/nvstaging/isaac-amr/isaaclab_arena:latest"


def test_experiment_cfg_override_changes_a_run_type():
    """Apply an ``experiment_cfg.runs`` override to the untyped Experiment, so it can change a Run's policy type."""
    # The OpenPI policy keys do not exist on ZeroActionPolicyCfg, so the whole policy section is replaced.
    submission_cfg = _compose_submission([f"experiment_cfg.runs.{OPENPI_RUN_NAME}.policy={{type:zero_action}}"])

    assert isinstance(submission_cfg.experiment_cfg.runs[OPENPI_RUN_NAME].policy, ZeroActionPolicyCfg)


def test_plus_on_experiment_cfg_shared_override_is_accepted(tmp_path):
    """Treat ``+experiment_cfg.shared...`` as a plain assignment, even for a path the Experiment lacks."""
    experiment_config_path = tmp_path / "experiment.yaml"
    experiment_config_path.write_text("""
shared:
  environment:
    type: pick_and_place_maple_table
    embodiment: droid_rel_joint_pos
  policy:
    type: zero_action
  rollout_limit:
    num_episodes: 1
runs:
  first: {}
  second: {}
""")

    submission_cfg = _compose_submission(
        ["+experiment_cfg.shared.rollout_limit.num_steps=7", "~experiment_cfg.shared.rollout_limit.num_episodes"],
        experiment_config_path,
    )

    assert {run.rollout_limit.num_steps for run in submission_cfg.experiment_cfg.runs.values()} == {7}


def test_unknown_run_in_experiment_cfg_override_lists_the_runs():
    """Reject an override for a Run the file does not declare, naming the declared Runs."""
    with pytest.raises(AssertionError, match=f"not declared.*{OPENPI_RUN_NAME}"):
        _compose_submission(["experiment_cfg.runs.no_such_run.rollout_limit.num_episodes=1"])


@pytest.mark.parametrize(
    "config_path", ["osmo.not_a_field", "experiment_runner.not_a_field", "servers", "policy_servers.not_a_policy.image"]
)
def test_hydra_rejects_unknown_typed_config_fields(config_path):
    """Let the structured Hydra root reject fields outside their owning config."""
    with pytest.raises(ConfigCompositionException, match=config_path.split(".", maxsplit=1)[-1]):
        _compose_submission([f"{config_path}=true"])


def test_fans_out_single_run_experiments_with_dedicated_pi0_servers_and_one_experiment_output():
    """Render one independent Run group per Run and collect their outputs into one Experiment output."""
    source_experiment_cfg = _pi0_experiment_cfg()
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=WorkflowCfg(workflow_name="pi0-experiment"),
        experiment_cfg=source_experiment_cfg,
    )

    rendered_workflow = workflow.generate_workflow()
    groups = _workflow_groups(rendered_workflow)
    assert rendered_workflow == workflow.generate_workflow()
    assert [group["name"] for group in groups] == [
        "arena-run-0",
        "arena-run-1",
        "arena-run-2",
        "arena-experiment-output",
    ]
    task_names = [task["name"] for group in groups for task in group["tasks"]]
    assert len(task_names) == len(set(task_names))
    workflow_names = [group["name"] for group in groups] + task_names
    normalized_workflow_names = [name.lower().replace("_", "-") for name in workflow_names]
    assert len(normalized_workflow_names) == len(set(normalized_workflow_names))

    first_tasks = groups[0]["tasks"]
    second_tasks = groups[1]["tasks"]
    local_tasks = groups[2]["tasks"]
    assert [task["name"] for task in first_tasks] == ["experiment-runner-0", "policy-server-0"]
    assert [task["name"] for task in second_tasks] == ["experiment-runner-1", "policy-server-1"]
    assert [task["name"] for task in local_tasks] == ["experiment-runner-2"]
    assert [[task["lead"] for task in group["tasks"]] for group in groups] == [
        [True, False],
        [True, False],
        [True],
        [True],
    ]

    first_experiment = _embedded_experiment(first_tasks[0])
    second_experiment = _embedded_experiment(second_tasks[0])
    local_experiment = _embedded_experiment(local_tasks[0])
    assert list(first_experiment["runs"]) == ["first"]
    assert list(second_experiment["runs"]) == ["second"]
    assert list(local_experiment["runs"]) == ["local"]
    assert first_experiment["runs"]["first"]["policy"]["remote_host"] == Pi0ServerTask.host_token("policy-server-0")
    assert second_experiment["runs"]["second"]["policy"]["remote_host"] == Pi0ServerTask.host_token("policy-server-1")
    for run_name, experiment in (("first", first_experiment), ("second", second_experiment)):
        assert experiment["runs"][run_name]["policy"]["remote_port"] == POLICY_SERVER_PORT
    # Only the connection is rewritten: each Run keeps the ping timeout its policy asked for.
    assert first_experiment["runs"]["first"]["policy"]["ping_timeout"] == 10
    assert second_experiment["runs"]["second"]["policy"]["ping_timeout"] == Pi0RemotePolicyCfg.ping_timeout
    assert "remote_host" not in local_experiment["runs"]["local"]["policy"]
    assert "remote_port" not in local_experiment["runs"]["local"]["policy"]
    assert source_experiment_cfg.runs["first"].policy.remote_host == "user-host"
    assert source_experiment_cfg.runs["first"].policy.ping_timeout == 10

    experiment_runner_command = _task_file(first_tasks[0], "/tmp/entry.sh")["contents"]
    assert "set -euo pipefail" not in experiment_runner_command
    assert experiment_runner_command.startswith("# Record the application result without failing the OSMO task")
    one_day_seconds = 24 * 60 * 60
    assert (
        f"if timeout --kill-after=60 {one_day_seconds - EXPERIMENT_RUNNER_TIMEOUT_MARGIN_SECONDS} isaaclab.sh -p"
        in experiment_runner_command
    )
    assert "experiment_runner.py" in experiment_runner_command
    assert f"--experiment_config {REMOTE_EXPERIMENT_PATH}" in experiment_runner_command
    assert f"--experiment_output_directory '{OSMO_TASK_OUTPUT_DIR}'" in experiment_runner_command
    assert "--output_base_dir" not in experiment_runner_command
    assert "--enable_cameras" in experiment_runner_command
    assert "--viz none" in experiment_runner_command
    # Camera video is opt-in, so Runs that leave their cameras off keep them off.
    assert "--record_camera_video" not in experiment_runner_command
    assert "--record_viewport_video" not in experiment_runner_command
    assert "--continue_on_error" not in experiment_runner_command
    assert "experiment_runner_process_exit_code=$?" in experiment_runner_command
    assert "experiment_runner_execution_status=completed" in experiment_runner_command
    assert "experiment_runner_execution_status=failed" in experiment_runner_command
    # The start time is taken before the Experiment Runner process starts.
    assert "experiment_runner_start_timestamp_ns=$(date +%s%N)\nif " in experiment_runner_command
    # The end time is taken once the Experiment Runner process has exited, before the result is written.
    assert "fi\nexperiment_runner_end_timestamp_ns=$(date +%s%N)\n" in experiment_runner_command
    assert '"policy_variant": "pi05"' in experiment_runner_command
    assert '"name": "pick_and_place_maple_table"' in experiment_runner_command
    assert f"'{OSMO_TASK_OUTPUT_DIR}/{EXPERIMENT_RUNNER_RESULT_FILE_NAME}'" in experiment_runner_command
    assert "always report success to OSMO" in experiment_runner_command
    assert experiment_runner_command.endswith("exit 0\n")
    assert "runs." not in experiment_runner_command
    # A co-scheduled server is reached directly, so the task neither tunnels nor needs the OSMO login.
    assert "port-forward" not in experiment_runner_command
    assert "trap " not in experiment_runner_command
    for run_group in groups[:3]:
        assert run_group["tasks"][0]["credentials"] == {}

    assert first_tasks[0]["outputs"] == []
    assert second_tasks[0]["outputs"] == []
    assert local_tasks[0]["outputs"] == []

    server_command = _task_file(first_tasks[1], "/tmp/entry.sh")["contents"]
    assert (
        f"python arena_server/serve_batched_policy.py --port={POLICY_SERVER_PORT} policy:checkpoint" in server_command
    )
    assert "--policy.config=pi05_droid_jointpos_polaris" in server_command
    assert [file["path"] for file in first_tasks[1]["files"]] == ["/tmp/entry.sh"], "the script ships in the image"

    experiment_output_task = groups[3]["tasks"][0]
    assert experiment_output_task["name"] == "collect-experiment-outputs"
    assert experiment_output_task["resource"] == "experiment-output"
    assert experiment_output_task["inputs"] == [
        {"task": "experiment-runner-0"},
        {"task": "experiment-runner-1"},
        {"task": "experiment-runner-2"},
    ]
    assert experiment_output_task["outputs"] == [{"url": DATASET_SWIFT_URL}]
    experiment_runner_output_directories_by_run_name = json.loads(
        _task_file(experiment_output_task, _REMOTE_EXPERIMENT_RUNNER_OUTPUT_DIRECTORIES_FILE_PATH)["contents"]
    )
    assert experiment_runner_output_directories_by_run_name == {
        "first": experiment_runner_output_directory_input_token("experiment-runner-0"),
        "second": experiment_runner_output_directory_input_token("experiment-runner-1"),
        "local": experiment_runner_output_directory_input_token("experiment-runner-2"),
    }
    experiment_output_script_file = _task_file(experiment_output_task, _REMOTE_BUILD_EXPERIMENT_OUTPUT_SCRIPT_PATH)
    assert "localpath" not in experiment_output_script_file
    assert "def build_experiment_output" in experiment_output_script_file["contents"]
    assert "from isaaclab_arena.evaluation.arena_experiment_result import" in experiment_output_script_file["contents"]
    assert EXPERIMENT_RUNNER_RESULT_FILE_NAME in experiment_output_script_file["contents"]
    assert "from isaaclab_arena.evaluation.experiment_outputs import" in experiment_output_script_file["contents"]
    assert "aggregate_experiment_run_outputs(" in experiment_output_script_file["contents"]
    experiment_output_command = _task_file(experiment_output_task, "/tmp/entry.sh")["contents"]
    assert experiment_output_command.startswith("set -euo pipefail")
    assert _REMOTE_BUILD_EXPERIMENT_OUTPUT_SCRIPT_PATH in experiment_output_command
    assert (
        f"--experiment-runner-output-directories-file {_REMOTE_EXPERIMENT_RUNNER_OUTPUT_DIRECTORIES_FILE_PATH}"
        in experiment_output_command
    )
    assert "--experiment-output-directory" in experiment_output_command
    assert (
        f"cp {_REMOTE_EXPERIMENT_DEFINITION_FILE_PATH} '{OSMO_TASK_OUTPUT_DIR}/{ARENA_EXPERIMENT_DEFINITION_FILENAME}'"
        in experiment_output_command
    )
    assert OSMO_TASK_OUTPUT_DIR in experiment_output_command
    assert rendered_workflow["workflow"]["resources"]["experiment-output"]["gpu"] == 0


@pytest.mark.parametrize(
    ("git_environment", "expected_git_sha", "expected_git_branch"),
    [
        ({"ARENA_GIT_SHA": "0123abc", "ARENA_GIT_BRANCH": "feature/x"}, "0123abc", "feature/x"),
        ({}, "unknown", "unknown"),
    ],
)
def test_experiment_runner_script_writes_a_result_the_collector_loads(
    tmp_path, git_environment, expected_git_sha, expected_git_branch
):
    """The rendered shell script writes a failed runner's result in the format the collector parses."""
    task = ExperimentRunnerTask(
        task_cfg=ExperimentRunnerTaskCfg(),
        experiment_cfg=_zero_action_experiment_cfg(),
        lead=True,
        task_name="experiment-runner",
    )
    stub_bin_directory = tmp_path / "bin"
    stub_bin_directory.mkdir()
    isaaclab_stub = stub_bin_directory / "isaaclab.sh"
    isaaclab_stub.write_text("#!/bin/bash\nexit 3\n")
    isaaclab_stub.chmod(0o755)
    run_script = task._get_run_script().replace(OSMO_TASK_OUTPUT_DIR, str(tmp_path))
    subprocess_environment = {
        name: value for name, value in os.environ.items() if name not in ("ARENA_GIT_SHA", "ARENA_GIT_BRANCH")
    }
    subprocess_environment.update(git_environment)
    subprocess_environment["PATH"] = f"{stub_bin_directory}:{os.environ['PATH']}"

    before_ns = time.time_ns()
    subprocess.run(["bash", "-c", run_script], env=subprocess_environment, check=True)
    after_ns = time.time_ns()

    run_execution_report, run_metadata, git_stamp = load_experiment_runner_result(tmp_path, "baseline")
    assert run_execution_report.status is RunStatus.FAILED
    assert run_execution_report.process_exit_code == 3
    assert before_ns <= run_metadata["start_timestamp_ns"] <= run_metadata["end_timestamp_ns"] <= after_ns
    assert git_stamp == GitStamp(git_sha=expected_git_sha, git_branch=expected_git_branch)


def test_default_output_url_publishes_experiment_to_default_bucket():
    """Without an override, the collected Experiment output goes to the default per-workflow bucket."""
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=WorkflowCfg(workflow_name="default-output"),
        experiment_cfg=_zero_action_experiment_cfg(),
    )

    groups = _workflow_groups(workflow.generate_workflow())
    experiment_output_task = groups[-1]["tasks"][0]
    assert experiment_output_task["name"] == "collect-experiment-outputs"
    assert experiment_output_task["outputs"] == [{"url": DATASET_SWIFT_URL}]


def test_output_url_override_publishes_experiment_to_custom_bucket():
    """A configured ``output_url`` sets where the collected Experiment output is published."""
    custom_output_url = "swift://pdx.s8k.io/AUTH_team-isaac/custom_project/{{workflow_id}}"
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=WorkflowCfg(workflow_name="custom-output", output_url=custom_output_url),
        experiment_cfg=_zero_action_experiment_cfg(),
    )

    groups = _workflow_groups(workflow.generate_workflow())
    experiment_output_task = groups[-1]["tasks"][0]
    assert experiment_output_task["name"] == "collect-experiment-outputs"
    assert experiment_output_task["outputs"] == [{"url": custom_output_url}]


def test_output_url_override_allows_fixed_bucket_that_workflows_overwrite():
    """A fixed ``output_url`` without ``{{workflow_id}}`` is allowed, so later workflows overwrite the same path."""
    fixed_output_url = "swift://pdx.s8k.io/AUTH_team-isaac/custom_project"
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=WorkflowCfg(workflow_name="fixed-output", output_url=fixed_output_url),
        experiment_cfg=_zero_action_experiment_cfg(),
    )

    groups = _workflow_groups(workflow.generate_workflow())
    experiment_output_task = groups[-1]["tasks"][0]
    assert experiment_output_task["outputs"] == [{"url": fixed_output_url}]


def test_mixed_pi0_variants_derive_per_run_server_checkpoints():
    """Each Run's dedicated pi0 server follows that Run's client policy_variant."""
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=WorkflowCfg(workflow_name="mixed-pi0-variants"),
        experiment_cfg=_pi0_experiment_cfg(first_variant="pi0"),
    )

    groups = _workflow_groups(workflow.generate_workflow())
    first_server_command = _task_file(groups[0]["tasks"][1], "/tmp/entry.sh")["contents"]
    second_server_command = _task_file(groups[1]["tasks"][1], "/tmp/entry.sh")["contents"]
    assert "--policy.config=pi0_droid_jointpos_polaris" in first_server_command
    assert "--policy.dir=gs://openpi-assets-simeval/pi0_droid_jointpos" in first_server_command
    assert "--policy.config=pi05_droid_jointpos_polaris" in second_server_command
    assert "--policy.dir=gs://openpi-assets-simeval/pi05_droid_jointpos" in second_server_command


def test_mixed_cosmos_variants_derive_per_run_server_checkpoints():
    """Each Run's dedicated Cosmos server serves the checkpoint and prompt format of that Run's policy_variant."""
    experiment_cfg = ArenaExperimentCfg(
        runs={
            variant: ArenaRunCfg(
                name=variant,
                environment=PickAndPlaceMapleTableEnvironmentCfg(),
                policy=CosmosRemotePolicyCfg(policy_variant=variant),
            )
            for variant in ("cosmos3_edge", "cosmos3_nano")
        },
        name=EXPERIMENT_NAME,
    )
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=WorkflowCfg(workflow_name="mixed-cosmos-variants"),
        experiment_cfg=experiment_cfg,
    )

    groups = _workflow_groups(workflow.generate_workflow())
    edge_server_task = groups[0]["tasks"][1]
    nano_server_task = groups[1]["tasks"][1]
    assert edge_server_task["image"] == nano_server_task["image"] == CosmosServerTaskCfg().image
    edge_server_command = _task_file(edge_server_task, "/tmp/entry.sh")["contents"]
    nano_server_command = _task_file(nano_server_task, "/tmp/entry.sh")["contents"]
    assert "--checkpoint_path /workspace/baked_checkpoint_edge " in edge_server_command
    assert "--checkpoint_path /workspace/baked_checkpoint_nano " in nano_server_command
    assert "--format-prompt-as-json True" in edge_server_command
    assert "--format-prompt-as-json" not in nano_server_command
    nano_policy = _embedded_experiment(groups[1]["tasks"][0])["runs"]["cosmos3_nano"]["policy"]
    # The serializer writes enums by name; the typed loader accepts the name or the value.
    assert nano_policy["policy_variant"] == CosmosPolicyVariant.NANO.name
    assert nano_policy["open_loop_horizon"] is None


def test_flux_run_co_schedules_flux_server():
    """A FLUX Run gets a dedicated FLUX server task serving the baked policy on the policy-server port."""
    experiment_cfg = ArenaExperimentCfg(
        runs={
            "flux": ArenaRunCfg(
                name="flux",
                environment=PickAndPlaceMapleTableEnvironmentCfg(),
                policy=FluxRemotePolicyCfg(),
            )
        },
        name=EXPERIMENT_NAME,
    )
    workflow = ArenaExperimentWorkflow(workflow_cfg=WorkflowCfg(workflow_name="flux"), experiment_cfg=experiment_cfg)

    groups = _workflow_groups(workflow.generate_workflow())
    server_task = groups[0]["tasks"][1]
    assert server_task["image"] == FluxServerTaskCfg().image
    server_command = _task_file(server_task, "/tmp/entry.sh")["contents"]
    assert "flux-action serve-robolab" in server_command
    assert f"--port {POLICY_SERVER_PORT}" in server_command
    flux_policy = _embedded_experiment(groups[0]["tasks"][0])["runs"]["flux"]["policy"]
    assert flux_policy["remote_host"] == FluxServerTask.host_token("policy-server-0")


def test_mixed_pi0_and_gr00t_experiment_fans_out_per_run_servers():
    """Derive one pi0 server and one GR00T server from a mixed Experiment; leave the local Run server-free."""
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=WorkflowCfg(workflow_name="mixed-experiment"),
        experiment_cfg=_mixed_experiment_cfg(),
    )

    groups = _workflow_groups(workflow.generate_workflow())
    assert [group["name"] for group in groups] == [
        "arena-run-0",
        "arena-run-1",
        "arena-run-2",
        "arena-experiment-output",
    ]
    pi0_tasks = groups[0]["tasks"]
    gr00t_tasks = groups[1]["tasks"]
    local_tasks = groups[2]["tasks"]
    assert [task["name"] for task in pi0_tasks] == ["experiment-runner-0", "policy-server-0"]
    assert [task["name"] for task in gr00t_tasks] == ["experiment-runner-1", "policy-server-1"]
    assert [task["name"] for task in local_tasks] == ["experiment-runner-2"]
    assert pi0_tasks[1]["image"] == Pi0ServerTaskCfg().image
    assert gr00t_tasks[1]["image"] == Gr00tServerTaskCfg().image
    assert "gr00t/eval/run_gr00t_server.py" in _task_file(gr00t_tasks[1], "/tmp/entry.sh")["contents"]

    pi0_policy = _embedded_experiment(pi0_tasks[0])["runs"]["pi0_run"]["policy"]
    assert pi0_policy["remote_host"] == Pi0ServerTask.host_token("policy-server-0")
    assert pi0_policy["remote_port"] == POLICY_SERVER_PORT
    gr00t_policy = _embedded_experiment(gr00t_tasks[0])["runs"]["gr00t_run"]["policy"]
    assert gr00t_policy["remote_host"] == Gr00tServerTask.host_token("policy-server-1")
    assert gr00t_policy["remote_port"] == POLICY_SERVER_PORT
    assert "remote_host" not in _embedded_experiment(local_tasks[0])["runs"]["local"]["policy"]


def test_workflow_tasks_name_no_osmo_credential():
    """Submit without asking the user for OSMO credentials, since Arena's assets load without a login."""
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=WorkflowCfg(workflow_name="no-credentials"),
        experiment_cfg=_mixed_experiment_cfg(),
    )

    groups = _workflow_groups(workflow.generate_workflow())
    credentials_by_task_name = {task["name"]: task["credentials"] for group in groups for task in group["tasks"]}
    assert "policy-server-0" in credentials_by_task_name
    assert "collect-experiment-outputs" in credentials_by_task_name
    assert all(credentials == {} for credentials in credentials_by_task_name.values())


def test_cosmos_run_co_schedules_the_cosmos_server():
    """Pair a Cosmos Run with a Cosmos server task in its group and point the client at it."""
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=WorkflowCfg(workflow_name="cosmos-experiment"),
        experiment_cfg=ArenaExperimentCfg(
            runs={
                "cosmos_run": ArenaRunCfg(
                    name="cosmos_run",
                    environment=PickAndPlaceMapleTableEnvironmentCfg(),
                    policy=CosmosRemotePolicyCfg(),
                )
            },
            name=EXPERIMENT_NAME,
        ),
    )

    tasks = _workflow_tasks(workflow.generate_workflow())

    assert [task["name"] for task in tasks] == ["experiment-runner-0", "policy-server-0"]
    served_policy = _embedded_experiment(tasks[0])["runs"]["cosmos_run"]["policy"]
    assert served_policy["type"].endswith(".CosmosRemotePolicy")
    assert served_policy["remote_host"] == CosmosServerTask.host_token("policy-server-0")
    assert served_policy["remote_port"] == POLICY_SERVER_PORT


def test_every_policy_server_task_requires_a_task_name():
    """Reject a server task that does not name its OSMO task instance."""
    server_types = ServerTaskRegistry().get_all_server_types()

    assert server_types
    for server_type in server_types:
        with pytest.raises(TypeError, match="task_name"):
            server_type(server_type.task_cfg_type())


def _rendered_zero_action_workflow(**workflow_cfg_kwargs) -> dict:
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=WorkflowCfg(workflow_name="labelled", **workflow_cfg_kwargs),
        experiment_cfg=_zero_action_experiment_cfg(),
    )
    return workflow.generate_workflow()["workflow"]


def test_workflow_carries_the_default_labels():
    """Render the default labels into the workflow spec unless the config overrides them."""
    assert _rendered_zero_action_workflow()["labels"] == {"workstreams": "isaac_lab_arena"}


def test_custom_labels_replace_the_defaults():
    """Render exactly the configured labels."""
    labels = _rendered_zero_action_workflow(labels=["team=robotics", "project=alpha"])["labels"]
    assert labels == {"team": "robotics", "project": "alpha"}


def test_workflow_without_labels_has_no_labels_key():
    """Omit the labels key when there are no label entries."""
    assert "labels" not in _rendered_zero_action_workflow(labels=[])


def test_malformed_and_duplicate_labels_are_rejected():
    """Reject an entry without a key or a separator, and a key given twice."""
    with pytest.raises(AssertionError, match="key=value"):
        parse_labels(["no_separator"])
    with pytest.raises(AssertionError, match="more than once"):
        parse_labels(["team=a", "team=b"])


def test_zero_action_submission_does_not_require_gr00t():
    """Prevent the native-uv regression that broke zero-action submissions without GR00T installed.

    Loading the policy server types imports every client policy module, so none of them may import gr00t.
    """
    child_script = (
        'import sys; sys.modules["gr00t"] = None; '
        "from osmo.submit_arena_experiment import main; "
        f'raise SystemExit(main(["--experiment_cfg", "{GETTING_STARTED_EXPERIMENT_CFG_PATH}", "--dry_run"]))'
    )
    result = subprocess.run(
        [TestConstants.python_path, "-c", child_script],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.count(DRY_RUN_OUTPUT_MARKER) == 1


def test_gr00t_cli_dry_run_renders_workflow(tmp_path, capsys):
    """Compose and render a derived GR00T Experiment submission through the real CLI parser."""
    experiment_path = tmp_path / "gr00t_experiment.yaml"
    experiment_path.write_text(
        f"""runs:
  gr00t_run:
    environment:
      type: pick_and_place_maple_table
    policy:
      type: isaaclab_arena_gr00t.policy.gr00t_remote_closedloop_policy.Gr00tRemoteClosedloopPolicy
      policy_config_yaml_path: {GR00T_CONFIG_YAML_PATH}
""",
        encoding="utf-8",
    )

    assert main(["--experiment_cfg", str(experiment_path), "--dry_run"]) == 0
    workflow = _rendered_workflow(capsys.readouterr().out)
    tasks = _workflow_tasks(workflow)
    assert [task["name"] for task in tasks] == ["experiment-runner-0", "policy-server-0"]
    assert tasks[1]["image"] == Gr00tServerTaskCfg().image
    served_policy = _embedded_experiment(tasks[0])["runs"]["gr00t_run"]["policy"]
    assert served_policy["remote_host"] == Gr00tServerTask.host_token("policy-server-0")
    assert served_policy["remote_port"] == POLICY_SERVER_PORT


def test_embeds_effective_experiment_yaml():
    """Embed the composed Experiment instead of staging its source file."""
    experiment_runner_task = ExperimentRunnerTask(
        task_cfg=ExperimentRunnerTaskCfg(image="registry.example.com/evaluator:typed-api"),
        experiment_cfg=_zero_action_experiment_cfg(),
        lead=True,
        task_name="experiment-runner",
    )

    eval_task = experiment_runner_task.create_task_dict()
    assert eval_task["image"] == "registry.example.com/evaluator:typed-api"
    embedded_experiment = _embedded_experiment(eval_task)
    assert embedded_experiment["runs"]["baseline"]["environment"]["type"] == "pick_and_place_maple_table"
    assert embedded_experiment["runs"]["baseline"]["policy"]["type"] == "zero_action"
    assert embedded_experiment["runs"]["baseline"]["environment_builder"]["num_envs"] == 1


def test_embedded_experiment_of_every_run_exports_no_kpis():
    """Embed an empty kpi_exporters in each single-Run Experiment; the collector task exports the KPIs."""
    source_experiment_cfg = _pi0_experiment_cfg()
    source_experiment_cfg.kpi_exporters = ["success_rate", "timing"]
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=WorkflowCfg(workflow_name="exporters-experiment"),
        experiment_cfg=source_experiment_cfg,
    )

    run_groups = _workflow_groups(workflow.generate_workflow())[:-1]

    assert run_groups
    for group in run_groups:
        assert _embedded_experiment(group["tasks"][0])["kpi_exporters"] == []


def test_embedded_experiment_of_every_run_keeps_the_experiment_name():
    """Embed the Experiment name in each single-Run Experiment so remote results keep it."""
    source_experiment_cfg = _pi0_experiment_cfg()
    source_experiment_cfg.name = "my-benchmark"
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=WorkflowCfg(workflow_name="named-experiment"),
        experiment_cfg=source_experiment_cfg,
    )

    groups = _workflow_groups(workflow.generate_workflow())

    run_groups = groups[:-1]
    assert run_groups
    for group in run_groups:
        assert _embedded_experiment(group["tasks"][0])["name"] == "my-benchmark"


def _collector_definition(workflow: dict) -> dict:
    experiment_output_task = _workflow_groups(workflow)[-1]["tasks"][0]
    definition_file = _task_file(experiment_output_task, _REMOTE_EXPERIMENT_DEFINITION_FILE_PATH)
    assert "localpath" not in definition_file
    return yaml.safe_load(definition_file["contents"])


@pytest.mark.parametrize("name", ["my benchmark", "--benchmark", "-x"])
def test_collector_task_embeds_the_experiment_definition_with_its_name(name):
    """The collector reads the Experiment name, and every Run, from the embedded Experiment Definition."""
    source_experiment_cfg = _zero_action_experiment_cfg()
    source_experiment_cfg.name = name
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=WorkflowCfg(workflow_name="named-collector"),
        experiment_cfg=source_experiment_cfg,
    )

    definition = _collector_definition(workflow.generate_workflow())

    assert definition["name"] == name
    assert list(definition["runs"]) == list(source_experiment_cfg.runs)


def _collector_kpi_exporters_for_submission(overrides: list[str], experiment_cfg_path: Path) -> list[str]:
    submission_cfg = _compose_submission(overrides, experiment_cfg_path=experiment_cfg_path)
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=submission_cfg.osmo,
        experiment_cfg=submission_cfg.experiment_cfg,
        task_cfg=submission_cfg.experiment_runner,
    )
    return _collector_definition(workflow.generate_workflow())["kpi_exporters"]


def test_collector_runs_the_kpi_exporters_of_the_experiment():
    """The collector's Experiment Definition lists the Experiment's kpi_exporters."""
    kpi_exporters = _collector_kpi_exporters_for_submission([], GETTING_STARTED_EXPERIMENT_CFG_PATH)

    assert kpi_exporters == ["success_rate", "timing"]


def test_kpi_exporters_override_narrows_the_collector_selection():
    """The collector's Experiment Definition lists only the overridden exporter names."""
    kpi_exporters = _collector_kpi_exporters_for_submission(
        ["experiment_cfg.kpi_exporters=[timing]"], GETTING_STARTED_EXPERIMENT_CFG_PATH
    )

    assert kpi_exporters == ["timing"]


def test_empty_kpi_exporters_override_gives_the_collector_no_exporters():
    """An empty kpi_exporters list gives the collector no names, so it exports no KPIs."""
    kpi_exporters = _collector_kpi_exporters_for_submission(
        ["experiment_cfg.kpi_exporters=[]"], GETTING_STARTED_EXPERIMENT_CFG_PATH
    )

    assert kpi_exporters == []


def test_unknown_kpi_exporter_fails_submission_with_the_valid_names():
    """Reject an exporter name that is not in the registry, listing the valid names."""
    with pytest.raises(
        AssertionError,
        match=(
            r"Unknown KPI exporters \['latency'\].*\['placement_success', 'resource_usage', 'success_rate', 'timing'\]"
        ),
    ):
        _compose_submission(
            ["experiment_cfg.kpi_exporters=[success_rate,latency]"],
            experiment_cfg_path=GETTING_STARTED_EXPERIMENT_CFG_PATH,
        )


def test_duplicate_kpi_exporters_fail_submission():
    """Reject a submission that selects the same KPI exporter twice."""
    with pytest.raises(AssertionError, match=r"duplicate KPI exporters \['timing'\]"):
        _compose_submission(
            ["experiment_cfg.kpi_exporters=[timing,timing]"], experiment_cfg_path=GETTING_STARTED_EXPERIMENT_CFG_PATH
        )


def test_osmo_workflow_cfg_has_no_kpi_exporters_field():
    """KPI exporters belong to the Experiment, so the submission's osmo section does not accept them."""
    assert not hasattr(WorkflowCfg(), "kpi_exporters")
    with pytest.raises(Exception, match="osmo.kpi_exporters"):
        _compose_submission(["osmo.kpi_exporters=[timing]"], experiment_cfg_path=GETTING_STARTED_EXPERIMENT_CFG_PATH)


def test_null_experiment_name_fails_submission():
    """Reject experiment_cfg.name=null, because an Experiment must have a name."""
    with pytest.raises(AssertionError, match="Experiment name must be a non-empty single-line string, got None"):
        _compose_submission(["experiment_cfg.name=null"])


@pytest.mark.parametrize("name", ["None", "none"])
def test_none_like_experiment_name_is_an_ordinary_string_at_submission(name):
    """Hydra parses only null as None, so experiment_cfg.name=None names the Experiment 'None'."""
    assert _compose_submission([f"experiment_cfg.name={name}"]).experiment_cfg.name == name


def test_experiment_name_can_be_overridden_at_submission():
    """Route experiment_cfg.name=<x> to the Experiment name of the submission."""
    submission_cfg = _compose_submission(["experiment_cfg.name=my-benchmark"])

    assert submission_cfg.experiment_cfg.name == "my-benchmark"


@pytest.mark.parametrize("quoted_name", ["true", "1e3"])
def test_quoted_boolean_or_number_like_experiment_name_keeps_its_text(quoted_name):
    """Quote experiment_cfg.name=<x> so Hydra keeps the text instead of converting it to a boolean or number."""
    submission_cfg = _compose_submission([f"experiment_cfg.name='{quoted_name}'"])

    assert submission_cfg.experiment_cfg.name == quoted_name


def test_result_wrapper_preserves_experiment_video_options():
    """Pass selected video options through the result-recording wrapper."""
    experiment_runner_task = ExperimentRunnerTask(
        task_cfg=ExperimentRunnerTaskCfg(record_camera_video=True, record_viewport_video=True),
        experiment_cfg=_zero_action_experiment_cfg(),
        lead=True,
        task_name="experiment-runner",
    )

    experiment_runner_command = _task_file(experiment_runner_task.create_task_dict(), "/tmp/entry.sh")["contents"]

    assert "--record_camera_video" in experiment_runner_command
    assert "--record_viewport_video" in experiment_runner_command
    # Viewport recording needs a visualizer, which --viz none would disable.
    assert "--viz" not in experiment_runner_command
    assert experiment_runner_command.startswith("# Record the application result without failing the OSMO task")
    assert experiment_runner_command.endswith("exit 0\n")


def test_experiment_runner_task_does_not_pass_a_kpi_exporters_option():
    """The Experiment Runner task has no KPI exporter option; its embedded Experiment selects none."""
    experiment_runner_task = ExperimentRunnerTask(
        task_cfg=ExperimentRunnerTaskCfg(),
        experiment_cfg=_zero_action_experiment_cfg(),
        lead=True,
        task_name="experiment-runner",
    )

    experiment_runner_command = _task_file(experiment_runner_task.create_task_dict(), "/tmp/entry.sh")["contents"]

    assert "--kpi_exporters" not in experiment_runner_command


def test_experiment_runner_without_timeout_runs_unbounded():
    """A task without a time budget runs the Experiment Runner directly."""
    experiment_runner_task = ExperimentRunnerTask(
        task_cfg=ExperimentRunnerTaskCfg(),
        experiment_cfg=_zero_action_experiment_cfg(),
        lead=True,
        task_name="experiment-runner",
    )

    experiment_runner_command = _task_file(experiment_runner_task.create_task_dict(), "/tmp/entry.sh")["contents"]

    assert "timeout" not in experiment_runner_command
    assert "if isaaclab.sh -p" in experiment_runner_command


def _tunnelled_experiment_runner_task(
    timeout_seconds: int | None = 3600, server_task_name: str = "policy-server"
) -> ExperimentRunnerTask:
    return ExperimentRunnerTask(
        task_cfg=ExperimentRunnerTaskCfg(),
        experiment_cfg=_zero_action_experiment_cfg(),
        lead=True,
        task_name="experiment-runner",
        timeout_seconds=timeout_seconds,
        policy_server_tunnel=PolicyServerTunnel(
            server_workflow_id="server-workflow-7", server_task_name=server_task_name
        ),
    )


def test_tunnelled_experiment_runner_logs_in_tunnels_and_cancels_the_server_workflow():
    """Render the OSMO login credential, the port-forward to the server task, and the cancel on exit."""
    task_dict = _tunnelled_experiment_runner_task().create_task_dict()
    run_script = _task_file(task_dict, "/tmp/entry.sh")["contents"]

    assert task_dict["credentials"]["osmo-token"] == {"OSMO_LOGIN_YAML_B64": "login_yaml_b64"}
    assert "osmo workflow port-forward server-workflow-7 policy-server --port 8000 || true" in run_script
    assert run_script.startswith("# Record the application result without failing the OSMO task")
    assert "trap 'timeout 60 osmo workflow cancel server-workflow-7 " in run_script
    assert "if run_experiment_runner_through_tunnel; then" in run_script
    assert "set -e" not in run_script
    assert run_script.endswith("exit 0\n")


def test_tunnelled_experiment_runner_quotes_the_server_task_name():
    """Quote the server task name in the port-forward command."""
    run_script = _tunnelled_experiment_runner_task(server_task_name="custom-server; false")._get_run_script()

    assert "port-forward server-workflow-7 'custom-server; false' --port" in run_script


def test_policy_server_tunnel_rejects_an_unsafe_server_workflow_id():
    """Reject a workflow ID that could end the quoting of the exit trap or inject a command."""
    with pytest.raises(AssertionError, match="Invalid OSMO workflow ID"):
        PolicyServerTunnel(server_workflow_id="id'; rm -rf /", server_task_name="policy-server")


def test_tunnelled_experiment_runner_counts_the_tunnel_wait_against_its_time_budget():
    """Start the budget before the tunnel wait and give the Experiment Runner only the remaining time."""
    run_script = _tunnelled_experiment_runner_task(timeout_seconds=3600)._get_run_script()

    deadline_line = "experiment_runner_deadline_seconds=$(( $(date +%s) + 3600 ))"
    assert deadline_line in run_script
    assert run_script.index(deadline_line) < run_script.index(
        'start_policy_server_tunnel "$experiment_runner_deadline_seconds"'
    )
    assert 'timeout --kill-after=60 "$experiment_runner_remaining_seconds" isaaclab.sh -p' in run_script
    assert "return 124" in run_script


def test_tunnelled_experiment_runner_without_time_budget_runs_unbounded():
    """Without a time budget, the tunnel wait has no deadline and the Experiment Runner no timeout."""
    run_script = _tunnelled_experiment_runner_task(timeout_seconds=None)._get_run_script()

    assert "experiment_runner_deadline_seconds" not in run_script
    assert "timeout --kill-after" not in run_script
    assert "  start_policy_server_tunnel || return\n  isaaclab.sh -p" in run_script


@pytest.mark.parametrize("osmo_login_yaml_b64", ["", "not base64!"])
def test_tunnelled_experiment_runner_records_a_failed_run_when_the_osmo_login_fails(tmp_path, osmo_login_yaml_b64):
    """A failed OSMO login fails the Run without starting the Experiment Runner, writes the result and cancels.

    The cancel needs the login, so the task also prints the command that cancels the server workflow by hand.
    """
    stub_bin_directory = tmp_path / "bin"
    stub_bin_directory.mkdir()
    command_log_path = tmp_path / "commands.log"
    # The pkill stub keeps the exit trap away from port-forward processes outside this test.
    for stub_name in ("osmo", "isaaclab.sh", "pkill"):
        stub_path = stub_bin_directory / stub_name
        stub_path.write_text(f'#!/bin/bash\necho "{stub_name} $*" >> {command_log_path}\nexit 0\n')
        stub_path.chmod(0o755)
    output_directory = tmp_path / "output"
    output_directory.mkdir()
    # OSMO runs the script from a file, so its text is not on the command line the exit trap's pkill matches.
    entry_script_path = tmp_path / "entry.sh"
    entry_script_path.write_text(
        _tunnelled_experiment_runner_task()._get_run_script().replace(OSMO_TASK_OUTPUT_DIR, str(output_directory))
    )
    subprocess_environment = {
        "PATH": f"{stub_bin_directory}:{os.environ['PATH']}",
        "HOME": str(tmp_path / "home"),
        "OSMO_LOGIN_YAML_B64": osmo_login_yaml_b64,
    }

    entry_script_result = subprocess.run(
        ["bash", str(entry_script_path)],
        env=subprocess_environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )

    run_execution_report, _, _ = load_experiment_runner_result(output_directory, "baseline")
    assert run_execution_report.status is RunStatus.FAILED
    assert run_execution_report.process_exit_code == 1
    command_log = command_log_path.read_text()
    assert "isaaclab.sh" not in command_log
    assert "osmo workflow cancel server-workflow-7" in command_log
    assert "pkill -f workflow port-forward" in command_log
    assert "Cancel it with: osmo workflow cancel server-workflow-7" in entry_script_result.stderr


def test_experiment_runner_timeout_ends_before_osmo_exec_timeout():
    """Each Run's Experiment Runner budget leaves a margin inside the configured OSMO exec timeout."""
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=WorkflowCfg(exec_timeout="3h"),
        experiment_cfg=_zero_action_experiment_cfg(),
    )

    run_group = _workflow_groups(workflow.generate_workflow())[0]
    experiment_runner_command = _task_file(run_group["tasks"][0], "/tmp/entry.sh")["contents"]

    expected_timeout_seconds = 3 * 60 * 60 - EXPERIMENT_RUNNER_TIMEOUT_MARGIN_SECONDS
    assert f"if timeout --kill-after=60 {expected_timeout_seconds} isaaclab.sh -p" in experiment_runner_command
    assert experiment_runner_command.endswith("exit 0\n")


def test_exec_timeout_must_exceed_experiment_runner_timeout_margin():
    """Reject an OSMO exec timeout that leaves no time to run the Experiment Runner."""
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=WorkflowCfg(exec_timeout="30m"),
        experiment_cfg=_zero_action_experiment_cfg(),
    )

    with pytest.raises(AssertionError, match="must exceed"):
        workflow.generate_workflow()


@pytest.mark.parametrize(
    ("duration", "expected_seconds"),
    [("45s", 45), ("30m", 1800), ("2h", 7200), ("1d", 86400)],
)
def test_osmo_duration_to_seconds(duration, expected_seconds):
    """Convert OSMO durations to seconds."""
    assert osmo_duration_to_seconds(duration) == expected_seconds


@pytest.mark.parametrize("duration", ["1", "1w", "10h5m", "h"])
def test_osmo_duration_to_seconds_rejects_unsupported_formats(duration):
    """Reject durations OSMO does not accept."""
    with pytest.raises(AssertionError):
        osmo_duration_to_seconds(duration)


def test_all_local_experiment_runs_standalone_without_servers():
    """An Experiment with no remote-policy Runs derives no servers and runs every Run standalone."""
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=WorkflowCfg(),
        experiment_cfg=_zero_action_experiment_cfg(),
    )

    groups = _workflow_groups(workflow.generate_workflow())
    assert [group["name"] for group in groups] == ["arena-run-0", "arena-experiment-output"]
    assert [task["name"] for task in groups[0]["tasks"]] == ["experiment-runner-0"]


def test_submission_removes_temporary_workflow(monkeypatch):
    """Submit one temporary workflow and remove it afterwards."""
    experiment_cfg = _pi0_experiment_cfg()
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=WorkflowCfg(),
        experiment_cfg=experiment_cfg,
    )
    captured_workflow_path = None

    def capture_submission(command, **kwargs):
        nonlocal captured_workflow_path
        assert kwargs["text"] is True
        assert command[:3] == ["osmo", "workflow", "submit"]
        captured_workflow_path = Path(command[3])
        assert captured_workflow_path.is_file()
        submitted_workflow = yaml.safe_load(captured_workflow_path.read_text(encoding="utf-8"))
        embedded_experiment = _embedded_experiment(_workflow_tasks(submitted_workflow)[0])
        assert embedded_experiment["runs"]["first"]["policy"]["type"].endswith(".Pi0RemotePolicy")
        return SimpleNamespace(returncode=23, stdout="")

    monkeypatch.setattr("osmo.workflows.workflow.subprocess.run", capture_submission)

    assert workflow.submit_workflow().returncode == 23
    assert captured_workflow_path is not None
    assert not captured_workflow_path.exists()


def test_submission_composes_defaults_experiment_and_overrides(tmp_path, capsys):
    """Resolve typed defaults, Experiment values, then CLI overrides."""
    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(
        """runs:
  openpi_maple_table:
    environment:
      type: pick_and_place_maple_table
    policy:
      type: isaaclab_arena_openpi.policy.pi0_remote_policy.Pi0RemotePolicy
      ping_timeout: 300.0
    rollout_limit:
      num_episodes: 2
""",
        encoding="utf-8",
    )
    return_code = _compose_and_submit(
        [
            "osmo.dry_run=true",
            "osmo.workflow_name=overridden-experiment",
            "experiment_runner.image=registry.example.com/evaluator:branch",
            "experiment_cfg.runs.openpi_maple_table.rollout_limit.num_episodes=4",
            "experiment_cfg.runs.openpi_maple_table.environment_builder.num_envs=2",
            "experiment_cfg.runs.openpi_maple_table.policy.ping_interval=33.0",
            "experiment_cfg.runs.openpi_maple_table.policy.ping_timeout=450.0",
            "experiment_cfg.runs.openpi_maple_table.policy.policy_variant=pi0",
        ],
        experiment_path,
    )

    assert return_code == 0
    rendered = capsys.readouterr().out
    assert "[dry-run] Rendered workflow YAML" in rendered
    workflow = _rendered_workflow(rendered)
    assert workflow["workflow"]["name"] == "overridden-experiment"
    tasks = _workflow_tasks(workflow)
    assert [task["name"] for task in tasks] == ["experiment-runner-0", "policy-server-0"]
    assert tasks[0]["image"] == "registry.example.com/evaluator:branch"
    assert tasks[1]["image"] == Pi0ServerTaskCfg().image

    experiment = _embedded_experiment(tasks[0])
    policy = experiment["runs"]["openpi_maple_table"]["policy"]
    assert experiment["runs"]["openpi_maple_table"]["rollout_limit"]["num_episodes"] == 4
    assert experiment["runs"]["openpi_maple_table"]["environment_builder"]["num_envs"] == 2
    assert policy["ping_interval"] == 33.0
    assert policy["remote_host"] == Pi0ServerTask.host_token("policy-server-0")
    assert policy["remote_port"] == POLICY_SERVER_PORT
    assert policy["ping_timeout"] == 450.0
    assert policy["policy_variant"] == "pi0"
    assert "experiment_cfg.runs" not in _task_file(tasks[0], "/tmp/entry.sh")["contents"]

    server_command = _task_file(tasks[1], "/tmp/entry.sh")["contents"]
    assert "--policy.config=pi0_droid_jointpos_polaris" in server_command
    assert "--policy.dir=gs://openpi-assets-simeval/pi0_droid_jointpos" in server_command


def test_policy_server_image_overrides_set_the_image_of_every_server_of_that_policy(tmp_path, capsys):
    """Run every server of a client policy from its policy_servers image, and keep each Run's server checkpoint."""
    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(
        """runs:
  pi0_first:
    environment:
      type: pick_and_place_maple_table
    policy:
      type: isaaclab_arena_openpi.policy.pi0_remote_policy.Pi0RemotePolicy
  cosmos:
    environment:
      type: pick_and_place_maple_table
    policy:
      type: isaaclab_arena_cosmos.policy.cosmos_remote_policy.CosmosRemotePolicy
  pi0_second:
    environment:
      type: pick_and_place_maple_table
    policy:
      type: isaaclab_arena_openpi.policy.pi0_remote_policy.Pi0RemotePolicy
      policy_variant: pi0
""",
        encoding="utf-8",
    )
    return_code = main([
        "--experiment_cfg",
        str(experiment_path),
        "--dry_run",
        "experiment_runner.image=registry.example.com/arena:test",
        "policy_servers.pi0_remote.image=registry.example.com/openpi:test",
        "policy_servers.cosmos_remote.image=registry.example.com/cosmos:test",
    ])

    assert return_code == 0
    groups = _workflow_groups(_rendered_workflow(capsys.readouterr().out))
    images_by_task_name = {task["name"]: task["image"] for group in groups for task in group["tasks"]}
    assert images_by_task_name == {
        "experiment-runner-0": "registry.example.com/arena:test",
        "policy-server-0": "registry.example.com/openpi:test",
        "experiment-runner-1": "registry.example.com/arena:test",
        "policy-server-1": "registry.example.com/cosmos:test",
        "experiment-runner-2": "registry.example.com/arena:test",
        "policy-server-2": "registry.example.com/openpi:test",
        "collect-experiment-outputs": "registry.example.com/arena:test",
    }
    # Replacing the image keeps the checkpoint derived from each Run's policy variant.
    pi0_second_server_command = _task_file(groups[2]["tasks"][1], "/tmp/entry.sh")["contents"]
    assert "--policy.dir=gs://openpi-assets-simeval/pi0_droid_jointpos" in pi0_second_server_command


def test_policy_servers_rejects_a_policy_without_a_server():
    """Fail a submission whose policy_servers entry names a policy that starts no server."""
    submission_cfg = ArenaExperimentSubmissionCfg(
        experiment_cfg=_zero_action_experiment_cfg(),
        osmo=WorkflowCfg(dry_run=True),
        policy_servers={"zero_action": PolicyServerSubmissionCfg(image="registry.example.com/unused:test")},
    )

    with pytest.raises(AssertionError, match=r"policies without a policy server: \['zero_action'\]"):
        submit_arena_experiment(submission_cfg)


def test_submission_resolves_shared_override_before_run_override(tmp_path):
    """Apply shared Run defaults before a direct Run override."""
    experiment_path = tmp_path / "shared_experiment.yaml"
    experiment_path.write_text(
        """shared:
  rollout_limit:
    num_steps: 1

runs:
  first:
    environment: {type: pick_and_place_maple_table}
    policy: {type: zero_action}

  second:
    environment: {type: pick_and_place_maple_table}
    policy: {type: zero_action}
""",
        encoding="utf-8",
    )

    submission_cfg = _compose_submission(
        [
            "experiment_cfg.shared.rollout_limit.num_steps=5",
            "experiment_cfg.runs.second.rollout_limit.num_steps=7",
        ],
        experiment_path,
    )

    assert submission_cfg.experiment_cfg.runs["first"].rollout_limit.num_steps == 5
    assert submission_cfg.experiment_cfg.runs["second"].rollout_limit.num_steps == 7


def test_embedded_openpi_experiment_composes_through_experiment_runner_loader(tmp_path):
    """Keep every single-Run OSMO handoff compatible with the Experiment Runner loader."""
    submission_cfg = _compose_submission()
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=submission_cfg.osmo,
        experiment_cfg=submission_cfg.experiment_cfg,
        task_cfg=submission_cfg.experiment_runner,
    )
    rendered_workflow = workflow.generate_workflow()
    for index, run_name in enumerate(submission_cfg.experiment_cfg.runs):
        experiment_path = tmp_path / f"effective_experiment_{index}.yaml"
        experiment_file = _task_file(_workflow_tasks(rendered_workflow, index)[0], REMOTE_EXPERIMENT_PATH)
        experiment_path.write_text(experiment_file["contents"], encoding="utf-8")

        experiment_cfg = load_arena_experiment_from_config_file(experiment_path, device="cuda:0")
        assert list(experiment_cfg.runs) == [run_name]
        run_cfg = experiment_cfg.runs[run_name]
        assert isinstance(run_cfg.policy, Pi0RemotePolicyCfg)
        assert run_cfg.policy.remote_host == Pi0ServerTask.host_token(f"policy-server-{index}")
        assert run_cfg.policy.remote_port == POLICY_SERVER_PORT
        assert run_cfg.policy.ping_timeout == Pi0RemotePolicyCfg.ping_timeout


def test_embedded_graph_environment_experiment_composes_through_experiment_runner_loader(tmp_path):
    """Embed graph-YAML environment Runs and keep the handoff loadable by the runner."""
    experiment_path = tmp_path / "graph_experiment.yaml"
    experiment_path.write_text(
        """runs:
  graph_run:
    environment:
      type: isaaclab_arena/tests/test_data/pick_and_place_maple_table_env_graph.yaml
      enable_cameras: true
    policy:
      type: isaaclab_arena_openpi.policy.pi0_remote_policy.Pi0RemotePolicy
    environment_builder:
      num_envs: 2
    rollout_limit:
      num_episodes: 3
""",
        encoding="utf-8",
    )
    submission_cfg = _compose_submission(
        ["experiment_cfg.runs.graph_run.environment_builder.num_envs=4"],
        experiment_path,
    )
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=submission_cfg.osmo,
        experiment_cfg=submission_cfg.experiment_cfg,
        task_cfg=submission_cfg.experiment_runner,
    )
    rendered_workflow = workflow.generate_workflow()
    experiment_runner_task = _workflow_tasks(rendered_workflow)[0]
    embedded_run = _embedded_experiment(experiment_runner_task)["runs"]["graph_run"]
    assert embedded_run["environment"] == {
        "type": "isaaclab_arena/tests/test_data/pick_and_place_maple_table_env_graph.yaml",
        "enable_cameras": True,
    }
    # The post-load Hydra override must land in the typed builder the runner executes with.
    assert embedded_run["environment_builder"]["num_envs"] == 4

    embedded_path = tmp_path / "embedded_experiment.yaml"
    embedded_path.write_text(_task_file(experiment_runner_task, REMOTE_EXPERIMENT_PATH)["contents"], encoding="utf-8")
    experiment_cfg = load_arena_experiment_from_config_file(embedded_path, device="cuda:0")
    run_cfg = experiment_cfg.runs["graph_run"]
    assert isinstance(run_cfg.environment, LegacyGraphEnvironmentCfg)
    assert (
        run_cfg.environment.env_spec_path == "isaaclab_arena/tests/test_data/pick_and_place_maple_table_env_graph.yaml"
    )
    assert run_cfg.environment.per_run_overrides == {"enable_cameras": True}
    assert run_cfg.environment_builder.num_envs == 4
    assert run_cfg.policy.remote_host == Pi0ServerTask.host_token("policy-server-0")


def test_submission_overrides_osmo_resources(monkeypatch):
    """Apply scheduler overrides after the derived workflow resource."""
    submitted_command = None
    submitted_resources = None

    def capture_submission(command, **kwargs):
        nonlocal submitted_command, submitted_resources
        assert kwargs["text"] is True
        submitted_command = command
        submitted_workflow = yaml.safe_load(Path(command[3]).read_text(encoding="utf-8"))
        submitted_resources = submitted_workflow["workflow"]["resources"]
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr("osmo.workflows.workflow.subprocess.run", capture_submission)

    return_code = _compose_and_submit([
        "osmo.pool=isaac-dev-l40-03",
        "osmo.platform=ovx-l40",
        "osmo.memory=120Gi",
    ])

    assert return_code == 0
    assert submitted_command is not None
    pool_flag_index = submitted_command.index("--pool")
    assert submitted_command[pool_flag_index + 1] == "isaac-dev-l40-03"
    assert submitted_resources["default"]["platform"] == "ovx-l40"
    assert submitted_resources["default"]["memory"] == "120Gi"
    assert submitted_resources["experiment-output"]["platform"] == "ovx-l40"
    assert submitted_resources["experiment-output"]["memory"] == "120Gi"
    assert submitted_resources["experiment-output"]["gpu"] == 0


def test_cli_without_experiment_cfg_requires_a_run_override():
    """Without an Experiment file, name the experiment_cfg.runs override that defines a Run."""
    with pytest.raises(AssertionError, match=r"experiment_cfg\.runs\.<name>\.environment\.type=<type>"):
        main(["--dry_run", "osmo.workflow_name=no-runs"])


def test_cli_dry_run_renders_command_line_runs_without_an_experiment_file(capsys):
    """Define a Run with experiment_cfg.runs overrides alone, as experiment_runner.py accepts runs.* overrides."""
    return_code = main([
        "--dry_run",
        "experiment_cfg.runs.smoke.environment.type=cube_goal_pose",
        "experiment_cfg.runs.smoke.policy.type=zero_action",
        "experiment_cfg.runs.smoke.rollout_limit.num_steps=20",
    ])

    assert return_code == 0
    workflow = _rendered_workflow(capsys.readouterr().out)
    assert [group["name"] for group in _workflow_groups(workflow)] == ["arena-run-0", "arena-experiment-output"]
    assert [task["name"] for task in _workflow_tasks(workflow)] == ["experiment-runner-0"]
    embedded_experiment = _embedded_experiment(_workflow_tasks(workflow)[0])
    assert list(embedded_experiment["runs"]) == ["smoke"]
    smoke_run = embedded_experiment["runs"]["smoke"]
    assert smoke_run["environment"]["type"] == "cube_goal_pose"
    assert smoke_run["policy"]["type"] == "zero_action"
    assert smoke_run["rollout_limit"]["num_steps"] == 20
    # Without a file, the Experiment is named after the submission time.
    assert embedded_experiment["name"].endswith("_experiment")


def test_cli_help_explains_paths_and_override_names(capsys):
    """Describe the Experiment path and typed override syntax."""
    with pytest.raises(SystemExit, match="0"):
        main(["--help"])
    help_text = capsys.readouterr().out
    normalized_help_text = " ".join(help_text.split())
    assert "--experiment_cfg PATH" in help_text
    assert "path to a typed Arena Experiment YAML configuration" in normalized_help_text
    assert "droid_pnp_srl_openpi_experiment.yaml" in help_text
    assert "typed defaults < Experiment YAML < CLI overrides" in help_text
    assert "osmo.workflow_name=my-evaluation" in help_text
    assert "experiment_cfg.runs.droid_pnp_srl_openpi_billiard_hall.rollout_limit.num_episodes=4" in help_text
    assert "experiment_cfg.runs.smoke.environment.type=cube_goal_pose" in help_text


def test_submission_rejects_legacy_json_experiment(tmp_path):
    """Limit OSMO submission to typed YAML that can be embedded for the remote runner."""
    experiment_path = tmp_path / "legacy.json"
    experiment_path.write_text("{}", encoding="utf-8")

    with pytest.raises(AssertionError, match="must be a YAML file"):
        build_arena_experiment_submission_cfg(experiment_path)


def test_cli_accepts_arbitrary_paths_and_trailing_overrides(tmp_path, capsys):
    """Submit an arbitrary Experiment path through the real CLI parser."""
    experiment_path = tmp_path / "my_experiment.yaml"
    experiment_path.write_text(
        """runs:
  openpi:
    environment:
      type: pick_and_place_maple_table
    policy:
      type: isaaclab_arena_openpi.policy.pi0_remote_policy.Pi0RemotePolicy
""",
        encoding="utf-8",
    )
    assert (
        main([
            "--experiment_cfg",
            str(experiment_path),
            "osmo.dry_run=true",
            "osmo.workflow_name=path-based-submission",
            "experiment_runner.image=registry.example.com/evaluator:cli",
        ])
        == 0
    )

    workflow = _rendered_workflow(capsys.readouterr().out)
    assert workflow["workflow"]["name"] == "path-based-submission"
    tasks = _workflow_tasks(workflow)
    assert [task["name"] for task in tasks] == ["experiment-runner-0", "policy-server-0"]
    assert tasks[0]["image"] == "registry.example.com/evaluator:cli"


def test_dry_run_flag_renders_workflow_without_submitting(tmp_path, capsys):
    """Render the workflow via the --dry_run flag instead of the osmo.dry_run override."""
    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(
        """runs:
  openpi:
    environment:
      type: pick_and_place_maple_table
    policy:
      type: isaaclab_arena_openpi.policy.pi0_remote_policy.Pi0RemotePolicy
""",
        encoding="utf-8",
    )

    assert main(["--experiment_cfg", str(experiment_path), "--dry_run"]) == 0
    rendered = capsys.readouterr().out
    assert "[dry-run] Rendered workflow YAML" in rendered
    assert _rendered_workflow(rendered)["workflow"]["name"] == WorkflowCfg().workflow_name


def test_submission_cfg_to_str_lists_every_override_section():
    """Render the submission sections whose leaves are the valid Hydra override keys."""
    submission_cfg = _compose_submission()

    values = yaml.safe_load(submission_cfg_to_str(submission_cfg))

    assert set(values) == {"osmo", "experiment_runner", "policy_servers", "policy_server_osmo", "experiment_cfg"}
    assert values["osmo"]["pool"] == WorkflowCfg().pool
    assert values["policy_server_osmo"]["pool"] is None
    assert values["experiment_runner"]["image"] == ExperimentRunnerTaskCfg().image
    assert values["policy_servers"] == {
        "cosmos_remote": {"image": CosmosServerTaskCfg().image},
        "dreamzero_remote": {"image": DreamZeroServerTaskCfg().image},
        "flux_remote": {"image": FluxServerTaskCfg().image},
        "gr00t_remote_closedloop": {"image": Gr00tServerTaskCfg().image},
        "pi0_remote": {"image": Pi0ServerTaskCfg().image},
    }
    assert OPENPI_RUN_NAME in values["experiment_cfg"]["runs"]


def test_list_overrides_flag_prints_config_without_submitting(capsys):
    """The --list_overrides flag composes and prints the config, then returns without submitting."""
    return_code = main([
        "--experiment_cfg",
        str(OPENPI_EXPERIMENT_CFG_PATH),
        "--list_overrides",
    ])

    assert return_code == 0
    values = yaml.safe_load(capsys.readouterr().out)
    assert set(values) == {"osmo", "experiment_runner", "policy_servers", "policy_server_osmo", "experiment_cfg"}
    assert OPENPI_RUN_NAME in values["experiment_cfg"]["runs"]


def test_experiment_path_is_relative_to_the_invocation_directory(tmp_path, monkeypatch):
    """Resolve a relative Experiment path from the caller's working directory."""
    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(OPENPI_EXPERIMENT_CFG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    submission_cfg = build_arena_experiment_submission_cfg("experiment.yaml")

    assert isinstance(submission_cfg.experiment_cfg, ArenaExperimentCfg)
    assert isinstance(submission_cfg.experiment_cfg.runs[OPENPI_RUN_NAME].policy, Pi0RemotePolicyCfg)


def test_policy_variant_override_derives_matching_pi0_server(capsys):
    """Derive each Run's pi0 server checkpoint from the effective client policy_variant."""
    return_code = _compose_and_submit([
        "osmo.dry_run=true",
        f"experiment_cfg.runs.{OPENPI_RUN_NAME}.policy.policy_variant=pi0",
    ])

    assert return_code == 0
    workflow = _rendered_workflow(capsys.readouterr().out)
    server_command = _task_file(_workflow_tasks(workflow)[1], "/tmp/entry.sh")["contents"]
    assert "--policy.config=pi0_droid_jointpos_polaris" in server_command
    assert "--policy.dir=gs://openpi-assets-simeval/pi0_droid_jointpos" in server_command
    served_policy = _embedded_experiment(_workflow_tasks(workflow)[0])["runs"][OPENPI_RUN_NAME]["policy"]
    assert served_policy["policy_variant"] == "pi0"


def test_pi0_server_cfg_rejects_mismatched_variant_and_config():
    """Reject a server config whose checkpoint fields do not match policy_variant."""
    with pytest.raises(AssertionError, match="policy_config.*serves variant 'pi05'.*policy_variant 'pi0'"):
        Pi0ServerTaskCfg(policy_variant="pi0")


def test_pi0_server_quotes_configurable_shell_values():
    """Keep configured checkpoint values within one shell argument."""
    task = Pi0ServerTask(
        Pi0ServerTaskCfg(
            policy_config="config with spaces",
            policy_dir="gs://bucket/checkpoint; false",
        ),
        task_name="policy-server",
    )

    command = task._get_run_script()

    assert "'--policy.config=config with spaces'" in command
    assert "'--policy.dir=gs://bucket/checkpoint; false'" in command


# The WorkflowSubmissionResult fields and timeout_s are public submission API.
# If the these tests break, ensure that any external clients are updated accordingly.
def test_submission_result_carries_workflow_id_and_overview_url(monkeypatch):
    """Parse the workflow ID and overview URL from ``osmo workflow submit`` and forward ``timeout_s``."""
    submit_kwargs = {}

    def fake_submit(command, **kwargs):
        assert command[:3] == ["osmo", "workflow", "submit"]
        submit_kwargs.update(kwargs)
        return SimpleNamespace(returncode=0, stdout=FAKE_OSMO_SUBMIT_STDOUT)

    monkeypatch.setattr("osmo.workflows.workflow.subprocess.run", fake_submit)

    submission_cfg = ArenaExperimentSubmissionCfg(experiment_cfg=_zero_action_experiment_cfg())
    result = submit_arena_experiment(submission_cfg, timeout_s=12.5)

    assert result.returncode == 0
    assert result.workflow_id == "arena-kpi-run-7"
    assert result.overview_url == "https://osmo.example.com/workflows/arena-kpi-run-7"
    assert submit_kwargs["timeout"] == 12.5


def test_submission_without_timeout_waits_indefinitely(monkeypatch):
    """Default ``timeout_s`` passes no timeout to ``osmo workflow submit``; unparsable output yields None fields."""
    submit_kwargs = {}

    def fake_submit(command, **kwargs):
        submit_kwargs.update(kwargs)
        return SimpleNamespace(returncode=1, stdout="error: not logged in\n")

    monkeypatch.setattr("osmo.workflows.workflow.subprocess.run", fake_submit)

    result = submit_arena_experiment(ArenaExperimentSubmissionCfg(experiment_cfg=_zero_action_experiment_cfg()))

    assert submit_kwargs["timeout"] is None
    assert result.returncode == 1
    assert result.workflow_id is None
    assert result.overview_url is None


# The propagation of subprocess.TimeoutExpired is public submission API.
def test_submission_timeout_propagates(monkeypatch):
    """A submit that exceeds ``timeout_s`` raises ``subprocess.TimeoutExpired`` and removes the temporary workflow."""
    captured_workflow_path = None

    def fake_submit(command, **kwargs):
        nonlocal captured_workflow_path
        captured_workflow_path = Path(command[3])
        raise subprocess.TimeoutExpired(cmd=command, timeout=kwargs["timeout"])

    monkeypatch.setattr("osmo.workflows.workflow.subprocess.run", fake_submit)

    with pytest.raises(subprocess.TimeoutExpired):
        submit_arena_experiment(
            ArenaExperimentSubmissionCfg(experiment_cfg=_zero_action_experiment_cfg()),
            timeout_s=0.1,
        )
    assert captured_workflow_path is not None
    assert not captured_workflow_path.exists()


# The launcher override keys (osmo.* and experiment_runner.*) are public submission API.
def test_submit_from_file_applies_launcher_overrides_on_dry_run(monkeypatch, capsys):
    """Submit an Experiment file with the launcher's override keys as a dry-run."""

    def fail_on_submit(command, **kwargs):
        raise AssertionError("A dry-run must not call osmo workflow submit")

    monkeypatch.setattr("osmo.workflows.workflow.subprocess.run", fail_on_submit)
    output_url = "swift://pdx.s8k.io/AUTH_team-isaac/arena_kpis/{{workflow_id}}"
    overrides = [
        "osmo.dry_run=true",
        "osmo.workflow_name=kpi-launcher",
        # Hydra's override grammar rejects unquoted braces, so a {{workflow_id}} URL must be quoted.
        f"osmo.output_url='{output_url}'",
        "experiment_runner.image=registry.example.com/arena:kpi",
    ]

    result = submit_arena_experiment_from_file(GETTING_STARTED_EXPERIMENT_CFG_PATH, overrides)

    assert result.returncode == 0
    assert result.workflow_id is None
    assert result.overview_url is None
    workflow = _rendered_workflow(capsys.readouterr().out)
    assert workflow["workflow"]["name"] == "kpi-launcher"
    assert all(task["image"] == "registry.example.com/arena:kpi" for task in _workflow_tasks(workflow))
    assert _workflow_groups(workflow)[-1]["tasks"][0]["outputs"] == [{"url": output_url}]


def test_dreamzero_dry_run_renders_a_server_workflow_and_a_tunnelled_experiment_runner(capsys):
    """Render the DreamZero server workflow first, then the Experiment Runner that tunnels to it."""
    return_code = main([
        "--experiment_cfg",
        str(DREAMZERO_EXPERIMENT_CFG_PATH),
        "--dry_run",
        "osmo.workflow_name=dreamzero-eval",
        "policy_server_osmo.memory=96Gi",
    ])

    assert return_code == 0
    server_workflow, experiment_workflow = _rendered_workflows(capsys.readouterr().out)

    assert server_workflow["workflow"]["name"] == "dreamzero-eval-server-0"
    # The H100 defaults of DreamZeroServerTask, with the memory override.
    assert server_workflow["workflow"]["resources"] == {
        "default": {"cpu": 11, "gpu": 1, "memory": "96Gi", "platform": "dgx-h100", "storage": "100Gi"}
    }
    assert server_workflow["workflow"]["timeout"] == {"exec_timeout": "1d", "queue_timeout": "2d"}
    assert server_workflow["workflow"]["labels"] == {"workstreams": "isaac_lab_arena"}
    (server_task,) = _workflow_tasks(server_workflow)
    assert server_task["name"] == "policy-server"
    assert server_task["lead"] is True
    assert server_task["image"] == DreamZeroServerTaskCfg().image
    assert "socket_test_optimized_AR.py" in _task_file(server_task, "/tmp/entry.sh")["contents"]

    assert experiment_workflow["workflow"]["name"] == "dreamzero-eval"
    assert [group["name"] for group in _workflow_groups(experiment_workflow)] == [
        "arena-run-0",
        "arena-experiment-output",
    ]
    # The server is in its own workflow, so the Run group holds only the Experiment Runner task.
    (experiment_runner_task,) = _workflow_tasks(experiment_workflow)
    assert experiment_runner_task["credentials"]["osmo-token"] == {"OSMO_LOGIN_YAML_B64": "login_yaml_b64"}
    run_script = _task_file(experiment_runner_task, "/tmp/entry.sh")["contents"]
    placeholder_server_workflow_id = "dry-run-server-workflow-id-0"
    assert f"osmo workflow port-forward {placeholder_server_workflow_id} policy-server --port 8000" in run_script
    assert f"osmo workflow cancel {placeholder_server_workflow_id} " in run_script
    served_policy = _embedded_experiment(experiment_runner_task)["runs"][DREAMZERO_RUN_NAME]["policy"]
    assert served_policy["remote_host"] == "localhost"
    assert served_policy["remote_port"] == POLICY_SERVER_PORT
    assert served_policy["initial_connect_wait_s"] == 3600


def test_dry_run_names_the_placeholder_server_workflow_id_after_the_run_index(capsys):
    """A Run name may hold characters that a workflow ID cannot, so the placeholder ID uses the Run index."""
    submission_cfg = ArenaExperimentSubmissionCfg(
        experiment_cfg=_local_and_dreamzero_experiment_cfg("dreamzero run"), osmo=WorkflowCfg(dry_run=True)
    )

    assert submit_arena_experiment(submission_cfg).returncode == 0

    _, experiment_workflow = _rendered_workflows(capsys.readouterr().out)
    (dreamzero_experiment_runner_task,) = _workflow_tasks(experiment_workflow, group_index=1)
    run_script = _task_file(dreamzero_experiment_runner_task, "/tmp/entry.sh")["contents"]
    assert "osmo workflow port-forward dry-run-server-workflow-id-1 policy-server --port 8000" in run_script


@pytest.mark.parametrize(
    ("dreamzero_run_name", "exec_timeout", "expected_error"),
    [
        pytest.param("dreamzero", "30m", "must exceed", id="short_exec_timeout"),
        pytest.param("dreamzero/first", "1d", "must be one safe path component", id="unsafe_run_name"),
    ],
)
def test_experiment_workflow_rejection_submits_no_server_workflow(
    monkeypatch, dreamzero_run_name, exec_timeout, expected_error
):
    """A setting that the Experiment workflow rejects stops the submission before any server workflow is queued."""
    submitted_commands = []

    def fake_submit(command, **kwargs):
        submitted_commands.append(command)
        return SimpleNamespace(returncode=0, stdout=_fake_osmo_submit_stdout(f"submitted-{len(submitted_commands)}"))

    _patch_osmo_workflow_submit(monkeypatch, fake_submit)
    submission_cfg = ArenaExperimentSubmissionCfg(
        experiment_cfg=_local_and_dreamzero_experiment_cfg(dreamzero_run_name),
        osmo=WorkflowCfg(exec_timeout=exec_timeout),
    )

    with pytest.raises(AssertionError, match=expected_error):
        submit_arena_experiment(submission_cfg)

    assert submitted_commands == []


def test_policy_server_overrides_and_experiment_settings_reach_each_server_workflow(monkeypatch):
    """Submit one server workflow per DreamZero Run before the Experiment workflow, and tunnel each Run to its own."""
    submitted_workflows = []

    def fake_submit(command, **kwargs):
        submitted_workflow = yaml.safe_load(Path(command[3]).read_text(encoding="utf-8"))
        submitted_workflows.append((command, submitted_workflow))
        return SimpleNamespace(returncode=0, stdout=_fake_osmo_submit_stdout(f"submitted-{len(submitted_workflows)}"))

    _patch_osmo_workflow_submit(monkeypatch, fake_submit)
    submission_cfg = ArenaExperimentSubmissionCfg(
        experiment_cfg=_dreamzero_experiment_cfg(),
        osmo=WorkflowCfg(
            workflow_name="dreamzero-eval", priority=WorkflowPriority.HIGH, exec_timeout="12h", labels=["team=a"]
        ),
        policy_servers={"dreamzero_remote": PolicyServerSubmissionCfg(image="registry.example.com/dz:1")},
        policy_server_osmo=PolicyServerWorkflowCfg(pool="my-h100-pool", cpus=8),
    )

    result = submit_arena_experiment(submission_cfg)

    assert result.workflow_id == "submitted-3"
    submitted_names = [workflow["workflow"]["name"] for _, workflow in submitted_workflows]
    assert submitted_names == ["dreamzero-eval-server-0", "dreamzero-eval-server-2", "dreamzero-eval"]
    for command, server_workflow in submitted_workflows[:2]:
        assert command[command.index("--pool") + 1] == "my-h100-pool"
        assert command[command.index("--priority") + 1] == "HIGH"
        assert server_workflow["workflow"]["resources"]["default"] == {
            "cpu": 8,
            "gpu": 1,
            "memory": "128Gi",
            "platform": "dgx-h100",
            "storage": "100Gi",
        }
        assert server_workflow["workflow"]["timeout"]["exec_timeout"] == "12h"
        assert server_workflow["workflow"]["labels"] == {"team": "a"}
        assert _workflow_tasks(server_workflow)[0]["image"] == "registry.example.com/dz:1"

    experiment_command, experiment_workflow = submitted_workflows[2]
    assert experiment_command[experiment_command.index("--pool") + 1] == WorkflowCfg().pool
    first_tasks, local_tasks, second_tasks = (group["tasks"] for group in _workflow_groups(experiment_workflow)[:3])
    assert "port-forward submitted-1 policy-server" in _task_file(first_tasks[0], "/tmp/entry.sh")["contents"]
    assert "port-forward submitted-2 policy-server" in _task_file(second_tasks[0], "/tmp/entry.sh")["contents"]
    # The local Run neither tunnels nor needs the OSMO login.
    assert [task["name"] for task in local_tasks] == ["experiment-runner-1"]
    assert "port-forward" not in _task_file(local_tasks[0], "/tmp/entry.sh")["contents"]
    assert local_tasks[0]["credentials"] == {}
    # A longer initial connect wait set by the Run is kept.
    second_policy = _embedded_experiment(second_tasks[0])["runs"]["dreamzero_second"]["policy"]
    assert second_policy["initial_connect_wait_s"] == 7200


@pytest.mark.parametrize("experiment_submit_fails_by", ["timeout", "returncode"])
def test_failed_experiment_submit_prints_the_server_workflow_cancel_commands(
    monkeypatch, capsys, experiment_submit_fails_by
):
    """When the Experiment submit fails or times out after its server workflows were created, list their cancels."""
    server_workflow_ids = iter(["server-wf-1", "server-wf-2"])

    def fake_submit(command, **kwargs):
        server_workflow_id = next(server_workflow_ids, None)
        if server_workflow_id is not None:
            return SimpleNamespace(returncode=0, stdout=_fake_osmo_submit_stdout(server_workflow_id))
        if experiment_submit_fails_by == "timeout":
            raise subprocess.TimeoutExpired(cmd=command, timeout=kwargs["timeout"])
        return SimpleNamespace(returncode=1, stdout="error: quota exceeded\n")

    _patch_osmo_workflow_submit(monkeypatch, fake_submit)
    submission_cfg = ArenaExperimentSubmissionCfg(experiment_cfg=_dreamzero_experiment_cfg())

    if experiment_submit_fails_by == "timeout":
        with pytest.raises(subprocess.TimeoutExpired):
            submit_arena_experiment(submission_cfg, timeout_s=1.0)
    else:
        assert submit_arena_experiment(submission_cfg, timeout_s=1.0).returncode == 1

    output = capsys.readouterr().out
    assert "osmo workflow cancel server-wf-1  # Run 'dreamzero_first'" in output
    assert "osmo workflow cancel server-wf-2  # Run 'dreamzero_second'" in output


def test_failed_server_submit_stops_before_the_experiment_workflow(monkeypatch, capsys):
    """A failed server workflow submit returns its result, submits nothing else, and lists the earlier server."""
    submit_results = iter([
        SimpleNamespace(returncode=0, stdout=_fake_osmo_submit_stdout("server-wf-1")),
        SimpleNamespace(returncode=2, stdout="error: unknown pool\n"),
    ])
    submitted_workflow_names = []

    def fake_submit(command, **kwargs):
        submitted_workflow_names.append(
            yaml.safe_load(Path(command[3]).read_text(encoding="utf-8"))["workflow"]["name"]
        )
        return next(submit_results)

    _patch_osmo_workflow_submit(monkeypatch, fake_submit)

    result = submit_arena_experiment(ArenaExperimentSubmissionCfg(experiment_cfg=_dreamzero_experiment_cfg()))

    assert result.returncode == 2
    assert submitted_workflow_names == ["arena-workflow-server-0", "arena-workflow-server-2"]
    output = capsys.readouterr().out
    assert "osmo workflow cancel server-wf-1  # Run 'dreamzero_first'" in output
    assert "dreamzero_second'" not in output


def test_successful_submission_prints_no_cancel_commands(monkeypatch, capsys):
    """Leave the server workflows to the Experiment Runner tasks, which cancel them, once everything is submitted."""
    _patch_osmo_workflow_submit(
        monkeypatch,
        lambda command, **kwargs: SimpleNamespace(returncode=0, stdout=_fake_osmo_submit_stdout("submitted-1")),
    )

    result = submit_arena_experiment(ArenaExperimentSubmissionCfg(experiment_cfg=_dreamzero_experiment_cfg()))

    assert result.returncode == 0
    assert "osmo workflow cancel" not in capsys.readouterr().out


def test_experiment_workflow_requires_a_tunnel_for_a_server_in_its_own_workflow():
    """A Run whose server runs in its own workflow cannot render without that workflow's tunnel."""
    workflow = ArenaExperimentWorkflow(workflow_cfg=WorkflowCfg(), experiment_cfg=_dreamzero_experiment_cfg())

    with pytest.raises(AssertionError, match="Run 'dreamzero_first' needs its DreamZeroServerTask in a separate"):
        workflow.generate_workflow()


def test_robolab_benchmark_experiment_has_a_pi0_and_a_gr00t_run_per_task(tmp_path):
    """The robolab submit script builds one Experiment whose Runs compose as typed Runs."""
    from isaaclab_arena_environments.robolab.run_benchmark.submit_osmo_workflows import (
        GR00T_POLICY_CONFIG_YAML_PATH,
        build_robolab_experiment,
        get_robolab_task_paths,
    )

    (task_path,) = get_robolab_task_paths(1)
    experiment_path = tmp_path / "robolab_experiment.yaml"
    experiment_path.write_text(
        yaml.safe_dump(
            build_robolab_experiment([task_path], num_episodes=2, experiment_name="robolab-test"), sort_keys=False
        ),
        encoding="utf-8",
    )

    experiment_cfg = build_arena_experiment_submission_cfg(experiment_path).experiment_cfg

    assert experiment_cfg.name == "robolab-test"
    assert list(experiment_cfg.runs) == [f"{task_path.stem}_pi0", f"{task_path.stem}_gr00t"]
    pi0_run, gr00t_run = experiment_cfg.runs.values()
    assert isinstance(pi0_run.policy, Pi0RemotePolicyCfg)
    assert isinstance(gr00t_run.policy, Gr00tRemoteClosedloopPolicyCfg)
    assert gr00t_run.policy.policy_config_yaml_path == GR00T_POLICY_CONFIG_YAML_PATH
    assert [run.environment_builder.num_envs for run in (pi0_run, gr00t_run)] == [10, 6]
    for run in (pi0_run, gr00t_run):
        assert run.environment.env_spec_path == f"isaaclab_arena_environments/robolab/tasks/{task_path.name}"
        assert run.environment.per_run_overrides == {"enable_cameras": True}
        assert run.rollout_limit.num_episodes == 2
        assert run.variations["light"]["hdr_image"] == {
            "enabled": True,
            "sampler_cfg": {"choices": ["home_office_robolab"]},
        }
        assert run.variations["droid_abs_joint_pos"]["camera_extrinsics_wrist_camera"]["enabled"] is True


def test_co_scheduled_servers_render_one_workflow_without_tunnels(capsys):
    """pi0 and Cosmos servers stay in their Run groups, so a dry-run renders one workflow and no tunnel."""
    assert main(["--experiment_cfg", str(ROBOLAB_PI0_AND_COSMOS_EXPERIMENT_CFG_PATH), "--dry_run"]) == 0

    output = capsys.readouterr().out
    assert output.count(DRY_RUN_OUTPUT_MARKER) == 1
    assert "port-forward" not in output
    assert "osmo-token" not in output
    run_groups = _workflow_groups(_rendered_workflow(output))[:-1]
    assert [[task["name"] for task in group["tasks"]] for group in run_groups] == [
        [f"experiment-runner-{run_index}", f"policy-server-{run_index}"] for run_index in range(4)
    ]


def test_pi0_server_batch_sizes_follow_the_client():
    """The client's batch_sizes become the server's --batch-sizes; the server keeps its default when none are set."""
    task_cfg = Pi0ServerTask.task_cfg_for_policy(Pi0RemotePolicyCfg(batch_sizes=[8, 16]))
    assert task_cfg.batch_sizes == [8, 16]
    task = Pi0ServerTask(task_cfg, lead=False, task_name="policy-server-0")
    server_command = _task_file(task.create_task_dict(), "/tmp/entry.sh")["contents"]
    assert "python arena_server/serve_batched_policy.py --batch-sizes 8 16 --port=" in server_command

    default_task_cfg = Pi0ServerTask.task_cfg_for_policy(Pi0RemotePolicyCfg())
    assert default_task_cfg.batch_sizes is None, "no client batch_sizes leaves the server default"
    task = Pi0ServerTask(default_task_cfg, lead=False, task_name="policy-server-0")
    server_command = _task_file(task.create_task_dict(), "/tmp/entry.sh")["contents"]
    assert "python arena_server/serve_batched_policy.py --port=" in server_command
    assert "--batch-sizes" not in server_command


def test_pi0_server_for_a_client_that_does_not_batch_compiles_only_shape_one():
    """A client without batch_chunk_fetches sends single observations, so its server compiles shape 1 whatever batch_sizes says."""
    task_cfg = Pi0ServerTask.task_cfg_for_policy(Pi0RemotePolicyCfg(batch_chunk_fetches=False, batch_sizes=[8]))
    assert task_cfg.batch_sizes == [1]
    task = Pi0ServerTask(task_cfg, lead=False, task_name="policy-server-0")
    server_command = _task_file(task.create_task_dict(), "/tmp/entry.sh")["contents"]
    assert "python arena_server/serve_batched_policy.py --batch-sizes 1 --port=" in server_command
