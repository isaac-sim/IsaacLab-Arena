# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Submit typed Arena Experiments as OSMO workflows."""

from __future__ import annotations

import argparse
import subprocess
import sys
import yaml
from dataclasses import dataclass, field
from pathlib import Path

from hydra import compose, initialize
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

from isaaclab_arena.evaluation.arena_experiment import ArenaExperimentCfg
from isaaclab_arena.evaluation.arena_experiment_config_loader import build_arena_experiment_cfg
from isaaclab_arena.hydra.typed_experiment_serializer import serialize_arena_experiment_to_yaml
from isaaclab_arena.hydra.untyped_experiment import read_untyped_experiment
from isaaclab_arena.utils.hydra_overrides import assert_hydra_overrides
from osmo.tasks.experiment_runner_task import ExperimentRunnerTaskCfg
from osmo.tasks.policy_server_task import PolicyServerSubmissionCfg
from osmo.tasks.policy_server_tunnel import PolicyServerTunnel
from osmo.workflows.arena_experiment_workflow import ArenaExperimentWorkflow
from osmo.workflows.policy_server_workflow import (
    PolicyServerWorkflow,
    PolicyServerWorkflowCfg,
    create_policy_server_workflows,
)
from osmo.workflows.server_task_registry import ServerTaskRegistry
from osmo.workflows.workflow import WorkflowCfg, WorkflowSubmissionResult

SUBMISSION_CONFIG_NAME = "osmo_arena_experiment_submission"
# Before the server workflows are submitted, and on a dry-run, which submits nothing, each tunnel points at this
# placeholder followed by the Run index. Unlike a Run name, the index is always a valid workflow ID.
PLACEHOLDER_POLICY_SERVER_WORKFLOW_ID_PREFIX = "dry-run-server-workflow-id"


def _default_policy_servers() -> dict[str, PolicyServerSubmissionCfg]:
    """Return the default settings of every policy server, keyed by the name of the client policy it serves."""
    return {
        policy_name: PolicyServerSubmissionCfg(image=server_type.task_cfg_type().image)
        for policy_name, server_type in ServerTaskRegistry().get_server_types_by_policy_name().items()
    }


@dataclass
class ArenaExperimentSubmissionCfg:
    """Combine an Experiment Definition with its OSMO execution settings."""

    experiment_cfg: ArenaExperimentCfg
    """Evaluation semantics executed by ``experiment_runner.py``."""

    osmo: WorkflowCfg = field(default_factory=WorkflowCfg)
    """OSMO scheduling, resource, and timeout configuration."""

    experiment_runner: ExperimentRunnerTaskCfg = field(default_factory=ExperimentRunnerTaskCfg)
    """Configuration for the task that executes ``experiment_runner.py``."""

    policy_servers: dict[str, PolicyServerSubmissionCfg] = field(default_factory=_default_policy_servers)
    """Settings for the policy servers that Runs of a client policy start, keyed by the policy name."""

    policy_server_osmo: PolicyServerWorkflowCfg = field(default_factory=PolicyServerWorkflowCfg)
    """Pool and resource overrides for policy servers that run in their own OSMO workflow, such as DreamZero's."""


def submit_arena_experiment(
    submission_cfg: ArenaExperimentSubmissionCfg,
    timeout_s: float | None = None,
) -> WorkflowSubmissionResult:
    """Build and submit the OSMO workflows described by ``submission_cfg``.

    First submits one server workflow for each Run whose policy server runs in its own workflow, such as DreamZero's,
    then the Experiment workflow, whose Experiment Runner tasks tunnel to those servers. The Experiment workflow is
    rendered once before any submission, so a setting it rejects leaves no server workflow queued. When a later
    submission fails or times out, prints the command that cancels each server workflow already submitted.

    Args:
        submission_cfg: Composed Experiment and OSMO configuration.
        timeout_s: Wall-clock limit in seconds for each ``osmo workflow submit``; None waits indefinitely.
            When exceeded, the ``subprocess.TimeoutExpired`` from the call propagates.

    Returns:
        The Experiment workflow's submission outcome: process status, plus the OSMO workflow ID and overview URL
        when parsed. When a server workflow submission fails, its outcome instead.
    """
    policy_server_workflows_by_run_name = create_policy_server_workflows(
        submission_cfg.experiment_cfg,
        submission_cfg.osmo,
        submission_cfg.policy_server_osmo,
        submission_cfg.policy_servers,
    )
    placeholder_policy_server_tunnels_by_run_name = _create_placeholder_policy_server_tunnels(
        submission_cfg.experiment_cfg, policy_server_workflows_by_run_name
    )
    # Fails before any submission on a setting the Experiment workflow rejects, such as a short osmo.exec_timeout.
    _create_experiment_workflow(submission_cfg, placeholder_policy_server_tunnels_by_run_name).render_yaml()

    policy_server_tunnels_by_run_name: dict[str, PolicyServerTunnel] = {}
    experiment_workflow_submitted = False
    try:
        for run_name, policy_server_workflow in policy_server_workflows_by_run_name.items():
            policy_server_result = _submit_policy_server_workflow(policy_server_workflow, timeout_s)
            if policy_server_result.returncode != 0:
                return policy_server_result
            if submission_cfg.osmo.dry_run:
                policy_server_tunnels_by_run_name[run_name] = placeholder_policy_server_tunnels_by_run_name[run_name]
            else:
                policy_server_tunnels_by_run_name[run_name] = PolicyServerTunnel(
                    server_workflow_id=_submitted_policy_server_workflow_id(
                        run_name, policy_server_workflow, policy_server_result
                    ),
                    server_task_name=policy_server_workflow.server_task.task_name,
                )
        experiment_workflow = _create_experiment_workflow(submission_cfg, policy_server_tunnels_by_run_name)
        experiment_result = experiment_workflow.submit_workflow(timeout_s=timeout_s)
        experiment_workflow_submitted = experiment_result.returncode == 0
        return experiment_result
    finally:
        if not experiment_workflow_submitted and not submission_cfg.osmo.dry_run:
            _print_policy_server_cancel_commands(policy_server_tunnels_by_run_name)


def _create_experiment_workflow(
    submission_cfg: ArenaExperimentSubmissionCfg, policy_server_tunnels_by_run_name: dict[str, PolicyServerTunnel]
) -> ArenaExperimentWorkflow:
    """Create the Experiment workflow whose Runs tunnel to the given policy server workflows."""
    return ArenaExperimentWorkflow(
        workflow_cfg=submission_cfg.osmo,
        experiment_cfg=submission_cfg.experiment_cfg,
        task_cfg=submission_cfg.experiment_runner,
        policy_servers=submission_cfg.policy_servers,
        policy_server_tunnels_by_run_name=policy_server_tunnels_by_run_name,
    )


def _create_placeholder_policy_server_tunnels(
    experiment_cfg: ArenaExperimentCfg, policy_server_workflows_by_run_name: dict[str, PolicyServerWorkflow]
) -> dict[str, PolicyServerTunnel]:
    """Return a tunnel to a placeholder workflow ID for each Run with a server workflow, by Run name."""
    placeholder_policy_server_tunnels_by_run_name: dict[str, PolicyServerTunnel] = {}
    for run_index, run_name in enumerate(experiment_cfg.runs):
        policy_server_workflow = policy_server_workflows_by_run_name.get(run_name)
        if policy_server_workflow is None:
            continue
        placeholder_policy_server_tunnels_by_run_name[run_name] = PolicyServerTunnel(
            server_workflow_id=f"{PLACEHOLDER_POLICY_SERVER_WORKFLOW_ID_PREFIX}-{run_index}",
            server_task_name=policy_server_workflow.server_task.task_name,
        )
    return placeholder_policy_server_tunnels_by_run_name


def _submit_policy_server_workflow(
    policy_server_workflow: PolicyServerWorkflow, timeout_s: float | None
) -> WorkflowSubmissionResult:
    """Submit one policy server workflow, and on a timeout name the workflow that may exist anyway."""
    try:
        return policy_server_workflow.submit_workflow(timeout_s=timeout_s)
    except subprocess.TimeoutExpired:
        print(
            f"Submitting policy server workflow '{policy_server_workflow.workflow_cfg.workflow_name}' timed out. It may"
            " have been submitted anyway; check `osmo workflow list` and cancel it."
        )
        raise


def _submitted_policy_server_workflow_id(
    run_name: str, policy_server_workflow: PolicyServerWorkflow, policy_server_result: WorkflowSubmissionResult
) -> str:
    """Return the ID of a server workflow that was submitted to OSMO."""
    assert policy_server_result.workflow_id, (
        f"Could not parse the ID of policy server workflow '{policy_server_workflow.workflow_cfg.workflow_name}' from"
        " the submit output. It may have been submitted anyway; check `osmo workflow list` and cancel it."
    )
    print(f"Policy server workflow of Run '{run_name}': {policy_server_result.workflow_id}")
    return policy_server_result.workflow_id


def _print_policy_server_cancel_commands(policy_server_tunnels_by_run_name: dict[str, PolicyServerTunnel]) -> None:
    """Print the command that cancels each submitted server workflow, which no Experiment Runner will cancel."""
    if not policy_server_tunnels_by_run_name:
        return
    print(
        "The Experiment workflow was not submitted, or its submission timed out. Cancel the policy server workflows"
        " submitted for it:"
    )
    for run_name, policy_server_tunnel in policy_server_tunnels_by_run_name.items():
        print(f"  osmo workflow cancel {policy_server_tunnel.server_workflow_id}  # Run '{run_name}'")


def submit_arena_experiment_from_file(
    experiment_cfg_path: str | Path,
    overrides: list[str] | None = None,
    timeout_s: float | None = None,
) -> WorkflowSubmissionResult:
    """Load an Experiment file, apply submission overrides, and submit its OSMO workflows.

    Args:
        experiment_cfg_path: Arena Experiment configuration file.
        overrides: Hydra field overrides rooted at the composed submission, for example
            ``osmo.workflow_name=my-run``, ``experiment_runner.image=<image>`` or
            ``policy_servers.pi0_remote.image=<image>``.
        timeout_s: Wall-clock limit in seconds for each ``osmo workflow submit``; None waits indefinitely.
            When exceeded, the ``subprocess.TimeoutExpired`` from the call propagates.

    Returns:
        The Experiment workflow's submission outcome: process status, plus the OSMO workflow ID and overview URL
        when parsed. When a server workflow submission fails, its outcome instead.
    """
    submission_cfg = build_arena_experiment_submission_cfg(experiment_cfg_path, overrides)
    return submit_arena_experiment(submission_cfg, timeout_s=timeout_s)


def build_arena_experiment_submission_cfg(
    experiment_cfg_path: str | Path | None,
    overrides: list[str] | None = None,
) -> ArenaExperimentSubmissionCfg:
    """Load an Experiment and apply typed submission overrides.

    Args:
        experiment_cfg_path: Arena Experiment configuration file, or None to define the Runs with
            ``experiment_cfg.runs.<name>.*`` overrides alone.
        overrides: Hydra field overrides rooted at the composed submission.

    Returns:
        The fully composed typed submission configuration.
    """
    experiment_overrides, submission_overrides = _split_experiment_overrides(overrides or [])
    if experiment_cfg_path is None:
        # Checked here so the example names the experiment_cfg. prefix that submission overrides need.
        defines_a_run = any(override.lstrip("+~").startswith("runs.") for override in experiment_overrides)
        assert defines_a_run, (
            "Without --experiment_cfg, the overrides must define at least one Run, for example"
            " experiment_cfg.runs.<name>.environment.type=<type>"
        )
    else:
        experiment_cfg_path = Path(experiment_cfg_path).expanduser()
    untyped_experiment = read_untyped_experiment(experiment_cfg_path, experiment_overrides)
    experiment_cfg = build_arena_experiment_cfg(untyped_experiment, device="cuda:0")
    base_submission = ArenaExperimentSubmissionCfg(experiment_cfg=experiment_cfg)

    # The loader already applied the experiment_cfg.* overrides. Register the loaded Experiment as the root so
    # the remaining osmo.* and experiment_runner.* overrides compose next to it.
    ConfigStore.instance().store(name=SUBMISSION_CONFIG_NAME, node=base_submission)
    with initialize(version_base=None, config_path=None):
        composed = compose(config_name=SUBMISSION_CONFIG_NAME, overrides=submission_overrides)
    submission_cfg = OmegaConf.to_object(composed)
    assert isinstance(submission_cfg, ArenaExperimentSubmissionCfg)
    return submission_cfg


def _split_experiment_overrides(overrides: list[str]) -> tuple[list[str], list[str]]:
    """Separate overrides for the Experiment from overrides for the OSMO submission.

    Args:
        overrides: Hydra overrides rooted at the submission.

    Returns:
        Overrides under ``experiment_cfg`` with that prefix removed and any leading ``+``, ``++`` or ``~``
        kept, followed by all remaining overrides. Order is preserved within each group.
    """
    experiment_prefix = "experiment_cfg."
    experiment_overrides: list[str] = []
    submission_overrides: list[str] = []
    for override in overrides:
        # Only a leading +, ++ or ~ can come before the prefix, so its first occurrence is the one to remove.
        if override.lstrip("+~").startswith(experiment_prefix):
            experiment_overrides.append(override.replace(experiment_prefix, "", 1))
        else:
            submission_overrides.append(override)
    return experiment_overrides, submission_overrides


def submission_cfg_to_str(submission_cfg: ArenaExperimentSubmissionCfg) -> str:
    """Render the composed submission as YAML; every leaf is a valid Hydra KEY=VALUE override."""
    # osmo / experiment_runner are plain dataclasses; OmegaConf dumps them directly.
    # experiment_cfg is polymorphic (policy.type, environment.type, …), so it needs the
    # Experiment serializer to emit the same YAML shape Hydra overrides expect.
    submission_values = {
        "osmo": OmegaConf.to_container(OmegaConf.structured(submission_cfg.osmo), resolve=True, enum_to_str=True),
        "experiment_runner": OmegaConf.to_container(
            OmegaConf.structured(submission_cfg.experiment_runner), resolve=True, enum_to_str=True
        ),
        "policy_servers": OmegaConf.to_container(OmegaConf.structured(submission_cfg.policy_servers), resolve=True),
        "policy_server_osmo": OmegaConf.to_container(
            OmegaConf.structured(submission_cfg.policy_server_osmo), resolve=True, enum_to_str=True
        ),
        "experiment_cfg": yaml.safe_load(serialize_arena_experiment_to_yaml(submission_cfg.experiment_cfg)),
    }
    return yaml.safe_dump(submission_values, sort_keys=False)


def _create_argument_parser() -> argparse.ArgumentParser:
    """Create the path-first submission command-line parser."""
    parser = argparse.ArgumentParser(
        usage="%(prog)s [-h] [--experiment_cfg PATH] [--dry_run] [--list_overrides] [OVERRIDE ...]",
        description="Submit a typed Arena Experiment as an OSMO workflow.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=r"""
Example:

  python -m osmo.submit_arena_experiment \
    --experiment_cfg isaaclab_arena_environments/experiment_configs/droid_pnp_srl_openpi_experiment.yaml \
    osmo.workflow_name=my-evaluation \
    experiment_cfg.runs.droid_pnp_srl_openpi_billiard_hall.rollout_limit.num_episodes=4

Without --experiment_cfg, the overrides define the Runs:

  python -m osmo.submit_arena_experiment \
    experiment_cfg.runs.smoke.environment.type=cube_goal_pose \
    experiment_cfg.runs.smoke.policy.type=zero_action \
    experiment_cfg.runs.smoke.rollout_limit.num_steps=20

Container images:

  experiment_runner.image=<image>                 Experiment Runner and output collector tasks
  policy_servers.<policy name>.image=<image>      policy servers of that client policy, e.g. pi0_remote
  --list_overrides prints the default images.

Hydra override precedence:

  typed defaults < Experiment YAML < CLI overrides
""",
    )
    parser.add_argument(
        "--experiment_cfg",
        dest="experiment_cfg_path",
        type=Path,
        metavar="PATH",
        help=(
            "path to a typed Arena Experiment YAML configuration; without it, experiment_cfg.runs.<name>.*"
            " overrides define the Runs"
        ),
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="render each workflow YAML and print it instead of submitting to OSMO",
    )
    parser.add_argument(
        "--list_overrides",
        action="store_true",
        help="print the composed submission configuration and exit; every leaf is a valid Hydra KEY=VALUE override",
    )
    parser.allow_abbrev = False
    return parser


def main(cli_args: list[str] | None = None) -> int:
    """Load the Experiment, apply overrides, and submit its OSMO workflows."""
    parser = _create_argument_parser()
    args, overrides = parser.parse_known_args(cli_args)
    assert_hydra_overrides(overrides, parser)
    if args.dry_run:
        overrides = [*overrides, "osmo.dry_run=true"]
    submission_cfg = build_arena_experiment_submission_cfg(
        experiment_cfg_path=args.experiment_cfg_path,
        overrides=overrides,
    )
    if args.list_overrides:
        print(submission_cfg_to_str(submission_cfg))
        return 0
    return submit_arena_experiment(submission_cfg).returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
