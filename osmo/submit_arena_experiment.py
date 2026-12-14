# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Submit typed Arena Experiments as OSMO workflows."""

from __future__ import annotations

import argparse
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
from osmo.workflows.arena_experiment_workflow import ArenaExperimentWorkflow
from osmo.workflows.server_task_registry import ServerTaskRegistry
from osmo.workflows.workflow import WorkflowCfg, WorkflowSubmissionResult

SUBMISSION_CONFIG_NAME = "osmo_arena_experiment_submission"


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


def submit_arena_experiment(
    submission_cfg: ArenaExperimentSubmissionCfg,
    timeout_s: float | None = None,
) -> WorkflowSubmissionResult:
    """Build and submit the OSMO workflow described by ``submission_cfg``.

    Args:
        submission_cfg: Composed Experiment and OSMO configuration.
        timeout_s: Wall-clock limit in seconds for ``osmo workflow submit``; None waits indefinitely.
            When exceeded, the ``subprocess.TimeoutExpired`` from the call propagates.

    Returns:
        The submission outcome: process status, plus the OSMO workflow ID and overview URL when parsed.
    """
    workflow = ArenaExperimentWorkflow(
        workflow_cfg=submission_cfg.osmo,
        experiment_cfg=submission_cfg.experiment_cfg,
        task_cfg=submission_cfg.experiment_runner,
        policy_servers=submission_cfg.policy_servers,
    )
    return workflow.submit_workflow(timeout_s=timeout_s)


def submit_arena_experiment_from_file(
    experiment_cfg_path: str | Path,
    overrides: list[str] | None = None,
    timeout_s: float | None = None,
) -> WorkflowSubmissionResult:
    """Load an Experiment file, apply submission overrides, and submit it to OSMO.

    Args:
        experiment_cfg_path: Arena Experiment configuration file.
        overrides: Hydra field overrides rooted at the composed submission, for example
            ``osmo.workflow_name=my-run``, ``experiment_runner.image=<image>`` or
            ``policy_servers.pi0_remote.image=<image>``.
        timeout_s: Wall-clock limit in seconds for ``osmo workflow submit``; None waits indefinitely.
            When exceeded, the ``subprocess.TimeoutExpired`` from the call propagates.

    Returns:
        The submission outcome: process status, plus the OSMO workflow ID and overview URL when parsed.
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
        defines_a_run = any(override.lstrip("+~").startswith(("runs.", "runs=")) for override in experiment_overrides)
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
        help="render the workflow YAML and print it instead of submitting to OSMO",
    )
    parser.add_argument(
        "--list_overrides",
        action="store_true",
        help="print the composed submission configuration and exit; every leaf is a valid Hydra KEY=VALUE override",
    )
    parser.allow_abbrev = False
    return parser


def main(cli_args: list[str] | None = None) -> int:
    """Load the Experiment, apply overrides, and submit its OSMO workflow."""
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
