# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import argparse
from dataclasses import dataclass
from pathlib import Path

from isaaclab.app import AppLauncher

from isaaclab_arena.utils.hydra_overrides import find_non_hydra_overrides

_DEFAULT_EXPERIMENT_OUTPUT_BASE_DIRECTORY = "outputs"


def _environment_builder_field_hint(field_assignment: str) -> str:
    """Return the hint that names the overrides setting an ``environment_builder`` field for every Run or one Run.

    A Run's own value beats a shared one, so the hint also names the override for one Run.

    Args:
        field_assignment: The field and its value, such as ``"num_envs=<count>"``.
    """
    return (
        f"set shared.environment_builder.{field_assignment} for every Run that does not set it, or"
        f" runs.<name>.environment_builder.{field_assignment}"
    )


@dataclass(frozen=True)
class _RemovedFlag:
    """A flag that the Experiment Runner rejects, with the text that names its replacement."""

    takes_value: bool
    """Whether the flag takes a value, as in ``--num_envs 8``."""

    replacement: str
    """Text that names the override or feature that replaces the flag."""


_REMOVED_FLAGS: dict[str, _RemovedFlag] = {
    "--num_envs": _RemovedFlag(takes_value=True, replacement=_environment_builder_field_hint("num_envs=<count>")),
    "--env_spacing": _RemovedFlag(
        takes_value=True, replacement=_environment_builder_field_hint("env_spacing=<meters>")
    ),
    "--seed": _RemovedFlag(takes_value=True, replacement=_environment_builder_field_hint("seed=<seed>")),
    "--placement_seed": _RemovedFlag(
        takes_value=True, replacement=_environment_builder_field_hint("placement_seed=<seed>")
    ),
    "--no_solve_relations": _RemovedFlag(
        takes_value=False, replacement=_environment_builder_field_hint("solve_relations=false")
    ),
    "--resolve_on_reset": _RemovedFlag(
        takes_value=False, replacement=_environment_builder_field_hint("resolve_on_reset=true")
    ),
    "--no-resolve_on_reset": _RemovedFlag(
        takes_value=False, replacement=_environment_builder_field_hint("resolve_on_reset=false")
    ),
    "--disable_fabric": _RemovedFlag(
        takes_value=False, replacement=_environment_builder_field_hint("disable_fabric=true")
    ),
    "--mimic": _RemovedFlag(takes_value=False, replacement=_environment_builder_field_hint("mimic=true")),
    "--presets": _RemovedFlag(takes_value=True, replacement=_environment_builder_field_hint("presets=<physx|newton>")),
    "--camera_renderer": _RemovedFlag(
        takes_value=True, replacement=_environment_builder_field_hint("camera_renderer=<isaac_rtx|newton_warp>")
    ),
    "--language_instruction": _RemovedFlag(
        takes_value=True, replacement=_environment_builder_field_hint("language_instruction=<instruction>")
    ),
    "--policy_type": _RemovedFlag(
        takes_value=True, replacement="set runs.<name>.policy.type=<registered policy name or policy class path>"
    ),
    "--num_steps": _RemovedFlag(takes_value=True, replacement="set runs.<name>.rollout_limit.num_steps=<steps>"),
    "--num_episodes": _RemovedFlag(
        takes_value=True, replacement="set runs.<name>.rollout_limit.num_episodes=<episodes>"
    ),
    "--env_spec": _RemovedFlag(
        takes_value=True,
        replacement=(
            "set runs.<name>.environment.type=<path>.yaml, and runs.<name>.environment.<flag>=<value> for each"
            " override flag that the YAML declares"
        ),
    ),
    "--distributed": _RemovedFlag(
        takes_value=False,
        replacement=(
            "not supported. Evaluate more environments in one process with environment_builder.num_envs, or run"
            " the Runs in parallel on OSMO"
        ),
    ),
    "--external_environment_class_path": _RemovedFlag(
        takes_value=True,
        replacement=(
            "register the environment with an Arena plugin (an isaaclab_arena.plugins entry point), then set"
            " runs.<name>.environment.type=<environment name>"
        ),
    ),
}
"""Flags of policy_runner.py that the Experiment Runner rejects, and the removed ``--external_environment_class_path``,
each with whether it takes a value and the text that names its replacement."""


def add_experiment_runner_arguments(parser: argparse.ArgumentParser) -> None:
    """Add Experiment Runner specific arguments to the parser."""
    parser.add_argument(
        "--enable_cameras",
        action="store_true",
        default=False,
        help=(
            "Start Isaac Sim with camera rendering. This adds no cameras to a Run: set"
            " runs.<name>.environment.enable_cameras=true for that. Camera rendering starts without this flag when"
            " a Run sets environment.enable_cameras or a video is recorded, so it is only needed for a Run whose"
            " environment enables cameras by default."
        ),
    )
    parser.add_argument(
        "--list_variations",
        action="store_true",
        default=False,
        help=(
            "Print the variations of each Run's environment and exit without a rollout. Each Run still needs an"
            " environment.type and a policy.type. Set a listed variation with"
            " runs.<name>.variations.<path>=<value>."
        ),
    )
    parser.add_argument(
        "--experiment_config",
        type=str,
        default=None,
        help=(
            "Path to a typed YAML Experiment. Use shared.<path>=<value> to change a default for every Run, or "
            "runs.<name>.<path>=<value> to set a value in one Run; overrides cannot add a Run to the file. "
            "Without this option, the overrides start from an empty Experiment."
        ),
    )
    parser.add_argument(
        "--record_viewport_video",
        action="store_true",
        default=False,
        help=(
            "Record a viewport mp4 for each rebuild of each Run from a visualizer. Without --viz, a headless Kit"
            " visualizer is added; --viz none is not supported."
        ),
    )
    parser.add_argument(
        "--record_camera_video",
        action="store_true",
        default=False,
        help=(
            "Record one mp4 per (env, RGB camera, episode) from obs['camera_obs'] for each Run. Every Run must set"
            " environment.enable_cameras, which adds the cameras."
        ),
    )
    # Keep existing Experiment Runner commands backward compatible:
    # --output_base_dir <base> writes to <base>/<timestamp>.
    # OSMO workflow tasks use --experiment_output_directory <path> because each task
    # must write directly to the exact {{output}} directory allocated by OSMO.
    # TODO(cvolk): Replace these two path options with one path and an explicit
    # timestamped-or-exact mode after existing --output_base_dir callers migrate.
    output_directory_group = parser.add_mutually_exclusive_group()
    output_directory_group.add_argument(
        "--output_base_dir",
        type=str,
        default=_DEFAULT_EXPERIMENT_OUTPUT_BASE_DIRECTORY,
        help=(
            "Base directory for evaluation outputs (videos, per-episode results, report); a"
            " reverse-dated Experiment subdirectory and per-Run subdirectory are added."
        ),
    )
    output_directory_group.add_argument(
        "--experiment_output_directory",
        type=Path,
        default=None,
        help=(
            "Exact directory that will contain this Experiment's report and one subdirectory per Run."
            " The directory must be missing or empty. Managed execution can use this instead of a timestamped"
            " directory."
        ),
    )
    parser.add_argument(
        "--serve_evaluation_report",
        action="store_true",
        default=False,
        help="After all Runs finish, serve the evaluation report over HTTP.",
    )
    parser.add_argument(
        "--evaluation_report_port",
        type=int,
        default=8000,
        help="Port to serve the evaluation report on when --serve_evaluation_report is set. Defaults to 8000.",
    )
    parser.add_argument(
        "--continue_on_error",
        action="store_true",
        default=False,
        help="Continue evaluation with remaining Runs when a Run fails instead of stopping immediately.",
    )


def _split_removed_flags(arguments: list[str]) -> tuple[list[str], list[str]]:
    """Separate the removed flags from the other arguments the parser did not recognize.

    The value of a removed flag, such as ``8`` in ``--num_envs 8``, goes with the flag.

    Args:
        arguments: Arguments the parser did not recognize, such as ``["--num_envs", "8", "runs.a.policy.type=x"]``.

    Returns:
        The removed flags without their values, each once in order of first use, and the other arguments.
    """
    removed_flags: list[str] = []
    other_arguments: list[str] = []
    previous_removed_flag_takes_value = False
    for argument in arguments:
        is_value_of_previous_removed_flag = previous_removed_flag_takes_value and not argument.startswith("--")
        previous_removed_flag_takes_value = False
        if is_value_of_previous_removed_flag:
            continue
        flag, equals_sign, _ = argument.partition("=")
        if flag not in _REMOVED_FLAGS:
            other_arguments.append(argument)
            continue
        if flag not in removed_flags:
            removed_flags.append(flag)
        previous_removed_flag_takes_value = _REMOVED_FLAGS[flag].takes_value and not equals_sign
    return removed_flags, other_arguments


def _reject_unrecognized_arguments(arguments: list[str], parser: argparse.ArgumentParser) -> None:
    """Exit with one parser error when any of the arguments is not a Hydra override.

    The error names the replacement of each removed flag, then lists the other arguments that are not Hydra overrides.

    Args:
        arguments: Arguments the parser did not recognize, such as ``["--num_envs", "8"]`` or ``["--num_envs=8"]``.
        parser: The parser the arguments came from; used to format the error.
    """
    removed_flags, other_arguments = _split_removed_flags(arguments)
    unrecognized_arguments = find_non_hydra_overrides(other_arguments)
    error_sections = []
    if removed_flags:
        replacement_lines = [f"  {flag}: {_REMOVED_FLAGS[flag].replacement}" for flag in removed_flags]
        error_sections.append("The Experiment Runner does not take these flags:\n" + "\n".join(replacement_lines))
    if unrecognized_arguments:
        error_sections.append(f"Unrecognized arguments: {' '.join(unrecognized_arguments)}")
    if error_sections:
        parser.error("\n".join(error_sections))


def parse_experiment_runner_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    """Parse experiment-runner arguments and return native Hydra override tokens separately.

    Args:
        argv: Arguments to parse, or None to read the process arguments.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Run the Runs of an Arena Experiment, given as a YAML file with --experiment_config, as overrides such as"
            " runs.<name>.environment.type=<type>, or both."
        ),
        allow_abbrev=False,
    )
    AppLauncher.add_app_launcher_args(parser)
    add_experiment_runner_arguments(parser)
    args_cli, experiment_overrides = parser.parse_known_args(argv)
    _reject_unrecognized_arguments(experiment_overrides, parser)
    return args_cli, experiment_overrides
