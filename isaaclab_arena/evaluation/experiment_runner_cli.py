# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

from isaaclab_arena.utils.hydra_overrides import assert_hydra_overrides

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


_REMOVED_FLAG_REPLACEMENTS: dict[str, str] = {
    "--num_envs": _environment_builder_field_hint("num_envs=<count>"),
    "--env_spacing": _environment_builder_field_hint("env_spacing=<meters>"),
    "--seed": _environment_builder_field_hint("seed=<seed>"),
    "--placement_seed": _environment_builder_field_hint("placement_seed=<seed>"),
    "--no_solve_relations": _environment_builder_field_hint("solve_relations=false"),
    "--resolve_on_reset": _environment_builder_field_hint("resolve_on_reset=true"),
    "--no-resolve_on_reset": _environment_builder_field_hint("resolve_on_reset=false"),
    "--disable_fabric": _environment_builder_field_hint("disable_fabric=true"),
    "--mimic": _environment_builder_field_hint("mimic=true"),
    "--presets": _environment_builder_field_hint("presets=<physx|newton>"),
    "--camera_renderer": _environment_builder_field_hint("camera_renderer=<isaac_rtx|newton_warp>"),
    "--language_instruction": _environment_builder_field_hint("language_instruction=<instruction>"),
    "--policy_type": "set runs.<name>.policy.type=<registered policy name or policy class path>",
    "--num_steps": "set runs.<name>.rollout_limit.num_steps=<steps>",
    "--num_episodes": "set runs.<name>.rollout_limit.num_episodes=<episodes>",
    "--env_spec": (
        "set runs.<name>.environment.type=<path>.yaml, and runs.<name>.environment.<flag>=<value> for each"
        " override flag that the YAML declares"
    ),
    "--distributed": (
        "not supported. Evaluate more environments in one process with environment_builder.num_envs, or run the"
        " Runs in parallel on OSMO"
    ),
    "--external_environment_class_path": (
        "register the environment with an Arena plugin (an isaaclab_arena.plugins entry point), then set"
        " runs.<name>.environment.type=<environment name>"
    ),
}
"""Flags of policy_runner.py and of the shared Arena parser that the Experiment Runner rejects, each mapped to the
text that names its replacement."""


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


def _reject_removed_flags(arguments: list[str], parser: argparse.ArgumentParser) -> None:
    """Exit with a parser error that names the replacement of each removed flag in ``arguments``.

    Args:
        arguments: Arguments the parser did not recognize, such as ``["--num_envs", "8"]`` or ``["--num_envs=8"]``.
        parser: The parser the arguments came from; used to format the error.
    """
    removed_flags = []
    for argument in arguments:
        flag = argument.split("=", 1)[0]
        if flag in _REMOVED_FLAG_REPLACEMENTS and flag not in removed_flags:
            removed_flags.append(flag)
    if removed_flags:
        replacement_lines = [f"  {flag}: {_REMOVED_FLAG_REPLACEMENTS[flag]}" for flag in removed_flags]
        parser.error("The Experiment Runner does not take these flags:\n" + "\n".join(replacement_lines))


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
    _reject_removed_flags(experiment_overrides, parser)
    assert_hydra_overrides(experiment_overrides, parser)
    return args_cli, experiment_overrides
