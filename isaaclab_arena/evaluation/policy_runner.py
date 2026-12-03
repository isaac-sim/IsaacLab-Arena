# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import os
import warnings

from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
from isaaclab_arena.evaluation.arena_experiment_config_loader import resolve_policy_type_from_name_or_class_path
from isaaclab_arena.evaluation.policy_runner_cli import (
    add_policy_cli_args,
    add_policy_runner_arguments,
    build_policy_from_cli,
)
from isaaclab_arena.evaluation.rollout import rollout_policy
from isaaclab_arena.utils.hydra_overrides import assert_hydra_overrides
from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext
from isaaclab_arena.utils.multiprocess import get_local_rank, get_world_size
from isaaclab_arena.video.video_recording import (
    VideoRecordingCfg,
    add_viewport_visualizer,
    assert_viz_allows_viewport_recording,
    timestamped_run_dir,
    wrap_env_for_video,
)
from isaaclab_arena.visualization.report import build_report, serve_until_ctrl_c
from isaaclab_arena_environments.cli import get_arena_builder_from_cli, get_isaaclab_arena_environments_cli_parser

_MIGRATION_GUIDE_V0_5_URL = (
    "https://isaac-sim.github.io/IsaacLab-Arena/main/pages/references/migration_guide_v0_5.html#script-entry-points"
)
"""Section of the v0.5 migration guide that maps each policy_runner.py flag to its Experiment Runner replacement."""


def is_distributed(args_cli: argparse.Namespace) -> bool:
    return (
        "cuda" in args_cli.device and hasattr(args_cli, "distributed") and args_cli.distributed and get_world_size() > 1
    )


def list_variations(args_parser: argparse.ArgumentParser) -> None:
    """Print the Hydra-configurable variations for the selected environment."""
    args_parser = get_isaaclab_arena_environments_cli_parser(args_parser)
    args_cli, hydra_overrides = args_parser.parse_known_args()
    assert_hydra_overrides(hydra_overrides, args_parser)
    arena_builder = get_arena_builder_from_cli(args_cli, hydra_overrides=hydra_overrides)
    print(arena_builder.get_variations_catalogue_as_string())


def main():
    """Run an Isaac Lab Arena environment with a policy.

    Deprecated: use experiment_runner.py. This script, including multi-GPU evaluation with --distributed and
    torchrun, will be removed in v0.6.
    """
    # Warn before parsing, so --help and argument errors also show the replacement.
    warnings.warn(
        "policy_runner.py is deprecated and will be removed in v0.6. Use"
        " isaaclab_arena/evaluation/experiment_runner.py with an Experiment YAML file, or give the Run on the"
        " command line, for example: experiment_runner.py runs.eval.environment.type=<environment>"
        " runs.eval.policy.type=<policy> runs.eval.rollout_limit.num_episodes=<episodes>. The 'Script entry points'"
        " section of the v0.5 migration guide lists the replacement for each flag:"
        f" {_MIGRATION_GUIDE_V0_5_URL}",
        FutureWarning,
    )

    args_parser = get_isaaclab_arena_cli_parser()
    # We do this as the parser is shared between the example environment and policy runner
    args_cli, unknown = args_parser.parse_known_args()

    if args_cli.distributed:
        warnings.warn(
            "Multi-GPU evaluation with --distributed and torchrun is deprecated and will be removed together with"
            " policy_runner.py. Ranks do not merge their episode results, and the report from local rank 0 can miss"
            " results from other ranks. Evaluate in one process with more environments (--num_envs), or run"
            " Experiment Runs in parallel on OSMO.",
            FutureWarning,
        )

    local_rank = get_local_rank()
    world_size = get_world_size()
    # Setting device to local rank before SimulationAppContext
    if is_distributed(args_cli):
        args_cli.device = f"cuda:{local_rank}"
        print(f"[Rank {local_rank}/{world_size}] One Isaac Lab instance per process on cuda:{local_rank}")

    if "--record_viewport_video" in unknown:
        assert_viz_allows_viewport_recording(args_cli.visualizer)

    # --record_camera_video requires cameras to be enabled at sim startup, before SimulationAppContext.
    # --record_viewport_video needs the renderer that enabling cameras loads; the full parse below resets
    # enable_cameras, so the environment gets no cameras unless --enable_cameras is passed.
    if "--record_camera_video" in unknown or "--record_viewport_video" in unknown:
        args_cli.enable_cameras = True

    with SimulationAppContext(args_cli):

        # Get the policy-type flag before proceeding to other arguments
        add_policy_runner_arguments(args_parser)
        args_cli, _ = args_parser.parse_known_args()

        # --list_variations only inspects the environment, so short-circuit reading other args.
        if args_cli.list_variations:
            list_variations(args_parser)
            return

        # Get the policy class from the policy type
        assert args_cli.policy_type is not None, "--policy_type is required."
        policy_cls = resolve_policy_type_from_name_or_class_path(args_cli.policy_type)
        print(
            f"[Rank {local_rank}/{world_size}] Requested policy type: {args_cli.policy_type} -> Policy class:"
            f" {policy_cls}"
        )

        # Add the example environment arguments and config-derived policy arguments.
        args_parser = get_isaaclab_arena_environments_cli_parser(args_parser)
        args_parser = add_policy_cli_args(args_parser, policy_cls)
        args_cli, hydra_overrides = args_parser.parse_known_args()
        assert_hydra_overrides(hydra_overrides, args_parser)
        # Re-apply per-rank device after parse preventing device got overwritten by the default value
        if is_distributed(args_cli):
            args_cli.distributed = True
            args_cli.device = f"cuda:{local_rank}"
            # Per-rank seed when distributed so each process has a different seed
            if args_cli.seed is not None:
                args_cli.seed += local_rank

        # Re-apply enable_cameras: the full parse resets it to default False.
        if args_cli.record_camera_video:
            args_cli.enable_cameras = True

        # Build scene.
        arena_builder = get_arena_builder_from_cli(args_cli, hydra_overrides=hydra_overrides)

        output_dir = timestamped_run_dir(args_cli.output_base_dir)
        video_cfg = VideoRecordingCfg(
            record_viewport_video=args_cli.record_viewport_video,
            record_camera_video=args_cli.record_camera_video,
            video_base_dir=output_dir,
        )
        env_cfg, env_kwargs = arena_builder.build_env_cfg()
        if video_cfg.record_viewport_video:
            add_viewport_visualizer(env_cfg)
        env = arena_builder.make_registered(env_cfg, env_kwargs)

        # Write per-episode results to disk.
        results_path = os.path.join(output_dir, f"episode_results_rank{local_rank}.jsonl")
        env.unwrapped.episode_recorder.set_job_name("policy_runner")
        env.unwrapped.episode_recorder.set_output_path(results_path)

        # Create the policy through the typed config compatibility adapter.
        policy = build_policy_from_cli(policy_cls, args_cli)

        # Simulation length.
        if policy.has_length():
            num_steps = policy.length()
            num_episodes = None
        else:
            if args_cli.num_steps is not None:
                num_steps = args_cli.num_steps
                num_episodes = None
                print(f"[Rank {local_rank}/{world_size}] Simulation length: {num_steps} steps")
            elif args_cli.num_episodes is not None:
                num_steps = None
                num_episodes = args_cli.num_episodes
                print(f"[Rank {local_rank}/{world_size}] Simulation length: {num_episodes} episodes")
            else:
                raise ValueError(f"[Rank {local_rank}/{world_size}] Either num_steps or num_episodes must be provided")

        # Optionally wrap with the viewport/camera video recorders (both independent).
        env = wrap_env_for_video(env, video_cfg, num_steps, num_episodes)

        steps_str = f"{num_steps} steps" if num_steps is not None else f"{num_episodes} episodes"
        print(f"[Rank {local_rank}/{world_size}] Starting rollout ({steps_str})")
        rollout_policy(env, policy, num_steps, num_episodes)

        # NOTE(huikang, 2025-12-30)Explicitly clean up the remote policy client / server.
        # Do NOT rely on a __del__ destructor in policy for this, since destructors are
        # triggered implicitly and their execution time (or even whether they run)
        # is not guaranteed, which makes resource cleanup unreliable.
        if policy.is_remote:
            policy.shutdown_remote(kill_server=args_cli.remote_kill_on_exit)

        # Close the environment.
        env.close()

        # Write and serve the evaluation report.
        # Only the local rank 0 writes/serves it, to avoid races on a shared output dir.
        if get_local_rank() == 0:
            report_path = build_report(output_dir)
            if args_cli.serve_evaluation_report:
                serve_until_ctrl_c(report_path.parent, args_cli.evaluation_report_port, report_path.name)


if __name__ == "__main__":
    main()
