# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

r"""Load a registered Arena environment or graph spec and continuously step it with the Newton visualizer.

Use it to inspect placements and termination-triggered resets. With Newton physics the visualizer can
also drag supported rigid bodies.

Run a registered environment:

    python isaaclab_arena/scripts/environment_runner.py \
        pick_and_place_maple_table \
        --embodiment droid_rel_joint_pos \
        --pick_up_object banana_ycb_robolab \
        --destination_location bowl_ycb_robolab

Run an environment graph spec:

    python isaaclab_arena/scripts/environment_runner.py \
        --env_spec isaaclab_arena_environments/robolab/tasks/banana_in_bowl.yaml
"""

from __future__ import annotations

import argparse
import sys
import torch
from typing import TYPE_CHECKING

from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
from isaaclab_arena.utils.hydra_overrides import assert_hydra_overrides
from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext
from isaaclab_arena.utils.rate_limiter import RateLimiter
from isaaclab_arena_environments.cli import get_arena_builder_from_cli, get_isaaclab_arena_environments_cli_parser

if TYPE_CHECKING:
    import gymnasium as gym


def _assert_interactive_runner_args(args_cli: argparse.Namespace) -> None:
    """Check that command-line arguments describe one interactive environment."""
    from isaaclab.visualizers.visualizer_cfg import VISUALIZER_ALIASES

    assert any(
        VISUALIZER_ALIASES.get(name, name) == "newton" for name in args_cli.visualizer or ()
    ), "environment_runner requires the Newton visualizer. Use --viz newton."
    assert args_cli.num_envs == 1, "environment_runner supports exactly one environment"
    assert not args_cli.distributed, "environment_runner does not support distributed execution"
    assert not args_cli.list_variations, "environment_runner does not support --list_variations"


def _parse_interactive_runner_args(
    args_parser: argparse.ArgumentParser, cli_args: list[str]
) -> tuple[argparse.Namespace, list[str]]:
    """Parse and validate the selected environment's arguments."""
    args_parser = get_isaaclab_arena_environments_cli_parser(args_parser)

    args_cli, hydra_overrides = args_parser.parse_known_args(cli_args)
    assert_hydra_overrides(hydra_overrides, args_parser)
    _assert_interactive_runner_args(args_cli)
    return args_cli, hydra_overrides


def _create_interactive_environment(
    args_cli: argparse.Namespace,
    hydra_overrides: list[str],
) -> gym.Env:
    """Create an Arena environment configured for interactive manipulation."""
    arena_builder = get_arena_builder_from_cli(args_cli, hydra_overrides=hydra_overrides)
    env_cfg, env_kwargs = arena_builder.build_env_cfg()
    env_cfg.recorders = {}
    env_cfg.episode_recorders = {}
    return arena_builder.make_registered(env_cfg, env_kwargs)


def run_environment(
    simulation_app: SimulationAppContext,
    env: gym.Env,
) -> None:
    """Reset once, then run one environment with zero actions until the viewer closes."""
    env.reset()
    zero_actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
    rate_limiter = RateLimiter(period_seconds=env.unwrapped.step_dt)

    print("[environment_runner] Environment running. Close the viewer or press Ctrl-C to exit.", flush=True)

    try:
        with torch.inference_mode():
            while simulation_app.is_running() and not simulation_app.is_exiting():
                env.step(zero_actions)
                rate_limiter.sleep()
    except KeyboardInterrupt:
        print("\n[environment_runner] Exiting.", flush=True)


def main() -> None:
    """Launch and continuously run one interactive Arena environment."""
    args_parser = get_isaaclab_arena_cli_parser()
    args_parser.set_defaults(visualizer=["newton"])
    args_parser.allow_abbrev = False
    original_cli_args = sys.argv[1:]
    args_cli, _ = args_parser.parse_known_args(original_cli_args)
    _assert_interactive_runner_args(args_cli)

    with SimulationAppContext(args_cli) as simulation_app:
        args_cli, hydra_overrides = _parse_interactive_runner_args(args_parser, original_cli_args)
        env = _create_interactive_environment(args_cli, hydra_overrides)
        try:
            run_environment(simulation_app, env)
        finally:
            env.close()


if __name__ == "__main__":
    main()
