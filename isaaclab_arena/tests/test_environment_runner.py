# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from isaaclab_arena.utils.physics_backend import PhysicsBackend

if TYPE_CHECKING:
    import torch


def _interactive_runner_args(**overrides) -> argparse.Namespace:
    argument_values = {
        "visualizer": ["newton"],
        "num_envs": 1,
        "distributed": False,
        "presets": None,
        "list_variations": False,
        "device": "cpu",
        "disable_fabric": False,
    }
    argument_values.update(overrides)
    return argparse.Namespace(**argument_values)


class _FakeEnvironment:
    def __init__(
        self,
        *,
        action_space_shape: tuple[int, ...] = (1, 2),
    ) -> None:
        self.unwrapped = SimpleNamespace(
            device="cpu",
            step_dt=0.02,
        )
        self.action_space = SimpleNamespace(shape=action_space_shape)
        self.reset_count = 0
        self.step_actions: list[torch.Tensor] = []
        self.close_count = 0

    def reset(self):
        self.reset_count += 1
        return {}, {}

    def step(self, actions: torch.Tensor):
        import torch

        self.step_actions.append(actions.clone())
        terminated = torch.tensor([True])
        truncated = torch.tensor([False])
        return {}, None, terminated, truncated, {}

    def close(self) -> None:
        self.close_count += 1


@pytest.mark.parametrize("presets", [None, PhysicsBackend.PHYSX, PhysicsBackend.NEWTON])
def test_assert_interactive_runner_args_accepts_one_environment_with_newton_visualizer(presets):
    from isaaclab_arena.scripts import environment_runner

    environment_runner._assert_interactive_runner_args(_interactive_runner_args(presets=presets))


@pytest.mark.parametrize(
    ("argument_overrides", "expected_message"),
    [
        ({"visualizer": None}, "requires the Newton visualizer"),
        ({"visualizer": ["viser"]}, "requires the Newton visualizer"),
        ({"num_envs": 2}, "exactly one environment"),
        ({"distributed": True}, "does not support distributed execution"),
        ({"list_variations": True}, "does not support --list_variations"),
    ],
)
def test_assert_interactive_runner_args_rejects_unsupported_configuration(argument_overrides, expected_message):
    from isaaclab_arena.scripts import environment_runner

    with pytest.raises(AssertionError, match=expected_message):
        environment_runner._assert_interactive_runner_args(_interactive_runner_args(**argument_overrides))


def test_run_environment_resets_and_steps_once_before_the_application_stops(monkeypatch):
    import torch

    from isaaclab_arena.scripts import environment_runner

    class OneIterationSimulationApp:
        def __init__(self) -> None:
            self.running_checks = 0

        def is_running(self) -> bool:
            self.running_checks += 1
            return self.running_checks == 1

        def is_exiting(self) -> bool:
            return False

    class CountingRateLimiter:
        def __init__(self) -> None:
            self.sleep_count = 0

        def sleep(self) -> None:
            self.sleep_count += 1

    env = _FakeEnvironment()
    rate_limiter = CountingRateLimiter()

    def create_rate_limiter(period_seconds):
        assert period_seconds == env.unwrapped.step_dt
        return rate_limiter

    monkeypatch.setattr(environment_runner, "RateLimiter", create_rate_limiter)

    environment_runner.run_environment(
        OneIterationSimulationApp(),
        env,
    )

    assert env.reset_count == 1
    assert len(env.step_actions) == 1
    assert torch.equal(env.step_actions[0], torch.zeros((1, 2)))
    assert rate_limiter.sleep_count == 1


def test_main_preserves_arguments_when_launcher_changes_sys_argv(monkeypatch):
    from isaaclab_arena.scripts import environment_runner

    monkeypatch.setattr(sys, "argv", ["environment_runner.py", "example", "--object", "cube", "env.seed=7"])

    @contextmanager
    def launch_app(args):
        sys.argv.extend(["--extra-runtime-argument"])
        yield

    def add_environment_arguments(parser):
        subparser = parser.add_subparsers(dest="example_environment").add_parser("example")
        subparser.add_argument("--object")
        return parser

    def check_environment_arguments(args, hydra_overrides):
        assert args.example_environment == "example"
        assert args.object == "cube"
        assert hydra_overrides == ["env.seed=7"]
        raise RuntimeError("stop before scene creation")

    monkeypatch.setattr(environment_runner, "SimulationAppContext", launch_app)
    monkeypatch.setattr(environment_runner, "get_isaaclab_arena_environments_cli_parser", add_environment_arguments)
    monkeypatch.setattr(environment_runner, "_create_interactive_environment", check_environment_arguments)

    with pytest.raises(RuntimeError, match="stop before scene creation"):
        environment_runner.main()


def test_main_closes_the_environment_when_the_run_loop_fails(monkeypatch):
    from isaaclab_arena.scripts import environment_runner

    args_cli = _interactive_runner_args(
        visualizer=None,
        visualizer_explicit=False,
        device="cuda:0",
        example_environment="gr1_open_microwave",
    )

    class FakeArgumentParser:
        def __init__(self) -> None:
            self.allow_abbrev = True

        def set_defaults(self, **defaults) -> None:
            for argument_name, default_value in defaults.items():
                setattr(args_cli, argument_name, default_value)

        def parse_known_args(self, args=None):
            return args_cli, []

    class FakeSimulationAppContext:
        def __init__(self, received_app_args) -> None:
            self.received_app_args = received_app_args
            assert received_app_args.device == "cuda:0"

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    lifecycle_events = []
    env_cfg = SimpleNamespace(
        recorders=object(),
        episode_recorders=object(),
    )
    env = _FakeEnvironment()

    class FakeArenaBuilder:
        def __init__(self, received_args) -> None:
            self.cfg = SimpleNamespace(device=received_args.device, presets=None)
            self.arena_env = SimpleNamespace(default_physics_backend=PhysicsBackend.PHYSX)

        @property
        def resolved_physics_backend(self) -> PhysicsBackend:
            return self.cfg.presets if self.cfg.presets is not None else self.arena_env.default_physics_backend

        def build_env_cfg(self):
            return env_cfg, {"example_kwarg": "value"}

        def make_registered(self, received_env_cfg, received_env_kwargs):
            lifecycle_events.append("make_environment")
            assert self.cfg.device == "cuda:0"
            assert received_env_cfg is env_cfg
            assert received_env_cfg.recorders == {}
            assert received_env_cfg.episode_recorders == {}
            assert received_env_kwargs == {"example_kwarg": "value"}
            return env

    parser = FakeArgumentParser()
    monkeypatch.setattr(environment_runner, "get_isaaclab_arena_cli_parser", lambda: parser)
    monkeypatch.setattr(
        environment_runner,
        "get_isaaclab_arena_environments_cli_parser",
        lambda received_parser: received_parser,
    )
    monkeypatch.setattr(environment_runner, "SimulationAppContext", FakeSimulationAppContext)
    monkeypatch.setattr(environment_runner, "assert_hydra_overrides", lambda overrides, received_parser: None)
    monkeypatch.setattr(
        environment_runner,
        "get_arena_builder_from_cli",
        lambda args_cli, hydra_overrides: FakeArenaBuilder(args_cli),
    )

    def fail_during_environment_run(simulation_app, received_env):
        lifecycle_events.append("run_environment")
        raise RuntimeError("run failed")

    monkeypatch.setattr(environment_runner, "run_environment", fail_during_environment_run)

    with pytest.raises(RuntimeError, match="run failed"):
        environment_runner.main()

    assert parser.allow_abbrev is False
    assert args_cli.visualizer == ["newton"]
    assert args_cli.device == "cuda:0"
    assert not args_cli.disable_fabric
    assert args_cli.example_environment == "gr1_open_microwave"
    assert lifecycle_events == ["make_environment", "run_environment"]
    assert env.close_count == 1
