# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from isaaclab_arena.tests.utils import persistent_simulation_app
from isaaclab_arena.tests.utils import subprocess as subprocess_utils
from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

TEST_ARG = 123


def simulation_app_running(simulation_app) -> bool:
    print("Hello, simulation app test!")
    return simulation_app.is_running()


def test_simulation_app_context():
    # Run a function which returns True if the simulation app is running.
    test_passed = run_function_with_persistent_simulation_app(
        simulation_app_running,
    )
    assert test_passed, "Tested function returned False"


def test_persistent_simulation_app_runs_without_kit():
    from isaaclab.utils.version import has_kit

    def check(_simulation_app):
        return not has_kit()

    assert run_function_with_persistent_simulation_app(check)


@pytest.mark.parametrize(
    ("livestream", "xr", "stream_env", "xr_env", "use_kit"),
    [
        (2, False, "0", "0", True),
        (-1, False, "2", "0", True),
        (0, False, "2", "0", False),
        (-1, True, "0", "0", True),
        (-1, False, "0", "1", True),
    ],
)
def test_kit_launcher_options(monkeypatch, livestream, xr, stream_env, xr_env, use_kit):
    from isaaclab_arena.utils.isaaclab_utils import simulation_app

    monkeypatch.setenv("LIVESTREAM", stream_env)
    monkeypatch.setenv("XR", xr_env)
    args = SimpleNamespace(livestream=livestream, xr=xr)
    with (
        patch.object(simulation_app, "AppLauncher") as kit,
        patch.object(simulation_app, "_StandaloneSimulationApp") as standalone,
    ):
        simulation_app.get_app_launcher(args)
        assert kit.called == use_kit
        assert standalone.called != use_kit


@pytest.mark.parametrize(
    "options",
    [
        ["--viz", "kit", "--presets", "physx"],
        ["--livestream", "2", "--presets", "ovphysx"],
        ["--xr", "--enable_cameras"],
        ["--viz", "kit", "--presets", "newton", "--enable_cameras", "--camera_renderer", "rtx"],
    ],
)
def test_incompatible_kit_options_fail_before_startup(options):
    from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
    from isaaclab_arena.utils.isaaclab_utils import simulation_app

    args = get_isaaclab_arena_cli_parser().parse_args(options)
    with patch.object(simulation_app, "AppLauncher") as kit:
        with pytest.raises(AssertionError, match="--presets newton.*--camera_renderer newton_warp.*--ovxr"):
            simulation_app.get_app_launcher(args)
        kit.assert_not_called()


@pytest.mark.parametrize("camera_options", [[], ["--enable_cameras", "--camera_renderer", "newton_warp"]])
def test_kit_accepts_newton_viewport_recording(camera_options):
    from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
    from isaaclab_arena.utils.isaaclab_utils import simulation_app

    args = get_isaaclab_arena_cli_parser().parse_args(["--presets", "newton", "--viz", "kit", *camera_options])
    args.record_viewport_video = True
    with patch.object(simulation_app, "AppLauncher") as kit:
        simulation_app.get_app_launcher(args)
        assert kit.call_args.args[0]["enable_cameras"]


def got_argument(_, test_arg: int) -> bool:
    print(f"Got argument: {test_arg}")
    return test_arg == TEST_ARG


def test_run_function_with_persistent_simulation_app_with_arg():
    # Run a function which returns True if the simulation app is running.
    test_passed = run_function_with_persistent_simulation_app(
        got_argument,
        test_arg=TEST_ARG,
    )
    assert test_passed, "Tested function returned False"


@pytest.mark.parametrize(
    ("pytest_failed", "fallback_failed", "expected_exit_code"),
    [(None, False, 0), (None, True, 1), (False, True, 0), (True, False, 1)],
)
def test_persistent_simulation_app_force_exit_preserves_test_result(
    monkeypatch, pytest_failed, fallback_failed, expected_exit_code
):
    """Force-exit mode must preserve pytest or direct-execution results."""
    app = SimpleNamespace(close=lambda: pytest.fail("Force-exit mode must not call app.close()"))
    monkeypatch.setattr(persistent_simulation_app, "_PERSISTENT_SIM_APP_LAUNCHER", SimpleNamespace(app=app))
    pytest_session = None if pytest_failed is None else SimpleNamespace(tests_failed=pytest_failed)
    monkeypatch.setattr(persistent_simulation_app, "PYTEST_SESSION", pytest_session)
    monkeypatch.setattr(subprocess_utils, "_AT_LEAST_ONE_TEST_FAILED", fallback_failed)
    monkeypatch.setenv("ISAACLAB_ARENA_FORCE_EXIT_ON_COMPLETE", "1")

    def raise_system_exit(exit_code):
        raise SystemExit(exit_code)

    monkeypatch.setattr(persistent_simulation_app.os, "_exit", raise_system_exit)

    with pytest.raises(SystemExit) as exc_info:
        persistent_simulation_app._close_persistent()

    assert exc_info.value.code == expected_exit_code
