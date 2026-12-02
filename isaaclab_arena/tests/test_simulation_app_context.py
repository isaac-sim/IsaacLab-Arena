# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from isaaclab_arena.tests import conftest
from isaaclab_arena.tests.utils import persistent_simulation_app
from isaaclab_arena.tests.utils import subprocess as subprocess_utils
from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

TEST_ARG = 123


@pytest.mark.parametrize("when", ["setup", "call", "teardown"])
@pytest.mark.parametrize("outcome", ["passed", "failed", "skipped"])
@pytest.mark.parametrize("previously_failed", [False, True])
def test_pytest_failure_tracking(monkeypatch, when, outcome, previously_failed):
    """Track failures from every phase without treating skips as failures or clearing earlier failures."""
    session = SimpleNamespace(tests_failed=previously_failed)
    monkeypatch.setattr(conftest, "PYTEST_SESSION", session)
    report = pytest.TestReport(
        nodeid="example.py::test_example",
        location=("example.py", 0, "test_example"),
        keywords={},
        outcome=outcome,
        longrepr=None,
        when=when,
    )
    conftest.pytest_runtest_logreport(report)
    assert session.tests_failed == (previously_failed or outcome == "failed")


def simulation_app_running(simulation_app) -> bool:
    print("Hello, simulation app test!")
    return simulation_app.is_running()


def test_simulation_app_context():
    # Run a function which returns True if the simulation app is running.
    test_passed = run_function_with_persistent_simulation_app(
        simulation_app_running,
    )
    assert test_passed, "Tested function returned False"


def crash_reporter_disabled(_) -> bool:
    import carb.settings

    enabled = carb.settings.get_settings().get("/crashreporter/enabled")
    print(f"/crashreporter/enabled = {enabled}")
    return enabled is False


def test_persistent_simulation_app_disables_crash_reporter():
    # The crash reporter can deadlock and hang the test process when Kit crashes during startup.
    test_passed = run_function_with_persistent_simulation_app(crash_reporter_disabled)
    assert test_passed, "The Kit crash reporter is enabled in the persistent simulation app"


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
