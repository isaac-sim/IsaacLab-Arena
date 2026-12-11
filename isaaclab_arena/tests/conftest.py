# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Isaac Sim makes testing complicated. During shutdown Isaac Sim will
# terminate the surrounding pytest process with exit code 0, regardless
# of whether the tests passed or failed.
# To work around this, we stash the session object and set a flag
# when a test fails. This flag is checked in
# isaaclab_arena.tests.utils.persistent_simulation_app.py
# prior to closing the simulation app, in order to generate the correct exit code.

from __future__ import annotations

import pytest

# Expose agentic LLM test fixtures (``stub_openai``, etc.) to the suite.
pytest_plugins = ["isaaclab_arena.tests.utils.agentic_environment_generation"]

PYTEST_SESSION = None


@pytest.fixture(autouse=True)
def synchronous_kit_telemetry_startup(request, monkeypatch):
    """Finish Kit telemetry initialization during startup in subprocess tests."""
    if request.node.get_closest_marker("with_subprocess"):
        # The telemetry worker can crash in getenv() while the test's child process starts Kit.
        monkeypatch.setenv("OMNI_KIT_exts_omni.kit.telemetry_skipDeferredStartup", "true")


def pytest_sessionstart(session):
    # This function is called before the first test is run.
    # We stash the session object so we can access later to determine if any tests failed.
    global PYTEST_SESSION
    PYTEST_SESSION = session
    session.tests_failed = False


def pytest_runtest_logreport(report):
    # This function is called after each test is run.
    # We set the tests_failed flag to True if the test failed.
    if report.when == "call" and report.failed:
        PYTEST_SESSION.tests_failed = True
