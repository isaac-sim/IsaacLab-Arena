# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess

from isaaclab_arena.tests.utils.constants import TestConstants

PRINT_LIGHTWHEEL_SDK_HOST = (
    "import isaaclab_arena.assets.sources.lightwheel\n"
    "from lightwheel_sdk.client import lw_client\n"
    "print(lw_client.host)\n"
)
"""Script that imports Arena's Lightwheel source, then prints the host the Lightwheel SDK client uses."""


def _lightwheel_sdk_host(lw_api_endpoint: str | None) -> str:
    """Return the Lightwheel SDK host in a fresh Python process, with ``LW_API_ENDPOINT`` set or unset."""
    # The SDK reads LW_API_ENDPOINT once, at its first import, so each case needs a new process.
    environment = {name: value for name, value in os.environ.items() if name != "LW_API_ENDPOINT"}
    if lw_api_endpoint is not None:
        environment["LW_API_ENDPOINT"] = lw_api_endpoint
    result = subprocess.run(
        [TestConstants.python_path, "-c", PRINT_LIGHTWHEEL_SDK_HOST],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip().splitlines()[-1]


def test_lightwheel_sdk_uses_dev_endpoint_when_unset():
    assert _lightwheel_sdk_host(None) == "https://api-dev.lightwheel.net"


def test_lightwheel_sdk_keeps_endpoint_set_by_user():
    assert _lightwheel_sdk_host("https://example.invalid") == "https://example.invalid"
