# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Guard against importing standalone USD libraries before Isaac Sim starts during tests."""

import json
import subprocess

from isaaclab_arena.tests.utils.constants import TestConstants

_CHILD_SCRIPT = """
import importlib, json, sys
from pathlib import Path

offenders = {}
test_dir = Path(sys.argv[1])
for path in sorted(test_dir.rglob("test_*.py")):
    module_name = "isaaclab_arena.tests." + ".".join(path.relative_to(test_dir).with_suffix("").parts)
    before = set(sys.modules)
    importlib.import_module(module_name)
    leaked = sorted(n for n in set(sys.modules) - before if n == "pxr" or n.startswith("pxr."))
    if leaked:
        offenders[module_name] = leaked
print("OFFENDERS_JSON=" + json.dumps(offenders))
"""


def test_no_usd_imports_at_collection_time():
    result = subprocess.run(
        [TestConstants.python_path, "-c", _CHILD_SCRIPT, TestConstants.test_dir],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, f"importing the test modules failed:\n{result.stderr}"
    json_lines = [line for line in result.stdout.splitlines() if line.startswith("OFFENDERS_JSON=")]
    assert len(json_lines) == 1, f"marker line not found in child output:\n{result.stdout}"
    offenders = json.loads(json_lines[0].removeprefix("OFFENDERS_JSON="))
    assert not offenders, (
        f"These test modules import USD during collection, which can conflict with Kit's USD libraries: {offenders}. "
        "Defer the imports into the inner function run via run_function_with_persistent_simulation_app."
    )
