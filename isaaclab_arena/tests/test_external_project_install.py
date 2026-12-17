# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Sanity checks for the scripts that install Arena into an external project's Isaac Lab image.

Each test runs a script in docker/external_project with ``--dry-run --offline`` against the test
environment, which already has Arena's locked dependencies, and checks the install plan uv prints.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).parents[2] / "docker" / "external_project"

# One line of uv's install plan, such as " + argparse==1.4.0" or " - numpy==2.5.1".
_PLAN_LINE = re.compile(r"^ ([+-]) ([\w.-]+)", re.MULTILINE)


def _dry_run_plan(command: list[str], cwd: Path) -> set[tuple[str, str]]:
    """Run an install script without network or changes to the test environment, and return uv's plan.

    Run it from a directory outside the repository: uv also reads the uv settings of a pyproject.toml
    in the working directory, which would hide a script that does not pass Arena's settings itself.

    Returns:
        (change, package) pairs, where change is "+" for an install and "-" for a removal. A version
        change appears as both.
    """
    # uv sync installs into the project environment; point it at the environment running the tests.
    env = {**os.environ, "UV_PROJECT_ENVIRONMENT": sys.prefix}
    result = subprocess.run(
        [*command, "--dry-run", "--offline"], cwd=cwd, capture_output=True, text=True, env=env, check=False
    )
    assert result.returncode == 0, result.stderr
    return set(_PLAN_LINE.findall(result.stdout + result.stderr))


def test_install_arena_changes_nothing_in_a_synced_environment(tmp_path):
    plan = _dry_run_plan([str(SCRIPTS_DIR / "install_arena.sh")], cwd=tmp_path)
    # uv may reinstall Arena's own editable packages; every other installed package must stay.
    arena_packages = {"isaaclab-arena", "isaaclab-arena-relations"}
    changes = {(change, package) for change, package in plan if package not in arena_packages}
    assert not changes, f"install_arena.sh would change the environment: {sorted(changes)}"


def test_install_package_keeps_arena_exclusions(tmp_path):
    # Depending on isaaclab_arena pulls in vuer -> params-proto -> argparse, which Arena excludes.
    package_name = "arena-install-package-check"
    pyproject = (
        "[build-system]\n"
        'requires = ["setuptools>=66.1"]\n'
        'build-backend = "setuptools.build_meta"\n'
        "\n"
        "[project]\n"
        f'name = "{package_name}"\n'
        'version = "0.1.0"\n'
        'dependencies = ["isaaclab_arena"]\n'
        "\n"
        "[tool.setuptools]\n"
        "packages = []\n"
    )
    package_dir = tmp_path / "package"
    package_dir.mkdir()
    (package_dir / "pyproject.toml").write_text(pyproject)
    plan = _dry_run_plan(
        [str(SCRIPTS_DIR / "install_package.sh"), "--python", sys.executable, "--editable", str(package_dir)],
        cwd=tmp_path,
    )
    changed_packages = {package for _, package in plan}
    assert changed_packages == {package_name}, f"install_package.sh would change other packages: {sorted(plan)}"
