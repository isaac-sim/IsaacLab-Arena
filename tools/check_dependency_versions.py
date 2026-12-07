# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.12"
# dependencies = ["packaging==26.0"]
# ///

"""Report installed/native-lock version differences and reject critical compatibility mismatches."""

import argparse
import subprocess
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

CRITICAL_PACKAGES = {"hydra-core", "omegaconf", "numpy", "torch", "torchvision", "warp-lang", "newton"}


def locked_versions(exported: str) -> dict[str, str]:
    """Read active registry versions from uv's frozen requirements export.

    Args:
        exported: Requirements for the current platform and selected dependency groups.

    Returns:
        Exact registry versions keyed by canonical package names; local/Git sources are excluded.
    """
    versions = {}
    for line in exported.splitlines():
        if not line or line.startswith("#"):
            continue
        requirement = Requirement(line)
        if requirement.url or (requirement.marker is not None and not requirement.marker.evaluate()):
            continue
        specifiers = list(requirement.specifier)
        assert len(specifiers) == 1 and specifiers[0].operator == "==", f"Expected a locked version: {line}"
        name = canonicalize_name(requirement.name)
        version = specifiers[0].version
        assert name not in versions or versions[name] == version, f"Conflicting locked versions for {name}"
        versions[name] = version
    return versions


def version_differences(
    expected: dict[str, str],
    installed: dict[str, str],
    allowed: set[str],
) -> tuple[list[str], list[str]]:
    """Report shared differences and missing critical packages, identifying the failures.

    Args:
        expected: Registry versions from Arena's native lock.
        installed: Installed versions keyed by canonical names, respecting sys.path order.
        allowed: Explicitly permitted differences for critical packages.

    Returns:
        All differences to report and the critical differences that must fail CI.
    """
    differences, failures = [], []
    for name, version in sorted(expected.items()):
        actual = installed.get(name)
        if actual is None and name not in CRITICAL_PACKAGES:
            continue
        if actual is not None and Version(actual) == Version(version):
            continue
        message = f"{name}: native lock {version}, installed {actual or 'missing'}"
        differences.append(message)
        if name in CRITICAL_PACKAGES and name not in allowed:
            failures.append(message)
    return differences, failures


def main() -> None:
    """Compare the current Python environment with Arena's native lock without changing either."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--allow-difference",
        action="append",
        default=[],
        metavar="PACKAGE",
        help="Permit a documented critical-package difference for this CI profile.",
    )
    args = parser.parse_args()
    exported = subprocess.check_output(
        [
            "uv",
            "export",
            "--project",
            str(args.project),
            "--frozen",
            "--no-emit-local",
            "--no-hashes",
            "--no-annotate",
            "--no-header",
        ],
        text=True,
    )
    installed = {}
    for distribution in metadata.distributions():
        # The first matching distribution is the one Python's metadata lookup uses.
        installed.setdefault(canonicalize_name(distribution.metadata["Name"]), distribution.version)
    allowed = {canonicalize_name(name) for name in args.allow_difference}
    assert allowed <= CRITICAL_PACKAGES, f"Unknown critical-package exceptions: {sorted(allowed - CRITICAL_PACKAGES)}"
    differences, failures = version_differences(locked_versions(exported), installed, allowed)
    for difference in differences:
        print(difference)
    if allowed:
        print(f"Explicit critical-package exceptions: {', '.join(sorted(allowed))}")
    assert not failures, "Critical dependencies differ from Arena's native lock:\n" + "\n".join(failures)
    print("Critical dependency versions match; other shared differences above are informational.")


if __name__ == "__main__":
    main()
