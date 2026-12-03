# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.12"
# dependencies = ["packaging==26.0"]
# ///

"""Inherit Isaac Lab's locked dependencies and check the installed Arena resolution."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tomllib
from importlib import metadata
from pathlib import Path

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

REPO_ROOT = Path(__file__).resolve().parents[1]
LAB_EXTRAS = ("isaacsim", "ov", "mimic", "teleop", "rsl-rl", "rerun", "test", "tetrahedralization")
BEGIN = "    # BEGIN GENERATED ISAAC LAB CONSTRAINTS\n"
END = "    # END GENERATED ISAAC LAB CONSTRAINTS\n"


def export_requirements(project: Path, extras: tuple[str, ...] = ()) -> str:
    """Export third-party requirements from a project's existing lockfile.

    Args:
        project: Directory containing pyproject.toml and uv.lock.
        extras: Optional dependency sets to include alongside the project's default groups.

    Returns:
        Frozen requirements, with platform markers and pinned Git sources preserved.
    """
    command = [
        "uv",
        "export",
        "--project",
        str(project),
        "--frozen",
        "--no-emit-local",
        "--no-hashes",
        "--no-annotate",
        "--no-header",
    ]
    for extra in extras:
        command.extend(("--extra", extra))
    return subprocess.check_output(command, text=True)


def active_requirements(exported: str) -> dict[str, Requirement]:
    """Select requirements for Arena's supported Linux x86_64, CPython 3.12 target.

    Args:
        exported: Requirements emitted by uv export.

    Returns:
        Requirements keyed by canonical package names, with satisfied markers removed.
    """
    environment = default_environment()
    environment.update(
        sys_platform="linux",
        os_name="posix",
        platform_system="Linux",
        platform_machine="x86_64",
        implementation_name="cpython",
        platform_python_implementation="CPython",
        python_version="3.12",
        python_full_version="3.12.0",
    )
    requirements = {}
    for line in exported.splitlines():
        if not line or line.startswith("#"):
            continue
        requirement = Requirement(line)
        if requirement.marker is not None and not requirement.marker.evaluate(environment):
            continue
        requirement.marker = None
        name = canonicalize_name(requirement.name)
        assert name not in requirements or str(requirements[name]) == str(
            requirement
        ), f"Conflicting locked requirements for {name}: {requirements.get(name)}, {requirement}"
        requirements[name] = requirement
    return requirements


def without_generated_constraints(project_text: str) -> str:
    """Remove only the managed constraints block, keeping all authored configuration intact.

    Args:
        project_text: Contents of Arena's pyproject.toml.

    Returns:
        Authored configuration without the generated block.
    """
    if BEGIN not in project_text:
        assert END not in project_text, "Generated constraints have an end marker without a beginning."
        return project_text
    assert project_text.count(BEGIN) == project_text.count(END) == 1, "Duplicate generated constraint markers."
    start = project_text.index(BEGIN)
    end = project_text.index(END, start) + len(END)
    return project_text[:start] + project_text[end:]


def project_with_lab_constraints(project_text: str, lab_export: str, lab_lock: bytes) -> str:
    """Replace generated Lab pins, except packages explicitly constrained or overridden by Arena.

    Args:
        project_text: Contents of Arena's pyproject.toml.
        lab_export: Frozen requirements for the Lab runtime and test extras.
        lab_lock: Lab lockfile bytes, hashed to detect an outdated generated block.

    Returns:
        Configuration with the current Lab baseline in its managed constraints block.
    """
    authored_text = without_generated_constraints(project_text)
    settings = tomllib.loads(authored_text)["tool"]["uv"]
    exceptions = set()
    for field in ("constraint-dependencies", "override-dependencies"):
        for value in settings.get(field, []):
            exceptions.update(active_requirements(value))
    requirements = active_requirements(lab_export)
    block = BEGIN + f"    # Lab uv.lock SHA256: {hashlib.sha256(lab_lock).hexdigest()}\n"
    block += "    # Regenerate with: uv run --no-project tools/sync_lab_dependencies.py --write\n"
    for name, requirement in sorted(requirements.items()):
        if name not in exceptions:
            block += f"    {json.dumps(str(requirement))},\n"
    block += END
    header = "constraint-dependencies = [\n"
    assert authored_text.count(header) == 1, "Declare one tool.uv.constraint-dependencies list before generating pins."
    closing = authored_text.index("\n]", authored_text.index(header))
    return authored_text[: closing + 1] + block + authored_text[closing + 1 :]


def installed_mismatches(
    requirements: dict[str, Requirement],
    installed: dict[str, str],
    provided_prefixes: tuple[str, ...] = (),
    installed_sources: dict[str, dict] | None = None,
) -> list[str]:
    """List missing packages, different versions or Git commits, excluding provided base-image packages.

    Args:
        requirements: Active requirements exported from Arena's lock.
        installed: Installed versions keyed by canonical package names.
        provided_prefixes: Package prefixes supplied outside the Python environment.
        installed_sources: Installed PEP 610 source metadata keyed by package name.

    Returns:
        Diagnostics naming each missing or mismatched package.
    """
    mismatches = []
    for name, requirement in sorted(requirements.items()):
        if name.startswith(provided_prefixes):
            continue
        version = installed.get(name)
        if version is None:
            mismatches.append(f"{name}: missing (locked: {requirement})")
        elif requirement.url is not None:
            source = (installed_sources or {}).get(name, {})
            if requirement.url.startswith("git+"):
                expected_commit = requirement.url.rsplit("@", 1)[1].split("#", 1)[0]
                actual_commit = source.get("vcs_info", {}).get("commit_id")
                if actual_commit != expected_commit:
                    mismatches.append(f"{name}: installed Git commit {actual_commit}, locked {expected_commit}")
            elif source.get("url") != requirement.url:
                mismatches.append(f"{name}: installed source {source.get('url')}, locked {requirement.url}")
        elif not requirement.specifier.contains(version, prereleases=True):
            mismatches.append(f"{name}: installed {version}, locked {requirement.specifier}")
    return mismatches


def main() -> None:
    """Update or check the Lab baseline, or compare the running environment with Arena's lock."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="Regenerate the managed constraints in pyproject.toml.")
    mode.add_argument("--check", action="store_true", help="Fail if generated constraints do not match the Lab pin.")
    mode.add_argument("--check-installed", action="store_true", help="Check installed versions against Arena's lock.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--extra", action="append", default=[], help="Arena extras included in the installed check.")
    parser.add_argument("--provided-prefix", action="append", default=[], help="Packages supplied by a base image.")
    args = parser.parse_args()
    root = args.repo_root.resolve()
    if args.check_installed:
        requirements = active_requirements(export_requirements(root, tuple(args.extra)))
        installed = {}
        installed_sources = {}
        for distribution in metadata.distributions():
            name = canonicalize_name(distribution.metadata["Name"])
            # Match Python's first distribution on sys.path when a base image also supplies a copy.
            if name in installed:
                continue
            installed[name] = distribution.version
            direct_url = distribution.read_text("direct_url.json")
            if direct_url:
                installed_sources[name] = json.loads(direct_url)
        mismatches = installed_mismatches(requirements, installed, tuple(args.provided_prefix), installed_sources)
        assert not mismatches, "Installed dependencies differ from Arena's lock:\n" + "\n".join(mismatches)
        print("Installed dependencies match Arena's lock.")
        return
    project_path = root / "pyproject.toml"
    lab_root = root / "submodules" / "IsaacLab"
    current = project_path.read_text()
    expected = project_with_lab_constraints(
        current, export_requirements(lab_root, LAB_EXTRAS), (lab_root / "uv.lock").read_bytes()
    )
    if args.check:
        assert current == expected, (
            "Isaac Lab dependency constraints are stale. Run "
            "uv run --no-project tools/sync_lab_dependencies.py --write, then uv lock."
        )
        print("Isaac Lab dependency constraints are current.")
    else:
        project_path.write_text(expected)
        print("Updated Isaac Lab dependency constraints. Run uv lock and review any version conflicts.")


if __name__ == "__main__":
    main()
