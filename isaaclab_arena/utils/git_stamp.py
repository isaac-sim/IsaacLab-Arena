# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Arena git commit and branch that produced an Experiment's results."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import isaaclab_arena

UNKNOWN_GIT_STAMP_VALUE = "unknown"
"""Value recorded when the git commit or branch is not known."""

ARENA_GIT_SHA_ENV_VAR = "ARENA_GIT_SHA"
"""Environment variable holding the Arena git commit SHA."""

ARENA_GIT_BRANCH_ENV_VAR = "ARENA_GIT_BRANCH"
"""Environment variable holding the Arena git branch name."""


@dataclass(frozen=True)
class GitStamp:
    """Arena git commit and branch that produced an Experiment's results."""

    git_sha: str
    """Git commit SHA, or ``"unknown"``."""

    git_branch: str
    """Git branch name, or ``"unknown"``."""

    @classmethod
    def detect(cls) -> GitStamp:
        """Return the git commit and branch of the Arena code this process runs.

        Read with git from the Arena checkout, or from ``ARENA_GIT_SHA`` and ``ARENA_GIT_BRANCH`` when Arena does not
        run from a checkout, as in the images CI builds.
        """
        arena_checkout = _find_arena_checkout()
        if arena_checkout is None:
            return cls(
                git_sha=os.environ.get(ARENA_GIT_SHA_ENV_VAR) or UNKNOWN_GIT_STAMP_VALUE,
                git_branch=os.environ.get(ARENA_GIT_BRANCH_ENV_VAR) or UNKNOWN_GIT_STAMP_VALUE,
            )
        return cls(
            git_sha=_run_git(arena_checkout, "rev-parse", "HEAD"),
            git_branch=_run_git(arena_checkout, "branch", "--show-current"),
        )

    @classmethod
    def from_dict(cls, git_stamp: Mapping[str, str]) -> GitStamp:
        """Return the git stamp stored as a JSON object with exactly ``git_sha`` and ``git_branch``."""
        expected_keys = {git_stamp_field.name for git_stamp_field in fields(cls)}
        assert (
            set(git_stamp) == expected_keys
        ), f"git stamp must have exactly the keys {sorted(expected_keys)}, got {sorted(git_stamp)}"
        return cls(**git_stamp)

    def to_dict(self) -> dict[str, str]:
        """Return the git stamp as a JSON-compatible object with ``git_sha`` and ``git_branch``."""
        return asdict(self)


def _find_arena_checkout() -> Path | None:
    """Return the git checkout that directly holds the ``isaaclab_arena`` package, or None when there is none."""
    checkout_directory = Path(isaaclab_arena.__file__).resolve().parent.parent
    # Check for .git rather than asking git for the top level: git would also accept a repository that only encloses
    # an installed package, and a checkout whose git directory is not mounted must record "unknown", not an image's
    # ARENA_GIT_SHA.
    if not (checkout_directory / ".git").exists():
        return None
    return checkout_directory


def _run_git(directory: Path, *git_arguments: str) -> str:
    """Return the output of a git command run in ``directory``, or ``"unknown"`` when git cannot answer."""
    # safe.directory lets git read a checkout owned by another user, such as a host checkout mounted into a
    # container shell that runs as root.
    command = ["git", "-c", "safe.directory=*", "-C", str(directory), *git_arguments]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return UNKNOWN_GIT_STAMP_VALUE
    return completed.stdout.strip() or UNKNOWN_GIT_STAMP_VALUE
