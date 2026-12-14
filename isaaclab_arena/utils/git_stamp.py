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

UNKNOWN_GIT_STAMP_VALUE = "unknown"
"""Value recorded when the git commit or branch is not known."""

ARENA_GIT_SHA_ENV_VAR = "ARENA_GIT_SHA"
"""Environment variable holding the Arena git commit SHA."""

ARENA_GIT_BRANCH_ENV_VAR = "ARENA_GIT_BRANCH"
"""Environment variable holding the Arena git branch name."""

ARENA_CHECKOUT_DIRECTORY = Path(__file__).resolve().parents[2]
"""Root of the Arena checkout when Arena runs from source."""


@dataclass(frozen=True)
class GitStamp:
    """Arena git commit and branch that produced an Experiment's results."""

    git_sha: str
    """Git commit SHA, or ``"unknown"``."""

    git_branch: str
    """Git branch name, or ``"unknown"``."""

    @classmethod
    def current(cls) -> GitStamp:
        """Return the git commit and branch of the Arena code this process runs.

        When Arena runs from a git checkout, the values are read from that checkout with git, and are ``"unknown"``
        when git cannot read it. Otherwise they come from ``ARENA_GIT_SHA`` and ``ARENA_GIT_BRANCH``, which CI sets in
        the images it builds.
        """
        # A checkout mounted over an image's install is the code that runs, so it wins over the image's variables.
        # Without its own .git, the directory may sit inside another repository, whose commit would be wrong.
        if (ARENA_CHECKOUT_DIRECTORY / ".git").exists():
            return cls(
                git_sha=_read_from_arena_checkout("rev-parse", "HEAD"),
                git_branch=_read_from_arena_checkout("branch", "--show-current"),
            )
        return cls(
            git_sha=os.environ.get(ARENA_GIT_SHA_ENV_VAR) or UNKNOWN_GIT_STAMP_VALUE,
            git_branch=os.environ.get(ARENA_GIT_BRANCH_ENV_VAR) or UNKNOWN_GIT_STAMP_VALUE,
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


def _read_from_arena_checkout(*git_arguments: str) -> str:
    """Return the output of a git command run in the Arena checkout, or ``"unknown"`` when git cannot answer."""
    # safe.directory lets git read a checkout owned by another user, such as a host checkout mounted into a
    # container shell that runs as root.
    command = ["git", "-c", "safe.directory=*", "-C", str(ARENA_CHECKOUT_DIRECTORY), *git_arguments]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return UNKNOWN_GIT_STAMP_VALUE
    return completed.stdout.strip() or UNKNOWN_GIT_STAMP_VALUE
