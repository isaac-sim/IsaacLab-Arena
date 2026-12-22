# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build, write and read episode results in Arena's JSONL format."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any


def episode_record(
    *,
    job_name: str,
    env_id: int,
    episode_in_env: int,
    seed: int | None,
    success: bool | None,
    episode_length: int,
    language_instruction: str | None,
) -> dict[str, Any]:
    """Build the fields common to every completed episode. An unknown outcome is stored as null."""
    return {
        "job_name": job_name,
        "env_id": env_id,
        "episode_in_env": episode_in_env,
        "seed": seed,
        "success": success,
        "episode_length": episode_length,
        "language_instruction": language_instruction,
        "timestamp": datetime.datetime.now().isoformat(),
    }


def append_episode_record(path: Path, record: dict[str, Any]) -> None:
    """Persist a completed episode immediately so interrupted runs retain their results."""
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")


def read_episode_records(path: str | Path) -> list[dict[str, Any]]:
    """Read nonempty JSON object records, rejecting malformed input and duplicate keys."""
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                record = json.loads(raw_line, object_pairs_hook=_unique_json_mapping)
                assert isinstance(record, dict), "Expected a JSON object"
            except (AssertionError, json.JSONDecodeError) as error:
                raise AssertionError(f"{path}, line {line_number}: {error}") from error
            records.append(record)
    return records


def _unique_json_mapping(items: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate JSON keys instead of silently replacing values."""
    result = dict(items)
    assert len(result) == len(items), "Duplicate key in JSON object"
    return result
