# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Read and write episode-result JSONL records."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    from collections.abc import Callable

    from isaaclab_arena.relations.runtime.placement_sampler import PlacementSample
    from isaaclab_arena.variations.mdp2_variation import MDP2VariationRecorder


def write_mdp2_episode_records(
    records: dict[str, torch.Tensor],
    path: str | Path,
    variation_recorder: MDP2VariationRecorder | None = None,
    placement_for_episode: Callable[[int], PlacementSample] | None = None,
) -> None:
    """Write completed Lab episodes in completion order, replacing the file only after all rows succeed.

    Args:
        records: Columns returned by ``env.episode_records()`` for a run with an episode budget.
        path: Destination JSONL file for this build.
        variation_recorder: The builder's recorder for adding replayable variation samples, if enabled.
        placement_for_episode: Lookup from ``record_mdp2_placements`` for adding each episode's starting layout.
    """
    path = Path(path)
    assert path.suffix.lower() == ".jsonl", "Variation replay requires a JSONL file"
    count = len(records["world"])
    assert count, "No completed MDP2 episodes to record"
    assert all(len(column) == count for column in records.values()), "Episode columns have different lengths"
    if variation_recorder is not None:
        assert not {"variations", "replay_source_record_index"}.intersection(records), "Reserved variation field"

    if placement_for_episode is not None:
        assert "episode_number" in records, "Placement recording requires episode numbers"
        assert "placement" not in records, "Reserved placement field"

    # Keep the temporary file on the destination filesystem for an atomic rename.
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        with temporary.open("w", encoding="utf-8") as stream:
            # Bound host memory when Lab holds a large episode budget on the device.
            batch_size = 1024
            for start in range(0, count, batch_size):
                columns = [column[start : start + batch_size].tolist() for column in records.values()]
                for values in zip(*columns, strict=True):
                    row = dict(zip(records, values, strict=True))
                    if variation_recorder is not None:
                        row.update(variation_recorder.episode_fields(row))
                    if placement_for_episode is not None:
                        row["placement"] = placement_for_episode(int(row["episode_number"])).to_record()
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
        temporary.replace(path)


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
