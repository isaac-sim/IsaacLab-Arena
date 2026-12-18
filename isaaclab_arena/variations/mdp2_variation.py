# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Reset events and recorded quantities for Arena variations in MDP2."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp as mdp2_mdp

from isaaclab_arena.variations.bernoulli_sampler import BernoulliSampler
from isaaclab_arena.variations.sampler_base import SamplerBase

if TYPE_CHECKING:
    import torch

    from isaaclab_arena.mdp2.episode_replay import EpisodeReplay
    from isaaclab_arena.variations.variation_base import RunTimeVariationBase


class MDP2VariationRecorder:
    """Reconstruct an episode's replay values from the build snapshot and Lab's terminal quantities."""

    def __init__(self, build_time_samples: dict[str, Any], replay_row_count: int) -> None:
        self._build_time_samples = build_time_samples
        self._replay_row_count = replay_row_count
        self._columns: dict[str, dict[str, mdp2.Quantity]] = {}
        self._events: dict[str, mdp2.Event] = {}
        self._boolean_keys: set[str] = set()

    def register(self, key: str, sampler: SamplerBase, part: mdp2.TaskCfg) -> None:
        """Snapshot each recorded source before callbacks can edit the task in place."""
        columns = {name: deepcopy(term) for name, term in part.quantities.items() if term and term.record}
        assert columns, f"MDP2 variation '{key}' must record its sample"
        self._columns[key] = columns
        for name, event in part.events.items():
            if event is not None:
                # Lab copies sampler instances when building the config. Compare the event's bindings.
                self._events[name] = deepcopy(replace(event, params={}))
        if isinstance(sampler, BernoulliSampler):
            assert len(columns) == 1, f"Bernoulli variation '{key}' must record one flag"
            self._boolean_keys.add(key)

    def validate_task(self, task: mdp2.TaskCfg) -> None:
        """Check that the final task applies and records each sample on its intended target."""
        for name, expected in self._events.items():
            event = task.events.get(name)
            assert (
                event is not None and replace(event, params={}) == expected
            ), f"MDP2 variation reset event '{name}' changed after registration"
        for key, columns in self._columns.items():
            for name, expected in columns.items():
                quantity = task.quantities.get(name)
                assert (
                    quantity is not None and quantity.record
                ), f"MDP2 variation '{key}' requires quantity '{name}' with record=True"
                # A logging tag may change, but the quantity must still read the same sample.
                assert quantity == replace(
                    expected, record=quantity.record
                ), f"MDP2 variation '{key}' requires the original source for quantity '{name}'"

    def episode_fields(self, record: dict[str, Any]) -> dict[str, Any]:
        """Return the variations and optional source index for one completed Lab episode."""
        samples = self._build_time_samples.copy()
        for key, columns in self._columns.items():
            values = [record[name] for name in columns]
            assert all(math.isfinite(value) for value in values), f"Non-finite sample for variation '{key}'"
            if key in self._boolean_keys:
                assert values[0] in (0, 1), f"Invalid Bernoulli sample for variation '{key}'"
                samples[key] = bool(values[0])
            else:
                samples[key] = values
        fields: dict[str, Any] = {"variations": samples}
        if self._replay_row_count:
            # Lab records the outgoing number before resetting the world.
            fields["replay_source_record_index"] = int(record["episode_number"]) % self._replay_row_count
        return fields

    def write_episode_records(self, records: dict[str, torch.Tensor], path: str | Path) -> None:
        """Write completed Lab episodes with replayable variations in completion order.

        Args:
            records: Columns returned by ``env.episode_records()`` for a run with an episode budget.
            path: Destination JSONL file for this build.
        """
        path = Path(path)
        assert path.suffix.lower() == ".jsonl", "Variation replay requires a JSONL file"
        assert len(records["world"]), "No completed MDP2 episodes to record"
        assert not {"variations", "replay_source_record_index"}.intersection(records), "Reserved variation field"
        columns = [column.tolist() for column in records.values()]
        with path.open("w", encoding="utf-8") as stream:
            for values in zip(*columns, strict=True):
                row = dict(zip(records, values, strict=True))
                row.update(self.episode_fields(row))
                stream.write(json.dumps(row, allow_nan=False) + "\n")


def build_runtime_variations_task_cfg(
    runtime_variations: dict[str, RunTimeVariationBase],
    replay: EpisodeReplay,
    variation_recorder: MDP2VariationRecorder | None = None,
) -> mdp2.TaskCfg:
    """Select recorded samples before running the variation reset events in their configured order."""
    parts = []
    for key, variation in runtime_variations.items():
        part = variation.get_mdp2_task_cfg(replay_sample=replay.variation_input(key))
        if variation_recorder is not None:
            variation_recorder.register(key, variation.sampler, part)
        parts.append(part)
    return mdp2.compose(replay.build_sample_selection_task_cfg(), *parts)


def recorded_state(event: str, state: str) -> mdp2.Quantity:
    """Record one reset event state in every episode."""
    # TODO(xyao, 2026-12-18): Use Event.record_state and remove these intermediate quantities
    # once Arena pins a version of Isaac Lab that includes isaac-sim/IsaacLab#9847.
    return mdp2.Quantity(mdp2_mdp.value, inputs={"value": mdp2.term_state(f"events.{event}", state)}, record=True)
