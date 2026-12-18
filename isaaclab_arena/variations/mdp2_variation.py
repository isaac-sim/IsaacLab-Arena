# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Reset events and recorded quantities for Arena variations in MDP2."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp as mdp2_mdp

from isaaclab_arena.variations.bernoulli_sampler import BernoulliSampler
from isaaclab_arena.variations.sampler_base import SamplerBase

if TYPE_CHECKING:
    from isaaclab_arena.mdp2.episode_replay import EpisodeReplay
    from isaaclab_arena.variations.variation_base import RunTimeVariationBase


class MDP2VariationRecorder:
    """Reconstruct an episode's replay values from the build snapshot and Lab's terminal quantities."""

    def __init__(self, build_time_samples: dict[str, Any], replay_row_count: int) -> None:
        self._build_time_samples = deepcopy(build_time_samples)
        self._replay_row_count = replay_row_count
        self._columns: dict[str, tuple[str, ...]] = {}
        self._boolean_keys: set[str] = set()

    def register(self, key: str, sampler: SamplerBase, part: mdp2.TaskCfg) -> None:
        """Keep the recorded quantity names in sample component order."""
        columns = tuple(name for name, term in part.quantities.items() if term and term.record)
        assert columns, f"MDP2 variation '{key}' must record its sample"
        self._columns[key] = columns
        if isinstance(sampler, BernoulliSampler):
            assert len(columns) == 1, f"Bernoulli variation '{key}' must record one flag"
            self._boolean_keys.add(key)

    def episode_fields(self, record: dict[str, Any]) -> dict[str, Any]:
        """Return the variations and optional source index for one completed Lab episode."""
        samples = deepcopy(self._build_time_samples)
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


def validate_variation_task(key: str, expected: mdp2.TaskCfg, task: mdp2.TaskCfg) -> None:
    """Check the event targets and sample sources declared by a variation after the environment callback."""
    for name, source in expected.events.items():
        if source is None:
            continue
        event = task.events.get(name)
        assert event is not None, f"MDP2 variation '{key}' requires reset event '{name}'"
        # Lab copies live samplers. Keep the variation's own parameters, including camera_name and the apply hook.
        params = dict(event.params)
        if "sampler" in source.params and "sampler" in params:
            params["sampler"] = source.params["sampler"]
        assert (
            replace(event, params=params) == source
        ), f"MDP2 variation reset event '{name}' changed after registration"
    for name, source in expected.quantities.items():
        if source is None or not source.record:
            continue
        quantity = task.quantities.get(name)
        assert (
            quantity is not None and quantity.record
        ), f"MDP2 variation '{key}' requires quantity '{name}' with record=True"
        # A logging tag may change, but the quantity must still read the same sample.
        assert quantity == replace(
            source, record=quantity.record
        ), f"MDP2 variation '{key}' requires the original source for quantity '{name}'"


def build_runtime_variation_tasks(
    runtime_variations: dict[str, RunTimeVariationBase],
    replay: EpisodeReplay,
    variation_recorder: MDP2VariationRecorder | None = None,
) -> dict[str, mdp2.TaskCfg]:
    """Build each variation's reset event and recorded quantities in configured order."""
    parts = {}
    for key, variation in runtime_variations.items():
        part = variation.get_mdp2_task_cfg(replay_sample=replay.variation_input(key))
        if variation_recorder is not None:
            variation_recorder.register(key, variation.sampler, part)
        parts[key] = part
    return parts


def recorded_state(event: str, state: str) -> mdp2.Quantity:
    """Record one reset event state in every episode."""
    # TODO(xyao, 2026-12-18): Use Event.record_state and remove these intermediate quantities
    # once Arena pins a version of Isaac Lab that includes isaac-sim/IsaacLab#9847.
    return mdp2.Quantity(mdp2_mdp.value, inputs={"value": mdp2.term_state(f"events.{event}", state)}, record=True)
