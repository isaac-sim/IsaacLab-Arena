# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Recording and replay of Arena variations in MDP2."""

from __future__ import annotations

import torch
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import State, Term, TermContext
from isaaclab_experimental.mdp2 import mdp as mdp2_mdp

if TYPE_CHECKING:
    from isaaclab_arena.variations.variation_base import RunTimeVariationBase
    from isaaclab_arena.variations.variation_replay_scheduler import VariationReplayScheduler

_REPLAY_EVENT = "variation_replay"
REPLAY_ROW = "variation_replay_row"


@dataclass(frozen=True)
class MDP2VariationRecord:
    """How to read a variation's sample from an episode record."""

    value_columns: tuple[str, ...]
    """Recorded quantities in sample order."""

    to_sample: Callable[[list[float]], Any]
    """Convert the components to the sampler's JSON representation."""


def recorded_state(event: str, state: str) -> mdp2.Quantity:
    """Return a quantity that holds the state ``state`` of the event ``event``, which every episode record holds."""

    return mdp2.Quantity(mdp2_mdp.value, inputs={"value": mdp2.term_state(f"events.{event}", state)}, record=True)


def replay_inputs(sample: mdp2.FieldSelector | None) -> dict[str, mdp2.FieldSelector]:
    """Bind a recorded sample when replaying a variation."""
    return {} if sample is None else {"replay_sample": sample}


def build_variation_configs(
    variations: dict[str, RunTimeVariationBase], scheduler: VariationReplayScheduler | None
) -> tuple[list[mdp2.TaskCfg], dict[str, MDP2VariationRecord]]:
    """Build reset events and the mapping from episode record columns to variation samples.

    Args:
        variations: Enabled run-time variations by key, in reset order.
        scheduler: Validated replay source, or None for live draws.
    """
    records = scheduler.variation_record.episode_records if scheduler is not None else []
    tables = {}
    configs = []
    recordings = {}
    for key, variation in variations.items():
        # Validation guarantees that a recorded key occurs in every row. Other variations still draw live.
        sample = None
        if records and key in records[0].runtime_samples:
            field = f"sample_{len(tables)}"
            values = [record.runtime_samples[key] for record in records]
            tables[field] = torch.tensor(values, dtype=torch.float32).reshape(len(records), -1)
            sample = mdp2.term_state(f"events.{_REPLAY_EVENT}", field)
        cfg = variation.get_mdp2_task_cfg(replay_sample=sample)
        configs.append(cfg)
        recordings[key] = MDP2VariationRecord(tuple(cfg.quantities), variation.mdp2_sample_from_values)

    if scheduler is not None:
        replay = _replay_config(tables, len(records), scheduler.variation_record.has_placement_samples)
        configs.insert(0, replay)
    return configs, recordings


def _replay_config(tables: dict[str, torch.Tensor], num_rows: int, replay_placement: bool) -> mdp2.TaskCfg:
    """Select one source row per episode for all recorded variations, after placement."""
    from isaaclab_arena.mdp2.placement import LAYOUT_EVENT_NAME

    inputs = {}
    state = {"row": State(persistent=True)}
    if replay_placement:
        inputs["layout_row"] = mdp2.term_state(f"events.{LAYOUT_EVENT_NAME}", "row")
    else:
        state["next_row"] = State((1,), persistent=True)
    for name, table in tables.items():
        state[name] = State(("worlds", table.shape[1]), persistent=True)
    event = mdp2.Event(
        Term(torch=_replay_samples, init=_init_replay_tables, state=state),
        inputs=inputs,
        params={"tables": tables, "num_rows": num_rows},
    )
    return mdp2.TaskCfg(events={_REPLAY_EVENT: event}, quantities={REPLAY_ROW: recorded_state(_REPLAY_EVENT, "row")})


def _init_replay_tables(ctx: TermContext, tables: dict[str, torch.Tensor], **_) -> None:
    """Copy validated sample tables to the simulation device once, before graph capture."""
    for name, table in tables.items():
        ctx.cache[name] = table.to(ctx.state["row"].device)


def _replay_samples(
    mask: torch.Tensor,
    cache: dict[str, torch.Tensor],
    row: torch.Tensor,
    num_rows: int,
    tables: dict[str, torch.Tensor],
    layout_row: torch.Tensor | None = None,
    next_row: torch.Tensor | None = None,
    **samples: torch.Tensor,
) -> None:
    """Use the placement scheduler's row, or cycle through the file in reset order without recorded placement."""
    if layout_row is not None:
        row.copy_(layout_row)
    else:
        assert next_row is not None
        indices = next_row.long() + mask.long().cumsum(0) - 1
        row.copy_(torch.where(mask, (indices % num_rows).float(), row))
        next_row.copy_((next_row.long() + mask.sum()) % num_rows)
    rows = row.long()
    for name in tables:
        samples[name].copy_(cache[name][rows])
