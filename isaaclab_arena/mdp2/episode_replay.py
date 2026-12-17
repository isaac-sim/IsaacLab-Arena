# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Replay variation samples and scene poses by Isaac Lab episode number."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab_experimental import mdp2

if TYPE_CHECKING:
    from collections.abc import Sequence

    from isaaclab_experimental.envs import MDP2RLEnv

    from isaaclab_arena.variations.recorded_variation_samples import EpisodeVariationRecord

REPLAY_EVENT = "arena_episode_replay"


def bind_episode_numbers(env: MDP2RLEnv) -> None:
    """Give the replay event a view of the episode numbers that Isaac Lab updates before reset events."""
    # Episode numbers belong to MDPState and have no FieldSelector. Bind the tensor itself so captured
    # resets and explicit reset(seed=..., options={"episode_number": ...}) use the same device buffer.
    env.state.caches[f"events.{REPLAY_EVENT}"]["episode_number"] = env.state.episode_number.torch


class EpisodeReplay:
    """Collect the tables read by a single reset event, in JSONL row order."""

    def __init__(self, records: Sequence[EpisodeVariationRecord]) -> None:
        self._records = records
        self.tables: dict[str, torch.Tensor] = {}

    def variation_input(self, key: str) -> mdp2.FieldSelector | None:
        """Return a recorded sample input, or None to keep this variation live."""
        # Validation guarantees that each recorded key occurs in every row.
        if not self._records or key not in self._records[0].runtime_samples:
            return None
        values = [record.runtime_samples[key] for record in self._records]
        return self.add_table(torch.tensor(values, dtype=torch.float32).reshape(len(values), -1))

    def add_table(self, table: torch.Tensor) -> mdp2.FieldSelector:
        """Return the per-world input for a table whose first dimension indexes recorded episodes."""
        assert len(table) == len(self._records), "All replay tables must have one row per episode"
        name = f"sample_{len(self.tables)}"
        self.tables[name] = table
        return mdp2.term_state(f"events.{REPLAY_EVENT}", name)

    def event(self) -> mdp2.Event:
        """Select the same recorded episode for placement and all replayed variations."""
        state = {name: mdp2.State(("worlds", *table.shape[1:]), persistent=True) for name, table in self.tables.items()}
        return mdp2.Event(
            mdp2.Term(torch=_select_samples, init=_load_tables, state=state),
            # Lab clears episode lengths when it assigns episode numbers. Declare that dependency so
            # Warp cannot move this hook ahead of the reset kernel and read the previous episode.
            inputs={"episode_length": mdp2.episode_length},
            params={"tables": self.tables, "num_rows": len(self._records)},
        )


def _load_tables(ctx: mdp2.TermContext, tables: dict[str, torch.Tensor], **_) -> None:
    """Copy the validated tables to the simulation device once before graph capture."""
    for name, table in tables.items():
        ctx.cache[name] = table.to(ctx.state[name].device)


def _select_samples(
    mask: torch.Tensor,
    episode_length: torch.Tensor,
    cache: dict[str, torch.Tensor],
    tables: dict[str, torch.Tensor],
    num_rows: int,
    **samples: torch.Tensor,
) -> None:
    """Cycle through the recording in episode start order, including across partial resets."""
    # Continuing worlds keep their episode numbers, so looking up every world also preserves their samples.
    rows = cache["episode_number"].long() % num_rows
    for name in tables:
        samples[name].copy_(cache[name][rows])
