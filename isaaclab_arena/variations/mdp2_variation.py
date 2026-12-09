# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What the MDP2 versions of Arena's variations share: their result, and draws that depend on the episode.

A run-time variation's MDP2 version is a reset event that draws a value for every episode, applies it, and keeps it in
a quantity that the record of every episode holds. As in manager-based environments, an episode's draws depend on the
variation's seed and on the episode's index in the order that episodes start, not on the world that runs it: the k-th
episode draws the same values whatever the number of worlds. To replay recorded episodes, an event takes recorded
values instead, in the same order: the k-th episode to start takes the k-th recorded value.
"""

from __future__ import annotations

import torch
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import State, TermContext
from isaaclab_experimental.mdp2 import mdp as mdp2_mdp

from isaaclab_arena.utils.random import derive_seed


@dataclass(frozen=True)
class MDP2Variation:
    """A run-time variation in MDP2: the reset event that applies it, the quantities that record its value, and the
    record columns that hold the value."""

    event_name: str
    """Name of the reset event."""

    event: mdp2.Event
    """Reset event that draws the variation's value for every episode, or takes the next recorded value, and
    applies it."""

    quantities: dict[str, mdp2.Quantity]
    """Recorded quantities by name, which is also their record column: those that hold the value of every episode,
    and, when the variation replays recorded values, ``replay_row``."""

    value_columns: tuple[str, ...]
    """Record columns that hold the value of each episode, one per element of the value."""

    to_sample: Callable[..., Any]
    """Converts the recorded values of an episode, one per value column, into the sample that Arena's episode
    results hold for the variation."""

    replay_row: str | None = None
    """Recorded quantity, and record column, that holds the row of the recorded value that each episode took, when the
    variation replays recorded values, or None."""


_UINT32 = 0xFFFFFFFF

_EPISODE_PERIOD = 1 << 24
"""Started episodes after which their count starts over: float32 state holds counts below it exactly."""


def variation_seed(seed: int, key: str) -> int:
    """Return the seed of a variation's draws, derived from the environment's seed and the variation's
    ``<asset_name>.<variation_name>`` key, as manager-based environments seed each variation's generator."""
    return derive_seed(seed, key) & _UINT32


def start_episodes(mask: torch.Tensor, started: torch.Tensor) -> torch.Tensor:
    """Return, per world, the index of the episode that a masked world starts, in the order that episodes start, and
    add the started episodes to the count ``started``.

    As in manager-based environments, the episodes that start at the same step take their indices in world order, so
    that an episode's index does not depend on the number of worlds.
    """
    index = started.long() + torch.cumsum(mask.long(), dim=0) - 1
    started.copy_((started + mask.sum()) % _EPISODE_PERIOD)
    return index


def replay_rows(mask: torch.Tensor, num_rows: int, row: torch.Tensor, taken: torch.Tensor) -> torch.Tensor:
    """Return the rows of a table of ``num_rows`` that the masked worlds take, and keep each one's row in ``row``.

    The resets take the rows in order, from the first again once all were taken, and worlds that reset at the same step
    take them in world order, as manager-based environments assign recorded episodes, so that the k-th episode to start
    takes row k whatever the number of worlds. ``taken`` counts the rows taken so far.
    """
    rank = torch.cumsum(mask.long(), dim=0) - 1
    rows = (taken.long() + rank) % num_rows
    row.copy_(torch.where(mask, rows.float(), row))
    # Modulo the table, so that the count stays exact in float32.
    taken.copy_((taken + mask.sum()) % num_rows)
    return rows


def replay_row_quantity(event: str) -> str:
    """Return the name of the recorded quantity that holds the row of the recorded value that each episode of a
    replaying variation event took."""
    return f"{event}_row"


def recorded_state(event: str, state: str) -> mdp2.Quantity:
    """Return a quantity that holds the state ``state`` of the event ``event``, which every episode record holds."""

    return mdp2.Quantity(mdp2_mdp.value, inputs={"value": mdp2.term_state(f"events.{event}", state)}, record=True)


def recorded_quantities(event: str, values: dict[str, str], replay: bool) -> dict[str, mdp2.Quantity]:
    """Return the recorded quantities of a variation event: ``values`` maps each quantity that holds its value to the
    event's state that holds it, and, when the event replays, ``replay_row_quantity()`` holds its row."""
    quantities = {name: recorded_state(event, state) for name, state in values.items()}
    if replay:
        quantities[replay_row_quantity(event)] = recorded_state(event, "row")
    return quantities


def replay_state() -> dict[str, State]:
    """Return the state of a variation event that draws or replays: the count of started episodes, whose indices key
    the draws, the table of recorded values, the row that each world's episode took, and the count of rows taken."""

    return {
        "started": State((1,), persistent=True),
        "table": State(("num_values",), persistent=True),
        "row": State(persistent=True),
        "taken": State((1,), persistent=True),
    }


def replay_params(replay_values: Sequence[float] | None, width: int = 1) -> dict[str, Any]:
    """Return the params of a variation event that replays ``replay_values``, ``width`` values per recorded sample side
    by side, or that draws its values when there are none."""
    values = tuple(map(float, replay_values or ()))
    assert replay_values is None or values, "Replaying a variation needs at least one recorded value"
    assert len(values) % width == 0, f"Recorded values must come {width} per sample"
    # The table has one row when the event draws its values, as a state cannot be empty.
    return {"values": values, "num_values": max(len(values) // width, 1)}


def fill_replay_table(ctx: TermContext, values: tuple[float, ...] = (), **_) -> None:
    """Fill the table of recorded values, row by row."""
    if values:
        table = ctx.state["table"]
        table.copy_(torch.tensor(values, dtype=torch.float32).reshape(table.shape))


def assert_newton_cameras_render(light: Any, variation: str) -> None:
    """Assert that the Newton Warp cameras of MDP2 environments render a light, so that a variation of the light shows.

    Newton Warp cameras render one distant light, and dome lights without a texture as ambient light, all shared by the
    worlds. They ignore other kinds of lights, the lights of each world, and dome lights with an HDR texture, whose
    color and intensity they then ignore too.

    Args:
        light: The light that the variation changes, an Arena light asset.
        variation: The variation, to name in the error.
    """
    import isaaclab.sim as sim_utils

    spawner_cfg, prim_path = light.spawner_cfg, light.prim_path or ""
    reason = None
    if "{ENV_REGEX_NS}" in prim_path or prim_path.startswith("/World/envs/"):
        reason = "they ignore the lights of each world"
    elif isinstance(spawner_cfg, sim_utils.DomeLightCfg):
        if spawner_cfg.texture_file:
            reason = "they ignore a dome light with an HDR texture, its color and intensity included"
    elif not isinstance(spawner_cfg, sim_utils.DistantLightCfg):
        reason = f"they render dome and distant lights only, not a {type(spawner_cfg).__name__}"
    assert reason is None, (
        f"{variation} cannot vary the light '{light.name}' in MDP2 environments: Newton Warp cameras render them, and"
        f" {reason}."
    )
