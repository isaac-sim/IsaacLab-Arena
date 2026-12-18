# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Reset events and recorded quantities for Arena variations in MDP2."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp as mdp2_mdp

if TYPE_CHECKING:
    from isaaclab_arena.mdp2.episode_replay import EpisodeReplay
    from isaaclab_arena.variations.variation_base import RunTimeVariationBase


def build_runtime_variations_task_cfg(
    runtime_variations: dict[str, RunTimeVariationBase], replay: EpisodeReplay
) -> mdp2.TaskCfg:
    """Select recorded samples before running the variation reset events in their configured order."""
    parts = []
    for key, variation in runtime_variations.items():
        part = variation.get_mdp2_task_cfg(replay_sample=replay.variation_input(key))
        parts.append(part)
    return mdp2.compose(replay.build_sample_selection_task_cfg(), *parts)


def recorded_state(event: str, state: str) -> mdp2.Quantity:
    """Return a quantity that holds the state ``state`` of the event ``event``, which every episode record holds."""

    return mdp2.Quantity(mdp2_mdp.value, inputs={"value": mdp2.term_state(f"events.{event}", state)}, record=True)


def replay_inputs(sample: mdp2.FieldSelector | None) -> dict[str, mdp2.FieldSelector]:
    """Bind a recorded sample when replaying a variation."""
    return {} if sample is None else {"replay_sample": sample}
