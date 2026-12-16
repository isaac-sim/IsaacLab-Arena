# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Reset events and recorded quantities for Arena variations in MDP2."""

from __future__ import annotations

from dataclasses import dataclass

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp as mdp2_mdp


@dataclass(frozen=True)
class MDP2Variation:
    """A run-time variation in MDP2: the reset event that applies it, and the quantities that record its value."""

    event_name: str
    """Name of the reset event."""

    event: mdp2.Event
    """Reset event that draws the variation's value for every episode and applies it."""

    quantities: dict[str, mdp2.Quantity]
    """Recorded quantities by name, which is also their record column, that hold the value of every episode."""

    default_reset: mdp2.Event | None = None
    """Restore defaults before the variation when earlier reset events do not write those fields."""


def recorded_state(event: str, state: str) -> mdp2.Quantity:
    """Return a quantity that holds the state ``state`` of the event ``event``, which every episode record holds."""

    return mdp2.Quantity(mdp2_mdp.value, inputs={"value": mdp2.term_state(f"events.{event}", state)}, record=True)
