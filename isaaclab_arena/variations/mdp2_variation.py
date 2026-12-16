# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Reset events and recorded quantities for Arena variations in MDP2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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


def recorded_state(event: str, state: str) -> mdp2.Quantity:
    """Return a quantity that holds the state ``state`` of the event ``event``, which every episode record holds."""

    return mdp2.Quantity(mdp2_mdp.value, inputs={"value": mdp2.term_state(f"events.{event}", state)}, record=True)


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
