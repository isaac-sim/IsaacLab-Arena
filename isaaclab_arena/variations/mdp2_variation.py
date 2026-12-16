# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""What the MDP2 versions of Arena's variations share: their result, and draws that depend on the episode.

A run-time variation's MDP2 version is a reset event that draws a value for every episode, applies it, and keeps it in
a quantity that the record of every episode holds. As in manager-based environments, an episode's draws depend on the
variation's seed and on the episode's index in the order that episodes start, not on the world that runs it: the k-th
episode draws the same values whatever the number of worlds. Isaac Lab's MDP2 module loads USD, so it is imported only
when an MDP2 version is built, never with the variations.
"""

from __future__ import annotations

import torch
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from isaaclab_arena.utils.random import derive_seed

if TYPE_CHECKING:
    from isaaclab_experimental import mdp2


@dataclass(frozen=True)
class MDP2Variation:
    """A run-time variation in MDP2: the reset event that applies it, and the quantities that record its value."""

    event_name: str
    """Name of the reset event."""

    event: mdp2.Event
    """Reset event that draws the variation's value for every episode and applies it."""

    quantities: dict[str, mdp2.Quantity]
    """Recorded quantities by name, which is also their record column, that hold the value of every episode."""


_UINT32 = 0xFFFFFFFF

_EPISODE_PERIOD = 1 << 24
"""Started episodes after which their count starts over: float32 state holds counts below it exactly."""


def variation_seed(seed: int, key: str) -> int:
    """Return the seed of a variation's draws, derived from the environment's seed and the variation's
    ``<asset_name>.<variation_name>`` key, as manager-based environments seed each variation's generator."""
    return derive_seed(seed, key) & _UINT32


def _hash32(x: torch.Tensor) -> torch.Tensor:
    """Warp's PCG hash, ``rand_pcg``, of ``uint32`` values held in ``int64``."""
    b = (x * 747796405 + 2891336453) & _UINT32
    c = (((b >> ((b >> 28) + 4)) ^ b) * 277803737) & _UINT32
    return (c >> 22) ^ c


def start_episodes(mask: torch.Tensor, started: torch.Tensor) -> torch.Tensor:
    """Return, per world, the index of the episode that a masked world starts, in the order that episodes start, and
    add the started episodes to the count ``started``.

    As in manager-based environments, the episodes that start at the same step take their indices in world order, so
    that an episode's index does not depend on the number of worlds.
    """
    index = started.long() + torch.cumsum(mask.long(), dim=0) - 1
    started.copy_((started + mask.sum()) % _EPISODE_PERIOD)
    return index


def episode_uniform(
    index: torch.Tensor, seed: int, low: float, high: float, shape: tuple[int, ...] = ()
) -> torch.Tensor:
    """Draw uniform samples of shape ``(num_worlds, *shape)`` in ``[low, high)`` from the streams that ``seed`` and
    each world's episode ``index`` key, so that an episode draws the same samples whichever world runs it."""
    from isaaclab_experimental.mdp2.rng import uniform

    return uniform(_hash32((seed + _hash32(index & _UINT32)) & _UINT32), low, high, shape)


def recorded_state(event: str, state: str) -> mdp2.Quantity:
    """Return a quantity that holds the state ``state`` of the event ``event``, which every episode record holds."""
    from isaaclab_experimental import mdp2
    from isaaclab_experimental.mdp2 import mdp as mdp2_mdp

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
