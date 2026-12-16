# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from abc import ABC
from collections.abc import Callable
from typing import Any

from isaaclab.utils.configclass import configclass
from isaaclab_experimental.mdp2.rng import uniform

_UINT32 = 0xFFFFFFFF


def _hash32(x: torch.Tensor) -> torch.Tensor:
    """Warp's PCG hash, ``rand_pcg``, of ``uint32`` values held in ``int64``."""
    b = (x * 747796405 + 2891336453) & _UINT32
    c = (((b >> ((b >> 28) + 4)) ^ b) * 277803737) & _UINT32
    return (c >> 22) ^ c


def episode_uniform(
    index: torch.Tensor, seed: int, low: float, high: float, shape: tuple[int, ...] = ()
) -> torch.Tensor:
    """Draw uniform samples of shape ``(num_worlds, *shape)`` in ``[low, high)`` from the streams that ``seed`` and
    each world's episode ``index`` key, so that an episode draws the same samples whichever world runs it."""
    return uniform(_hash32((seed + _hash32(index & _UINT32)) & _UINT32), low, high, shape)


@configclass
class SamplerBaseCfg:
    """Marker configclass for any sampler cfg.

    Concrete subclasses override :meth:`build` to return their live sampler.
    """

    def build(self) -> SamplerBase:
        """Return the live :class:`SamplerBase` described by this cfg."""
        raise NotImplementedError(
            f"{type(self).__name__}.build() is not implemented; every concrete SamplerBaseCfg "
            "subclass must provide a build() that returns its live sampler."
        )


class SamplerBase(ABC):
    """Base class shared by every sampler family."""

    def __init__(self) -> None:
        self._listeners: list[Callable[[Any, torch.Tensor | None], None]] = []
        self._replay_sampler: Callable[[int, torch.Tensor | None], list[Any] | None] | None = None
        self._generator: torch.Generator | None = None

    def set_generator(self, generator: torch.Generator | None) -> None:
        """Set the generator for random draws; ``None`` draws from torch's global random state."""
        self._generator = generator

    def sample_for_episodes(self, episode_index: torch.Tensor, seed: int) -> torch.Tensor:
        """Draw one sample per world for the episode that each world runs, keyed by ``seed`` and the episode's index.

        The same seed and index always draw the same sample, and the draw stays on the device of ``episode_index``
        without reading host data, so that a CUDA graph can capture it.

        Args:
            episode_index: Index of each world's episode, in the order that episodes start.
            seed: Seed of the draws.

        Returns:
            Samples as floats, one row per world.
        """
        raise NotImplementedError(f"{type(self).__name__} does not draw per episode yet.")

    def validate_samples(self, samples: Any) -> None:
        """Check supplied values without drawing samples, changing state, or notifying listeners.

        Samplers used for variation replay must implement this method.

        Args:
            samples: Values to check, one entry per sample.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement validate_samples() for variation replay.")

    def set_replay_sampler(
        self,
        replay_sampler: Callable[[int, torch.Tensor | None], list[Any] | None] | None,
    ) -> None:
        """Set an optional callable that supplies recorded sample rows.

        The replay sampler receives the requested sample count and environment ids.
        Returning ``None`` keeps normal random sampling; returning rows replaces
        the random draw while preserving the sampler's public output type.
        """
        self._replay_sampler = replay_sampler

    def _get_replay_samples(self, num_samples: int, env_ids: torch.Tensor | None) -> list[Any] | None:
        """Return recorded rows for this draw, or ``None`` for live sampling."""
        if self._replay_sampler is None:
            return None
        rows = self._replay_sampler(num_samples, env_ids)
        if rows is not None:
            assert (
                len(rows) == num_samples
            ), f"Replay sampler returned {len(rows)} rows for a {num_samples}-sample draw."
        return rows

    def add_listener(self, listener: Callable[[Any, torch.Tensor | None], None]) -> None:
        """Register ``listener``, called as ``listener(sample, env_ids)`` for every sample drawn."""
        self._listeners.append(listener)

    def _notify(self, sample: Any, env_ids: torch.Tensor | None = None) -> None:
        """Forward ``sample`` (and the ``env_ids`` it was drawn for) to every registered listener.

        ``env_ids`` is the per-env id tensor/sequence the sample's rows correspond to, or ``None``
        when the single sample applies to all envs (e.g. a build-time draw).
        """
        for listener in self._listeners:
            listener(sample, env_ids)
