# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from abc import ABC
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from isaaclab.utils.configclass import configclass

if TYPE_CHECKING:
    import torch

    from isaaclab_experimental import mdp2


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

    # TODO(xyao, 2026-12-16): Use Lab's mdp.variation to draw, record and replay samples once it can pass
    # its value to a separate event that applies the sample.
    def sample_from_mdp2_rng(self, rng: torch.Tensor) -> torch.Tensor:
        """Draw one sample per world from an MDP2 term's random streams on the device.

        Args:
            rng: Per-world streams supplied by Isaac Lab to a term with ``random=True``.

        Returns:
            Samples as floats, one row per world.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support MDP2 random streams.")

    @property
    def shape_per_sample(self) -> torch.Size:
        """Shape of one draw, excluding the world dimension, for samplers that support MDP2 recording."""
        raise NotImplementedError(f"{type(self).__name__} does not support MDP2 recording.")

    def serialize_mdp2_sample(self, key: str, values: list[float]) -> Any:
        """Return one episode's sample in the JSON format used for replay.

        Args:
            key: Variation name for validation errors.
            values: Recorded components in sampler order.
        """
        assert all(math.isfinite(value) for value in values), f"Non-finite sample for variation '{key}'"
        return values

    def mdp2_reset_event(
        self,
        apply: Callable[..., None],
        replay_sample: mdp2.FieldSelector | None,
        *,
        state: dict[str, mdp2.State],
        init: Callable | None = None,
        inputs: dict[str, mdp2.FieldSelector | mdp2.SubsetSelector | mdp2.Entity] | None = None,
        outputs: dict[str, mdp2.FieldSelector | mdp2.Entity] | None = None,
        params: dict[str, Any] | None = None,
    ) -> mdp2.Event:
        """Build a reset event that applies one sample per world.

        Args:
            apply: Hook receiving the reset mask, a sample of shape (worlds, components) and the event
                arguments. Accept unused arguments such as the term cache with ``**_``.
            replay_sample: Recorded sample field, or None to draw from the event's Isaac Lab random stream.
            state: Per-event buffers.
            init: Optional startup hook.
            inputs: Fields the event reads.
            outputs: Fields or entities the event writes.
            params: Parameters for the event hooks.
        """
        from isaaclab_experimental import mdp2

        if replay_sample is None:
            term = mdp2.Term(torch=_draw_and_apply, random=True, state=state, init=init)
            params = {**(params or {}), "sampler": self, "apply": apply}
        else:
            term = mdp2.Term(torch=apply, state=state, init=init)
            inputs = {**(inputs or {}), "sample": replay_sample}
        return mdp2.Event(term, inputs=inputs or {}, outputs=outputs or {}, params=params or {})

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


def _draw_and_apply(
    mask: torch.Tensor, rng: torch.Tensor, sampler: SamplerBase, apply: Callable[..., None], **kwargs: Any
) -> None:
    """Give live draws the same (worlds, components) layout as replay tables, including scalar flags."""
    sample = sampler.sample_from_mdp2_rng(rng)
    apply(mask=mask, sample=sample.reshape(sample.shape[0], -1), **kwargs)
