# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from abc import abstractmethod
from typing import Any

from isaaclab.utils.configclass import configclass

from isaaclab_arena.variations.sampler_base import SamplerBase, SamplerBaseCfg


@configclass
class ContinuousSamplerCfg(SamplerBaseCfg):
    """Config for ContinuousSampler."""

    def build(self) -> ContinuousSampler:
        """Return the live ContinuousSampler described by this cfg."""
        raise NotImplementedError(
            f"{type(self).__name__}.build() is not implemented; every concrete ContinuousSamplerCfg "
            "subclass must provide a build() that returns its live ContinuousSampler."
        )


class ContinuousSampler(SamplerBase):
    """Draws continuous numeric values from a fixed-shape distribution.

    Concrete subclasses implement ``_sample`` to return a tensor of shape
    ``(num_samples, *shape_per_sample)``.
    """

    def guarantees_minimum(self, minimum: float) -> bool:
        """Return whether every sample is guaranteed to be at least ``minimum`` in every dimension."""
        return False

    def validate_samples(self, samples: list[Any] | torch.Tensor) -> None:
        """Check that numeric samples fit the configured per-sample shape.

        Args:
            samples: Numeric values, one entry per sample.
        """
        self._samples_to_tensor(samples)

    def _samples_to_tensor(self, samples: list[Any] | torch.Tensor) -> torch.Tensor:
        """Convert values to a float32 tensor with the configured per-sample shape."""
        return torch.as_tensor(samples, dtype=torch.float32).reshape(len(samples), *self.shape_per_sample)

    def sample(self, num_samples: int, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Draw ``num_samples`` values from this distribution.

        Args:
            num_samples: Number of independent samples to draw, typically the
                number of environments we're drawing a sample for.
            env_ids: The env ids the drawn rows correspond to, forwarded to sample listeners so
                they can attribute values per env. ``None`` when the draw applies to all envs.

        Returns:
            A tensor of shape ``(num_samples, *shape_per_sample)``.
        """
        assert num_samples >= 0, f"num_samples must be non-negative; got {num_samples}."
        replay_samples = self._get_replay_samples(num_samples, env_ids)
        if replay_samples is None:
            result = self._sample(num_samples)
        else:
            self.validate_samples(replay_samples)
            result = self._samples_to_tensor(replay_samples)
        self._notify(result, env_ids)
        return result

    @abstractmethod
    def _sample(self, num_samples: int) -> torch.Tensor:
        """Draw ``num_samples`` values from ``self._generator`` as a ``(num_samples, *shape_per_sample)`` tensor."""
        ...

    @property
    @abstractmethod
    def shape_per_sample(self) -> torch.Size:
        """Shape of a single sample."""
        ...
