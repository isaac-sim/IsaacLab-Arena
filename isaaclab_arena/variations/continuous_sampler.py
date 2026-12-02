# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from abc import abstractmethod
from dataclasses import MISSING

from isaaclab.utils.configclass import configclass

from isaaclab_arena.variations.sampler_base import SamplerBase, SamplerBaseCfg


@configclass
class ContinuousSamplerCfg(SamplerBaseCfg):
    """Config for ContinuousSampler."""

    distribution: str = MISSING
    """Name of the sampler's distribution, such as ``"uniform"``. Each concrete subclass sets its own name. In a
    variation override, ``<variation>.sampler_cfg.distribution=<name>`` selects the sampler with that name."""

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
            result = torch.as_tensor(replay_samples, dtype=torch.float32).reshape(num_samples, *self.shape_per_sample)
        self._notify(result, env_ids)
        return result

    def check_numeric_sample_shape(self, shape_per_sample: tuple[int, ...], cfg_path: str) -> None:
        assert tuple(self.shape_per_sample) == tuple(shape_per_sample), (
            f"'{cfg_path}' draws samples of shape {tuple(self.shape_per_sample)}; it needs samples of shape"
            f" {tuple(shape_per_sample)}."
        )

    @abstractmethod
    def _sample(self, num_samples: int) -> torch.Tensor:
        """Draw ``num_samples`` values from ``self._generator`` as a ``(num_samples, *shape_per_sample)`` tensor."""
        ...

    @property
    @abstractmethod
    def shape_per_sample(self) -> torch.Size:
        """Shape of a single sample."""
        ...
