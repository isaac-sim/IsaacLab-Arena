# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from isaaclab.utils.configclass import configclass

from isaaclab_arena.variations.sampler_base import SamplerBase, SamplerBaseCfg


@configclass
class BernoulliSamplerCfg(SamplerBaseCfg):
    """Config for :class:`BernoulliSampler`."""

    probability: float = 0.5
    """Probability that a draw returns ``True``."""

    def build(self) -> BernoulliSampler:
        return BernoulliSampler(probability=self.probability)


class BernoulliSampler(SamplerBase):
    """Sampler returning independent ``True``/``False`` draws at a fixed probability."""

    def __init__(self, probability: float):
        super().__init__()
        assert 0.0 <= probability <= 1.0, f"probability must be in [0, 1]; got {probability}."
        self.probability = probability

    def validate_samples(self, samples: list[bool]) -> None:
        """Check that every sample is a boolean.

        Args:
            samples: Values to check.
        """
        assert all(isinstance(value, bool) for value in samples), "Bernoulli samples must be booleans."

    def sample_from_mdp2_rng(self, rng: torch.Tensor) -> torch.Tensor:
        from isaaclab_experimental import mdp2

        return (mdp2.uniform(rng, 0.0, 1.0) < self.probability).float()

    @property
    def shape_per_sample(self) -> torch.Size:
        return torch.Size([])

    def serialize_mdp2_sample(self, key: str, values: list[float]) -> bool:
        """Convert the single recorded flag back to a JSON boolean."""
        assert values in ([0.0], [1.0]), f"Invalid Bernoulli sample for variation '{key}'"
        return bool(values[0])

    def sample(self, num_samples: int, env_ids: torch.Tensor | None = None) -> list[bool]:
        """Draw ``num_samples`` independent booleans, ``True`` with probability ``self.probability``.

        Args:
            num_samples: Number of independent samples to draw.
            env_ids: The env ids the drawn values correspond to, forwarded to sample listeners so
                they can attribute values per env. ``None`` when the draw applies to all envs.

        Returns:
            A ``list`` of length ``num_samples`` of booleans.
        """
        assert num_samples >= 0, f"num_samples must be non-negative; got {num_samples}."
        replay_samples = self._get_replay_samples(num_samples, env_ids)
        if replay_samples is None:
            result = (torch.rand(num_samples, generator=self._generator) < self.probability).tolist()
        else:
            self.validate_samples(replay_samples)
            result = replay_samples
        self._notify(result, env_ids)
        return result
