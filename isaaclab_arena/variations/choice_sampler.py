# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from dataclasses import field
from typing import Any, TypeVar

from isaaclab.utils.configclass import configclass

from isaaclab_arena.variations.categorical_sampler import CategoricalSampler
from isaaclab_arena_relations.runtime.sampler_base import SamplerBaseCfg

T = TypeVar("T")


@configclass
class ChoiceSamplerCfg(SamplerBaseCfg):
    """Config for ChoiceSampler."""

    choices: list[Any] = field(default_factory=list)
    """Allowed values in order; repeated values retain their sampling weight."""

    def build(self) -> ChoiceSampler:
        return ChoiceSampler(self.choices)


class ChoiceSampler(CategoricalSampler[T]):
    """Uniform sampler returning items drawn from its configured ``choices`` sequence."""

    def sample(self, num_samples: int, env_ids: torch.Tensor | None = None) -> list[T]:
        """Draw ``num_samples`` items from ``choices``.

        Args:
            num_samples: Number of independent samples to draw, typically the
                number of environments we're drawing a sample for.
            env_ids: The env ids the drawn items correspond to, forwarded to sample listeners so
                they can attribute values per env. ``None`` when the draw applies to all envs.

        Returns:
            A ``list`` of length ``num_samples`` of items drawn from ``choices``.
        """
        assert num_samples >= 0, f"num_samples must be non-negative; got {num_samples}."
        assert len(self.choices) >= 1, "ChoiceSampler requires a non-empty 'choices' sequence."
        replay_samples = self._get_replay_samples(num_samples, env_ids)
        if replay_samples is not None:
            self.validate_samples(replay_samples)
            result = replay_samples
        else:
            indices = torch.randint(low=0, high=len(self.choices), size=(num_samples,), generator=self._generator)
            result = [self.choices[int(index)] for index in indices]
        self._notify(result, env_ids)
        return result
