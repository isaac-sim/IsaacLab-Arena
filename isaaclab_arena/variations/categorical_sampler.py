# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence
from typing import Generic, TypeVar

from isaaclab_arena_relations.runtime.sampler_base import SamplerBase

T = TypeVar("T")


class CategoricalSampler(SamplerBase, Generic[T]):
    """Own an ordered pool of allowed values and validate samples against it."""

    def __init__(self, choices: Sequence[T]):
        super().__init__()
        self.set_choices(choices)

    @property
    def choices(self) -> tuple[T, ...]:
        """Allowed values in order, including repetitions."""
        return self._choices

    def set_choices(self, choices: Sequence[T]) -> None:
        """Replace the allowed values without drawing samples or changing sampler bindings.

        Args:
            choices: Pool to copy. Empty pools are allowed until sampling or validation.
        """
        self._choices = tuple(choices)

    def validate_samples(self, samples: Sequence[T]) -> None:
        """Check that every sample belongs to the configured choices.

        Args:
            samples: Values to check.
        """
        assert self.choices, f"{type(self).__name__} requires a non-empty 'choices' sequence."
        values_outside_choices = [value for value in samples if value not in self.choices]
        assert (
            not values_outside_choices
        ), f"{type(self).__name__} samples {values_outside_choices} must belong to 'choices': {list(self.choices)}."
