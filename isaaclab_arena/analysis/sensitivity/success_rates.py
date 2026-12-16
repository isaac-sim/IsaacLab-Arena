# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Success rates counted directly from a SensitivityDataset, overall and in bins of each factor."""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from scipy.stats import binomtest
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from isaaclab_arena.analysis.sensitivity.dataset import SensitivityDataset

DEFAULT_NUM_BINS = 5
"""Number of equal-width bins a continuous factor's range is split into by default."""


@dataclass(frozen=True)
class SuccessCount:
    """Number of successful episodes out of a non-zero number of episodes."""

    num_successes: int
    """Episodes whose outcomes equal the observation the rates were counted for."""

    num_episodes: int
    """Episodes counted."""

    def __post_init__(self) -> None:
        assert self.num_episodes > 0, "A success count needs at least one episode."
        assert (
            0 <= self.num_successes <= self.num_episodes
        ), f"num_successes must be between 0 and {self.num_episodes}; got {self.num_successes}"

    @property
    def rate(self) -> float:
        """Fraction of the counted episodes that succeeded."""
        return self.num_successes / self.num_episodes

    def wilson_interval(self, confidence_level: float = 0.95) -> tuple[float, float]:
        """Wilson score interval for the success rate, as (low, high).

        Args:
            confidence_level: Probability that the interval covers the true rate.
        """
        interval = binomtest(self.num_successes, self.num_episodes).proportion_ci(confidence_level, method="wilson")
        return float(interval.low), float(interval.high)


@dataclass(frozen=True)
class FactorBin:
    """The episodes whose value of one factor falls in one bin, with their success count."""

    value_range: tuple[float, float]
    """Edges of the bin on the factor's axis. A categorical choice's bin has the choice's integer code
    as both edges."""

    position: float
    """Where the bin sits on the factor's axis: the mean value of its episodes, or the choice's code."""

    count: SuccessCount
    """Success count of the episodes in this bin."""


@dataclass(frozen=True)
class SuccessRates:
    """Success counts of a dataset, overall and in bins of each factor."""

    overall: SuccessCount
    """Success count over all episodes."""

    bins_by_factor: dict[str, list[FactorBin]]
    """Bins of each factor that hold at least one episode, keyed by factor name and ordered along
    the factor's axis."""


def success_rates_by_factor(
    dataset: SensitivityDataset,
    observation: torch.Tensor,
    num_bins: int = DEFAULT_NUM_BINS,
    factor_ranges: dict[str, tuple[float, float]] | None = None,
) -> SuccessRates:
    """Count successes over all episodes and in bins of each factor.

    An episode is a success when every outcome equals observation. A categorical factor gets one bin
    per choice. A continuous factor's range is split into num_bins bins of equal width, so datasets
    counted over the same range share their bin edges. Each bin holds its low edge, and the last bin
    also holds the range's high end. Bins without episodes are left out.

    Args:
        dataset: The episodes to count. Outcomes must be binary (0/1).
        observation: The outcome vector that counts as success, one 0/1 value per outcome.
        num_bins: Number of equal-width bins for each continuous factor.
        factor_ranges: Range to split for each continuous factor, by name, so that several datasets
            get the same bins. None splits each factor's own range.

    Returns:
        The overall success count and the bins of every factor.
    """
    assert num_bins > 0, f"num_bins must be positive; got {num_bins}"
    outcomes = dataset.x.cpu().numpy()
    assert set(np.unique(outcomes).tolist()).issubset({0.0, 1.0}), "Success rates need binary (0/1) outcomes."
    assert tuple(observation.shape) == (
        outcomes.shape[1],
    ), f"observation needs one value per outcome {dataset.outcome_names}; got shape {tuple(observation.shape)}"
    observation_values = observation.cpu().numpy()
    assert set(np.unique(observation_values).tolist()).issubset(
        {0.0, 1.0}
    ), f"observation needs a 0 or 1 for each outcome, as outcomes are binary; got {observation_values.tolist()}"
    is_success = np.all(outcomes == observation_values, axis=1)
    theta = dataset.theta.cpu().numpy()

    bins_by_factor = {}
    for factor in dataset.factors:
        values = theta[:, dataset.factor_columns[factor.name]].squeeze(-1)
        if factor.type == "categorical":
            bins = _categorical_bins(values, is_success, len(factor.choices))
        else:
            value_range = factor.range if factor_ranges is None else factor_ranges[factor.name]
            bins = _continuous_bins(values, is_success, num_bins, value_range)
        bins_by_factor[factor.name] = bins
    overall = SuccessCount(num_successes=int(is_success.sum()), num_episodes=len(is_success))
    return SuccessRates(overall=overall, bins_by_factor=bins_by_factor)


def _categorical_bins(values: np.ndarray, is_success: np.ndarray, num_choices: int) -> list[FactorBin]:
    """One bin per categorical choice that at least one episode drew, in code order."""
    bins = []
    for code in range(num_choices):
        in_bin = values == code
        if in_bin.any():
            bins.append(_factor_bin(values, is_success, in_bin, value_range=(float(code), float(code))))
    return bins


def _continuous_bins(
    values: np.ndarray, is_success: np.ndarray, num_bins: int, value_range: tuple[float, float]
) -> list[FactorBin]:
    """Equal-width bins over value_range, each holding its low edge."""
    range_low, range_high = value_range
    # Round the edges to the values' float32, so a value drawn exactly on an edge equals it and falls in
    # the bin above. Searching the interior edges only puts values that round just past the range's ends
    # in the first and last bins.
    edges = np.linspace(range_low, range_high, num_bins + 1).astype(values.dtype)
    bin_index = np.searchsorted(edges[1:-1], values, side="right")
    bins = []
    for index in range(num_bins):
        in_bin = bin_index == index
        if in_bin.any():
            bins.append(
                _factor_bin(values, is_success, in_bin, value_range=(float(edges[index]), float(edges[index + 1])))
            )
    return bins


def _factor_bin(
    values: np.ndarray, is_success: np.ndarray, in_bin: np.ndarray, value_range: tuple[float, float]
) -> FactorBin:
    """The bin holding the episodes selected by in_bin, positioned at the mean of their factor values."""
    count = SuccessCount(num_successes=int(is_success[in_bin].sum()), num_episodes=int(in_bin.sum()))
    return FactorBin(value_range=value_range, position=float(values[in_bin].mean()), count=count)
