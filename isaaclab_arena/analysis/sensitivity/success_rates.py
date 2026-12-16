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
    """Lowest and highest factor value among the bin's episodes. A categorical bin holds one choice,
    so both are that choice's integer code."""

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
    """Bins of each factor, keyed by factor name and ordered along the factor's axis."""


def success_rates_by_factor(dataset: SensitivityDataset, observation: torch.Tensor, num_bins: int = 5) -> SuccessRates:
    """Count successes over all episodes and in bins of each factor.

    An episode is a success when every outcome equals observation. A categorical factor gets one bin
    per observed choice. A continuous factor's episodes are sorted by value and split into num_bins
    bins of about equal size, keeping episodes with the same value in one bin, so a value that many
    episodes share can leave fewer and unequal bins. A continuous factor that took no more than
    num_bins distinct values gets one bin per value.

    Args:
        dataset: The episodes to count. Outcomes must be binary (0/1).
        observation: The outcome vector that counts as success, one 0/1 value per outcome.
        num_bins: Number of bins for each continuous factor.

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
            episode_groups = [np.flatnonzero(values == code) for code in range(len(factor.choices))]
        else:
            episode_groups = _continuous_episode_groups(values, num_bins)
        # Only a categorical choice that no episode drew leaves its group empty.
        bins = []
        for episode_indices in episode_groups:
            if len(episode_indices) > 0:
                bins.append(_factor_bin(values, is_success, episode_indices))
        bins_by_factor[factor.name] = bins
    overall = SuccessCount(num_successes=int(is_success.sum()), num_episodes=len(is_success))
    return SuccessRates(overall=overall, bins_by_factor=bins_by_factor)


def _continuous_episode_groups(values: np.ndarray, num_bins: int) -> list[np.ndarray]:
    """Episode indices of each bin of a continuous factor, in increasing order of value."""
    distinct_values = np.unique(values)
    if len(distinct_values) <= num_bins:
        return [np.flatnonzero(values == value) for value in distinct_values]
    # Bin each episode by the middle rank of the episodes with its value, so equal values share a bin,
    # a value that many episodes share sits in the bin of its middle rank rather than its lowest, and
    # the result does not depend on the order of the episodes.
    sorted_values = np.sort(values)
    first_rank = np.searchsorted(sorted_values, values, side="left")
    last_rank = np.searchsorted(sorted_values, values, side="right") - 1
    bin_index = (first_rank + last_rank) * num_bins // (2 * len(values))
    return [np.flatnonzero(bin_index == index) for index in np.unique(bin_index)]


def _factor_bin(values: np.ndarray, is_success: np.ndarray, episode_indices: np.ndarray) -> FactorBin:
    """The bin holding the given episodes, positioned at the mean of their factor values."""
    bin_values = values[episode_indices]
    count = SuccessCount(num_successes=int(is_success[episode_indices].sum()), num_episodes=len(episode_indices))
    return FactorBin(
        value_range=(float(bin_values.min()), float(bin_values.max())),
        position=float(bin_values.mean()),
        count=count,
    )
