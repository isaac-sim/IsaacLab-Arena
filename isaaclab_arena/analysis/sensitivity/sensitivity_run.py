# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Sensitivity results of one or more Runs that vary the same factors, for one report."""

from __future__ import annotations

import torch
from dataclasses import dataclass

from isaaclab_arena.analysis.sensitivity.analyzer import SensitivityAnalyzer
from isaaclab_arena.analysis.sensitivity.dataset import SensitivityDataset
from isaaclab_arena.analysis.sensitivity.success_rates import DEFAULT_NUM_BINS, SuccessRates, success_rates_by_factor


@dataclass(frozen=True)
class SensitivityRun:
    """One Run's episodes, with its posterior samples and success rates at one observation."""

    label: str
    """Name of the Run, shown in the report's legends."""

    dataset: SensitivityDataset
    """The Run's episodes."""

    posterior_samples: torch.Tensor
    """(num_samples, num_factors) draws of the Run's posterior, laid out like the dataset's theta."""

    success_rates: SuccessRates
    """Success counts of the Run's episodes. Each continuous factor uses the same bins in every Run
    analyzed together."""


def analyze_runs(
    datasets_by_run: dict[str, SensitivityDataset],
    observation: torch.Tensor,
    num_bins: int = DEFAULT_NUM_BINS,
    seed: int | None = 0,
) -> list[SensitivityRun]:
    """Count each Run's success rates and fit its posterior, all conditioned on one observation.

    Each Run's posterior is fitted on its own episodes. The Runs must vary the same factors. Each
    continuous factor is split into the same bins for every Run, over the range the Runs cover
    together. Every Run is counted before the first fit, so invalid outcomes fail before any
    slow training.

    Args:
        datasets_by_run: Each Run's episodes, keyed by the Run's label, in report order.
        observation: The outcome vector to condition on and to count as success.
        num_bins: Number of equal-width bins for each continuous factor.
        seed: Seed for torch's global RNG, set again before each Run's fit so that every fit
            starts from the same state. Pass None to leave the RNG untouched.

    Returns:
        One SensitivityRun per Run, in the order of datasets_by_run.
    """
    assert_runs_share_factors(datasets_by_run)
    factor_ranges = shared_factor_ranges(list(datasets_by_run.values()))
    success_rates_by_run = {
        label: success_rates_by_factor(dataset, observation, num_bins, factor_ranges)
        for label, dataset in datasets_by_run.items()
    }

    runs = []
    for label, dataset in datasets_by_run.items():
        if seed is not None:
            torch.manual_seed(seed)
        analyzer = SensitivityAnalyzer(dataset)
        analyzer.fit()
        posterior_samples = analyzer.sample_posterior(observation)
        runs.append(SensitivityRun(label, dataset, posterior_samples, success_rates_by_run[label]))
    return runs


def assert_runs_share_factors(datasets_by_run: dict[str, SensitivityDataset]) -> None:
    """Assert that every Run varies the same factors, with the same types, and records the same outcomes.

    Args:
        datasets_by_run: Each Run's episodes, keyed by the Run's label.
    """
    assert datasets_by_run, "A report needs at least one Run."
    first_label, first_dataset = next(iter(datasets_by_run.items()))
    first_factor_types = {factor.name: factor.type.value for factor in first_dataset.factors}
    for label, dataset in datasets_by_run.items():
        factor_types = {factor.name: factor.type.value for factor in dataset.factors}
        assert factor_types == first_factor_types, (
            f"Runs {first_label!r} and {label!r} vary different factors: {first_factor_types} and {factor_types}."
            " Compared Runs must vary the same factors; select the ones they share with --factors. A factor"
            " that took a single value in a Run is dropped from it."
        )
        assert dataset.outcome_names == first_dataset.outcome_names, (
            f"Runs {first_label!r} and {label!r} record different outcomes: {first_dataset.outcome_names} and"
            f" {dataset.outcome_names}."
        )


def shared_factor_ranges(datasets: list[SensitivityDataset]) -> dict[str, tuple[float, float]]:
    """Range of each continuous factor that covers every dataset's range, keyed by factor name."""
    factor_ranges: dict[str, tuple[float, float]] = {}
    for dataset in datasets:
        for factor in dataset.factors:
            if factor.type != "continuous":
                continue
            low, high = factor.range
            if factor.name in factor_ranges:
                shared_low, shared_high = factor_ranges[factor.name]
                low, high = min(low, shared_low), max(high, shared_high)
            factor_ranges[factor.name] = (low, high)
    return factor_ranges


def shared_factor_choices(datasets: list[SensitivityDataset]) -> dict[str, list[str]]:
    """Choices of each categorical factor that any dataset has, keyed by factor name.

    The first dataset's choices keep their order, and choices only later datasets have follow them.
    """
    choices_by_factor: dict[str, list[str]] = {}
    for dataset in datasets:
        for factor in dataset.factors:
            if factor.type != "categorical":
                continue
            shared_choices = choices_by_factor.setdefault(factor.name, [])
            for choice in factor.choices:
                if choice not in shared_choices:
                    shared_choices.append(choice)
    return choices_by_factor
