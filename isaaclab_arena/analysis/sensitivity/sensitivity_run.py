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


@dataclass(frozen=True)
class SensitivityRun:
    """One Run's episodes, with its posterior samples at one observation."""

    label: str
    """Name of the Run, shown in the report's legends."""

    dataset: SensitivityDataset
    """The Run's episodes."""

    posterior_samples: torch.Tensor
    """(num_samples, num_factors) draws of the Run's posterior, laid out like the dataset's theta."""

    def num_observed_episodes(self, observation: torch.Tensor) -> int:
        """Number of the Run's episodes whose outcomes all equal observation."""
        return _num_matching_episodes(self.dataset, observation)


def _num_matching_episodes(dataset: SensitivityDataset, observation: torch.Tensor) -> int:
    """Number of the dataset's episodes whose outcomes all equal observation."""
    return int(torch.all(dataset.x == observation.to(dataset.x), dim=1).sum())


def analyze_runs(
    datasets_by_run: dict[str, SensitivityDataset], observation: torch.Tensor, seed: int | None = 0
) -> list[SensitivityRun]:
    """Fit each Run's posterior and sample it, conditioned on one observation.

    Each Run's posterior is fitted on its own episodes. The Runs must vary the same factors and
    record binary (0/1) outcomes, observation needs a 0 or 1 for each outcome, and every Run needs
    at least one episode whose outcomes equal observation. These are checked before the first fit,
    so invalid input fails before any slow training.

    Args:
        datasets_by_run: Each Run's episodes, keyed by the Run's label, in report order.
        observation: The outcome vector to condition on.
        seed: Seed for torch's global RNG, set again before each Run's fit so that every fit
            starts from the same state. Pass None to leave the RNG untouched.

    Returns:
        One SensitivityRun per Run, in the order of datasets_by_run.
    """
    assert_runs_share_factors(datasets_by_run)
    first_dataset = next(iter(datasets_by_run.values()))
    assert tuple(observation.shape) == (
        len(first_dataset.outcome_names),
    ), f"observation needs one value per outcome {first_dataset.outcome_names}; got shape {tuple(observation.shape)}"
    assert set(observation.tolist()).issubset(
        {0.0, 1.0}
    ), f"observation needs a 0 or 1 for each outcome, as outcomes are binary; got {observation.tolist()}"
    for label, dataset in datasets_by_run.items():
        assert set(dataset.x.flatten().tolist()).issubset(
            {0.0, 1.0}
        ), f"Run {label!r} has outcomes other than 0 and 1; the analysis needs binary outcomes."
        # Sampling the posterior at an observation no episode recorded accepts almost no draws and never ends.
        assert _num_matching_episodes(dataset, observation) > 0, (
            f"Run {label!r} has no episode with outcomes {observation.tolist()} among its {dataset.num_episodes}"
            " episodes, so its posterior at that observation can't be sampled. Leave the Run out or condition on"
            " outcomes it recorded."
        )

    runs = []
    for label, dataset in datasets_by_run.items():
        if seed is not None:
            torch.manual_seed(seed)
        analyzer = SensitivityAnalyzer(dataset)
        analyzer.fit()
        posterior_samples = analyzer.sample_posterior(observation)
        runs.append(SensitivityRun(label, dataset, posterior_samples))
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
