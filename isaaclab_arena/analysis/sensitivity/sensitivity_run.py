# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Sensitivity results of one or more Runs that vary the same factors, for one report."""

from __future__ import annotations

import torch
from dataclasses import dataclass

from isaaclab_arena.analysis.sensitivity.analyzer import SensitivityAnalyzer
from isaaclab_arena.analysis.sensitivity.dataset import FactorSpec, SensitivityDataset

MIN_EPISODES_TO_FIT = 5
"""Fewest episodes that must match the observation, and that each categorical choice must have, in a Run.

sbi trains on a random 90% of the episodes and holds out the rest for validation, so an outcome or
choice in fewer episodes can be missing from training. The posterior then can't be sampled at that
outcome, or is fitted without that choice. With five episodes, the chance that all of them are held out
is at most about 1 in 100,000.
"""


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
        return int(_matches_observation(self.dataset.x, observation).sum())


def _matches_observation(outcomes: torch.Tensor, observation: torch.Tensor) -> torch.Tensor:
    """Whether each row of outcomes, one per episode, equals observation in every outcome."""
    return torch.all(outcomes == observation.to(outcomes), dim=1)


def _choices_with_fewer_episodes(dataset: SensitivityDataset, min_episodes: int) -> dict[str, dict[str, int]]:
    """Categorical choices drawn in fewer than min_episodes episodes, with their counts, by factor name.

    Args:
        dataset: The Run's episodes.
        min_episodes: Fewest episodes in which each choice must be drawn.

    Returns:
        For each factor with such choices, their episode counts keyed by choice.
    """
    rare_choices_by_factor = {}
    for factor in dataset.factors:
        if factor.type != "categorical":
            continue
        codes = dataset.theta[:, dataset.factor_columns[factor.name]].squeeze(-1).long()
        counts = torch.bincount(codes, minlength=len(factor.choices)).tolist()
        rare_choices = {choice: count for choice, count in zip(factor.choices, counts) if count < min_episodes}
        if rare_choices:
            rare_choices_by_factor[factor.name] = rare_choices
    return rare_choices_by_factor


def analyze_runs(
    datasets_by_run: dict[str, SensitivityDataset], observation: torch.Tensor, seed: int | None = 0
) -> list[SensitivityRun]:
    """Fit each Run's posterior and sample it, conditioned on one observation.

    Each Run's posterior is fitted on its own episodes. The Runs must vary the same factors and
    record binary (0/1) outcomes, and observation needs a 0 or 1 for each outcome. In every Run, at
    least MIN_EPISODES_TO_FIT episodes must have outcomes equal to observation, and each categorical
    choice must be drawn in at least that many episodes. These are checked before the first fit, so
    invalid input fails before any slow training.

    Args:
        datasets_by_run: Each Run's episodes, keyed by the Run's label, in report order.
        observation: The outcome vector to condition on.
        seed: Seed for torch's global RNG, set again before each Run's fit so that every fit
            starts from the same state. Pass None to leave the RNG untouched.

    Returns:
        One SensitivityRun per Run, in the order of datasets_by_run.
    """
    assert_runs_share_factors(datasets_by_run)
    assert_binary_observation_and_outcomes(datasets_by_run, observation)
    for label, dataset in datasets_by_run.items():
        # If no training episode has the observed outcomes, the posterior can't be sampled there.
        num_matching_episodes = int(_matches_observation(dataset.x, observation).sum())
        assert num_matching_episodes >= MIN_EPISODES_TO_FIT, (
            f"Run {label!r} has outcomes {observation.tolist()} in {num_matching_episodes} of its"
            f" {dataset.num_episodes} episodes, and its posterior needs at least {MIN_EPISODES_TO_FIT}: the fit"
            " trains on a random 90% of the episodes and can miss rarer ones. Look at those episodes directly, or"
            " leave the Run out."
        )
        # A categorical choice missing from the training episodes breaks the fit or is left out of it.
        rare_choices_by_factor = _choices_with_fewer_episodes(dataset, MIN_EPISODES_TO_FIT)
        assert not rare_choices_by_factor, (
            f"Run {label!r} has categorical choices drawn in fewer than {MIN_EPISODES_TO_FIT} episodes:"
            f" {rare_choices_by_factor}. The fit trains on a random 90% of the episodes and can't fit a choice"
            " missing from them. Leave the factor out with --factors, or leave out the episodes with those choices."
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


def assert_binary_observation_and_outcomes(
    datasets_by_run: dict[str, SensitivityDataset], observation: torch.Tensor
) -> None:
    """Assert that observation has a 0 or 1 for each outcome, and that every Run's outcomes are all 0 or 1.

    Args:
        datasets_by_run: Each Run's episodes, keyed by the Run's label.
        observation: The outcome vector to condition on.
    """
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


def format_matching_episode_counts(datasets_by_run: dict[str, SensitivityDataset], observation: torch.Tensor) -> str:
    """Text listing, for each Run, its episodes whose outcomes equal observation, per factor value.

    Each continuous factor is counted in thirds of the range that covers every Run, so the Runs share
    the thirds, and each categorical factor per choice. Every count is followed by the number of the
    Run's episodes drawn there. Unlike the posterior, these counts aren't pulled toward the prior.

    Args:
        datasets_by_run: Each Run's episodes, keyed by the Run's label. Outcomes must be 0 or 1.
        observation: The outcome vector an episode must equal, a 0 or 1 for each outcome.

    Returns:
        One block of lines per Run, after a header line that names the observation.
    """
    assert_binary_observation_and_outcomes(datasets_by_run, observation)
    first_dataset = next(iter(datasets_by_run.values()))
    factor_ranges = shared_factor_ranges(list(datasets_by_run.values()))
    observation_label = ", ".join(
        f"{name}={value:g}" for name, value in zip(first_dataset.outcome_names, observation.tolist())
    )
    lines = [f"[INFO] Episodes with {observation_label} per factor value, out of the episodes drawn there:"]
    for label, dataset in datasets_by_run.items():
        is_match = _matches_observation(dataset.x, observation)
        lines.append(f"{label}: {int(is_match.sum())} of {dataset.num_episodes}")
        for factor in dataset.factors:
            values = dataset.theta[:, dataset.factor_columns[factor.name]].squeeze(-1)
            counts = _matching_episode_counts_by_value(factor, values, is_match, factor_ranges.get(factor.name))
            lines.append(f"  {factor.name}: {', '.join(counts)}")
    return "\n".join(lines)


def _matching_episode_counts_by_value(
    factor: FactorSpec, values: torch.Tensor, is_match: torch.Tensor, factor_range: tuple[float, float] | None
) -> list[str]:
    """Matching episodes out of the episodes drawn, per third of factor_range or per categorical choice.

    Args:
        factor: The factor the values were drawn for.
        values: The factor's value in each episode, as a categorical code for a categorical factor.
        is_match: Whether each episode's outcomes equal the observation.
        factor_range: The range whose thirds a continuous factor is counted in. Unused for a categorical one.

    Returns:
        One "matching of drawn" entry per third or choice.
    """
    counts = []
    if factor.type == "categorical":
        for code, choice in enumerate(factor.choices):
            drawn = values == code
            counts.append(f"{int(is_match[drawn].sum())} of {int(drawn.sum())} at {choice}")
        return counts
    low, high = factor_range
    third_indices = ((values - low) / (high - low) * 3).long().clamp(0, 2)
    for third in range(3):
        in_third = third_indices == third
        third_low = low + (high - low) * third / 3
        third_high = low + (high - low) * (third + 1) / 3
        counts.append(
            f"{int(is_match[in_third].sum())} of {int(in_third.sum())} in {third_low:.4g} to {third_high:.4g}"
        )
    return counts
