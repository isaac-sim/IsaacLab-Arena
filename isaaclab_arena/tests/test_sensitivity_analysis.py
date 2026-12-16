# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""End-to-end sensitivity-analysis tests on synthetic data with a known ground truth.

Each test fits a SensitivityAnalyzer on a dataset whose factor→outcome relationships are
planted by the synthetic module (brighter / lighter / closer / cube / oak raise success),
then asserts the posterior conditioned on success recovers them. The data is built in
memory, so these run on CPU without Isaac Sim. They cover both estimator paths: MNPE for a
mixed schema, NPE for a continuous-only one (3-D theta). The success-rate tests count bins on small
hand-built datasets, where the expected counts can be read off directly. The Run tests check that a
report compares several Runs on shared axes and in shared bins.
"""

from __future__ import annotations

import json
import numpy as np
import subprocess
import torch

import pytest

from isaaclab_arena.analysis.sensitivity.analyzer import SensitivityAnalyzer
from isaaclab_arena.analysis.sensitivity.dataset import FactorSpec, SensitivityDataset
from isaaclab_arena.analysis.sensitivity.episode_results_reader import dataset_from_episode_results
from isaaclab_arena.analysis.sensitivity.generate_report import _entries_to_episode_results_by_run
from isaaclab_arena.analysis.sensitivity.plotting import plot_marginals
from isaaclab_arena.analysis.sensitivity.sensitivity_run import (
    SensitivityRun,
    analyze_runs,
    assert_runs_share_factors,
    shared_factor_choices,
    shared_factor_ranges,
)
from isaaclab_arena.analysis.sensitivity.success_rates import SuccessCount, success_rates_by_factor
from isaaclab_arena.tests.sensitivity_synthetic import (
    CAMERA_DISTANCE,
    LIGHT,
    MATERIAL,
    OBJECT_MASS,
    OBJECT_TYPE,
    make_continuous_dataset,
    make_mixed_dataset,
)
from isaaclab_arena.tests.utils.constants import TestConstants

_NUM_SAMPLES = 5000


def _factor_samples(analyzer: SensitivityAnalyzer, samples: torch.Tensor, factor_name: str) -> np.ndarray:
    """Pull one factor's column out of a posterior-sample tensor as a 1-D numpy array."""
    return samples[:, analyzer.dataset.factor_columns[factor_name]].squeeze(-1).cpu().numpy()


def _midpoint(factor) -> float:
    """Midpoint of a continuous factor's range — the threshold a recovered mean should beat."""
    low, high = factor.value_range
    return 0.5 * (low + high)


def _most_likely_choice(analyzer, samples, factor_name: str, choices: list[str]) -> str:
    """The categorical choice the posterior favors (mode over rounded integer-coded samples)."""
    codes = np.clip(np.round(_factor_samples(analyzer, samples, factor_name)), 0, len(choices) - 1).astype(int)
    probabilities = np.bincount(codes, minlength=len(choices)) / len(codes)
    return choices[int(probabilities.argmax())]


def test_mnpe_recovers_all_planted_effects():
    """Mixed continuous + categorical (MNPE): recover every planted effect at once."""
    dataset = make_mixed_dataset(seed=0)
    analyzer = SensitivityAnalyzer(dataset)
    assert analyzer._select_inference_class().__name__ == "MNPE", "mixed schema should select MNPE"

    torch.manual_seed(0)
    analyzer.fit()
    samples = analyzer.sample_posterior(num_samples=_NUM_SAMPLES)  # conditions on success=1 by default

    # Continuous effects: brighter light, a lighter object, and a closer camera raise success.
    assert _factor_samples(analyzer, samples, "light_intensity").mean() > _midpoint(LIGHT)
    assert _factor_samples(analyzer, samples, "object_mass").mean() < _midpoint(OBJECT_MASS)
    assert _factor_samples(analyzer, samples, "camera_distance").mean() < _midpoint(CAMERA_DISTANCE)

    # Categorical effects: cube and oak are the planted best choices.
    assert _most_likely_choice(analyzer, samples, "object_type", OBJECT_TYPE.choices) == "cube"
    assert _most_likely_choice(analyzer, samples, "table_material", MATERIAL.choices) == "oak"


def test_npe_recovers_three_continuous_effects():
    """Three continuous factors (NPE): recover the planted light, mass, and camera effects."""
    dataset = make_continuous_dataset(seed=0)
    analyzer = SensitivityAnalyzer(dataset)
    assert analyzer._select_inference_class().__name__.startswith("NPE"), "continuous-only schema should select NPE"

    torch.manual_seed(0)
    analyzer.fit()
    samples = analyzer.sample_posterior(num_samples=_NUM_SAMPLES)  # conditions on success=1 by default

    # Brighter light, a lighter object, and a closer camera raise success.
    assert _factor_samples(analyzer, samples, "light_intensity").mean() > _midpoint(LIGHT)
    assert _factor_samples(analyzer, samples, "object_mass").mean() < _midpoint(OBJECT_MASS)
    assert _factor_samples(analyzer, samples, "camera_distance").mean() < _midpoint(CAMERA_DISTANCE)


def _write_jsonl(path, rows: list[dict]) -> None:
    """Write one JSON object per line to path."""
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_from_episode_results_splits_vector_variation_into_scalar_factors(tmp_path):
    """from_episode_results discovers a continuous factor per component of a vector variation draw."""
    jsonl = tmp_path / "episode_results.jsonl"
    _write_jsonl(
        jsonl,
        [
            {"success": True, "variations": {"droid.camera_extrinsics_wrist_camera": [0.001, -0.004, 0.002]}},
            {"success": False, "variations": {"droid.camera_extrinsics_wrist_camera": [0.003, 0.001, -0.005]}},
        ],
    )

    dataset = dataset_from_episode_results(jsonl, outcome_names=["success"])

    # A 3-vector draw becomes three continuous factors, named with a per-component suffix.
    factors_by_name = {factor.name: factor for factor in dataset.factors}
    expected_names = [f"droid.camera_extrinsics_wrist_camera[{i}]" for i in range(3)]
    assert [factor.name for factor in dataset.factors] == expected_names
    assert all(factors_by_name[name].type == "continuous" for name in expected_names)

    assert dataset.theta.shape == (2, 3)
    assert dataset.x.shape == (2, 1)
    assert dataset.theta[:, 0].tolist() == pytest.approx([0.001, 0.003])  # first component, both episodes (float32)
    assert dataset.x[:, 0].tolist() == [1.0, 0.0]  # success bool → 1.0 / 0.0


def test_from_episode_results_discovers_mixed_continuous_and_categorical(tmp_path):
    """A numeric and a string variation become a continuous and a categorical factor (choices observed)."""
    jsonl = tmp_path / "episode_results.jsonl"
    _write_jsonl(
        jsonl,
        [
            {"success": True, "variations": {"dome.light_intensity": 250.0, "dome.hdr_image": "studio"}},
            {"success": False, "variations": {"dome.light_intensity": 750.0, "dome.hdr_image": "sunset"}},
            {"success": True, "variations": {"dome.light_intensity": 500.0, "dome.hdr_image": "studio"}},
        ],
    )

    dataset = dataset_from_episode_results(jsonl, outcome_names=["success"])

    factors_by_name = {factor.name: factor for factor in dataset.factors}
    assert factors_by_name["dome.light_intensity"].type == "continuous"
    assert factors_by_name["dome.hdr_image"].type == "categorical"
    assert factors_by_name["dome.hdr_image"].choices == ["studio", "sunset"]  # sorted observed labels
    # A continuous factor's range is inferred as [min, max] of the observed values.
    assert factors_by_name["dome.light_intensity"].range == (250.0, 750.0)

    # Continuous-first layout; categorical integer-coded by its index into the discovered choices.
    assert dataset.factor_columns == {"dome.light_intensity": slice(0, 1), "dome.hdr_image": slice(1, 2)}
    assert dataset.theta[:, 0].tolist() == [250.0, 750.0, 500.0]  # continuous column, in row order
    assert dataset.theta[:, 1].tolist() == [0.0, 1.0, 0.0]  # studio -> 0, sunset -> 1
    assert dataset.x[:, 0].tolist() == [1.0, 0.0, 1.0]  # success bool → 1.0 / 0.0
    # A categorical factor selects MNPE; a continuous-only schema would select NPE.
    assert SensitivityAnalyzer(dataset)._select_inference_class().__name__ == "MNPE"


def test_from_episode_results_drops_constant_factors(tmp_path):
    """A factor that took a single value across all episodes is dropped, varying factors survive."""
    jsonl = tmp_path / "episode_results.jsonl"
    _write_jsonl(
        jsonl,
        [
            {"success": True, "variations": {"light_intensity": 250.0, "always_5": 5.0, "hdr": "only_one"}},
            {"success": False, "variations": {"light_intensity": 750.0, "always_5": 5.0, "hdr": "only_one"}},
        ],
    )

    dataset = dataset_from_episode_results(jsonl, outcome_names=["success"])

    # The constant continuous (always_5) and constant categorical (hdr) are dropped; only the varying one remains.
    assert [factor.name for factor in dataset.factors] == ["light_intensity"]
    assert dataset.theta.shape == (2, 1)


def test_from_episode_results_warns_on_imbalanced_categorical(tmp_path, capsys):
    """An unevenly sampled categorical warns, since its posterior would track the sampling frequency."""
    jsonl = tmp_path / "episode_results.jsonl"
    _write_jsonl(
        jsonl,
        [
            {"success": True, "variations": {"hdr": "a"}},
            {"success": False, "variations": {"hdr": "a"}},
            {"success": True, "variations": {"hdr": "a"}},
            {"success": False, "variations": {"hdr": "b"}},  # a:b sampled 3:1
        ],
    )

    dataset_from_episode_results(jsonl, outcome_names=["success"])

    assert "sampled unevenly" in capsys.readouterr().out


def test_from_episode_results_raises_when_all_factors_constant(tmp_path):
    """If every factor took a single value there is nothing to analyze, so building raises."""
    jsonl = tmp_path / "episode_results.jsonl"
    _write_jsonl(
        jsonl,
        [
            {"success": True, "variations": {"hdr": "only_one"}},
            {"success": False, "variations": {"hdr": "only_one"}},
        ],
    )

    with pytest.raises(AssertionError, match="constant"):
        dataset_from_episode_results(jsonl, outcome_names=["success"])


def test_from_episode_results_treats_bool_variation_as_categorical(tmp_path):
    """A boolean variation draw becomes a categorical factor labelled by str(value)."""
    jsonl = tmp_path / "episode_results.jsonl"
    _write_jsonl(
        jsonl,
        [
            {"success": True, "variations": {"distractor_present": True}},
            {"success": False, "variations": {"distractor_present": False}},
        ],
    )

    dataset = dataset_from_episode_results(jsonl, outcome_names=["success"])

    factor = dataset.factors[0]
    assert factor.type == "categorical"
    assert factor.choices == ["False", "True"]  # sorted str labels
    assert dataset.theta[:, 0].tolist() == [1.0, 0.0]  # "True" -> 1, "False" -> 0 (index in sorted choices)


def test_from_episode_results_rejects_inconsistent_factor_set(tmp_path):
    """Every episode must record the same variations, so a row with a different factor set raises."""
    jsonl = tmp_path / "episode_results.jsonl"
    _write_jsonl(
        jsonl,
        [
            {"success": True, "variations": {"light_intensity": 250.0}},
            {"success": False, "variations": {"light_intensity": 750.0, "extra": 1.0}},  # new factor mid-stream
        ],
    )

    with pytest.raises(AssertionError, match="same variations"):
        dataset_from_episode_results(jsonl, outcome_names=["success"])


def test_from_episode_results_rejects_non_numeric_vector_component(tmp_path):
    """A vector variation with a non-numeric component is rejected."""
    jsonl = tmp_path / "episode_results.jsonl"
    _write_jsonl(
        jsonl,
        [{"success": True, "variations": {"pose": [0.1, "oops", 0.2]}}],
    )

    with pytest.raises(AssertionError, match="non-numeric"):
        dataset_from_episode_results(jsonl, outcome_names=["success"])


def test_from_episode_results_selects_factor_subset(tmp_path):
    """factor_names restricts the analysis to the named variations, a vector keeps all components."""
    jsonl = tmp_path / "episode_results.jsonl"
    _write_jsonl(
        jsonl,
        [
            {"success": True, "variations": {"light_intensity": 250.0, "hdr": "studio", "wrist": [0.1, 0.2]}},
            {"success": False, "variations": {"light_intensity": 750.0, "hdr": "sunset", "wrist": [0.3, 0.4]}},
        ],
    )

    dataset = dataset_from_episode_results(jsonl, outcome_names=["success"], factor_names=["light_intensity", "wrist"])

    # hdr is excluded; the selected vector is still split into one factor per component.
    assert [factor.name for factor in dataset.factors] == ["light_intensity", "wrist[0]", "wrist[1]"]


def test_from_episode_results_rejects_unknown_factor_name(tmp_path):
    """Requesting a factor that wasn't recorded raises with the available names listed."""
    jsonl = tmp_path / "episode_results.jsonl"
    _write_jsonl(
        jsonl,
        [
            {"success": True, "variations": {"light_intensity": 250.0}},
            {"success": False, "variations": {"light_intensity": 750.0}},
        ],
    )

    with pytest.raises(AssertionError, match="not found"):
        dataset_from_episode_results(jsonl, outcome_names=["success"], factor_names=["nonexistent"])


def test_from_episode_results_rejects_non_dict_variations(tmp_path):
    """A null / non-object variations block fails clearly rather than as an AttributeError."""
    jsonl = tmp_path / "episode_results.jsonl"
    _write_jsonl(jsonl, [{"success": True, "variations": None}])

    with pytest.raises(AssertionError, match="not a JSON object"):
        dataset_from_episode_results(jsonl, outcome_names=["success"])


def test_from_episode_results_rejects_non_numeric_outcome(tmp_path):
    """A non-numeric outcome value fails with row context, not a bare cast error."""
    jsonl = tmp_path / "episode_results.jsonl"
    _write_jsonl(
        jsonl,
        [
            {"success": "yes", "variations": {"light_intensity": 250.0}},
            {"success": "no", "variations": {"light_intensity": 750.0}},
        ],
    )

    with pytest.raises(AssertionError, match="must be numeric or boolean"):
        dataset_from_episode_results(jsonl, outcome_names=["success"])


def _bin_counts(bins) -> list[tuple[int, int]]:
    """(successes, episodes) of each bin, in order."""
    return [(factor_bin.count.num_successes, factor_bin.count.num_episodes) for factor_bin in bins]


def _one_factor_dataset(values: list[float], success: list[float]) -> SensitivityDataset:
    """A dataset with one continuous factor "value" and one binary success outcome."""
    factors = [FactorSpec("value", "continuous", range=(min(values), max(values)))]
    theta = torch.tensor(values, dtype=torch.float32).unsqueeze(1)
    return SensitivityDataset(factors, theta, torch.tensor(success, dtype=torch.float32).unsqueeze(1))


def test_wilson_interval_matches_hand_computed_values():
    """The 95% Wilson interval matches the closed-form score interval, including at zero successes."""
    assert SuccessCount(num_successes=7, num_episodes=10).wilson_interval() == pytest.approx((0.3968, 0.8922), abs=1e-4)
    assert SuccessCount(num_successes=0, num_episodes=10).wilson_interval() == pytest.approx((0.0, 0.2775), abs=1e-4)


def test_success_rates_split_the_range_into_equal_width_bins_and_count_categorical_choices():
    """A continuous range is split into equal-width bins, shared when a range is given; each choice gets a bin."""
    factors = [
        FactorSpec("offset", "continuous", range=(0.0, 10.0)),
        FactorSpec("hdr", "categorical", choices=["day", "night"]),
    ]
    # Columns: offset, hdr code (0 = day, 1 = night). The offsets 4 and 8 sit on bin edges, and the
    # rows are not sorted by offset.
    theta = torch.tensor(
        [[10, 0], [0, 1], [4, 0], [1, 1], [9.9, 0], [2.5, 1], [7, 0], [3.9, 1], [8, 0], [5.5, 1]], dtype=torch.float32
    )
    success = torch.tensor([[0], [1], [1], [1], [0], [1], [1], [0], [0], [0]], dtype=torch.float32)
    dataset = SensitivityDataset(factors, theta, success)

    rates = success_rates_by_factor(dataset, dataset.default_observation(), num_bins=5)

    assert (rates.overall.num_successes, rates.overall.num_episodes) == (5, 10)
    offset_bins = rates.bins_by_factor["offset"]
    assert [factor_bin.value_range for factor_bin in offset_bins] == [(0, 2), (2, 4), (4, 6), (6, 8), (8, 10)]
    assert [factor_bin.position for factor_bin in offset_bins] == pytest.approx([0.5, 3.2, 4.75, 7.0, 9.3])
    assert _bin_counts(offset_bins) == [(2, 2), (1, 2), (1, 2), (1, 1), (0, 3)]
    hdr_bins = rates.bins_by_factor["hdr"]
    assert [factor_bin.position for factor_bin in hdr_bins] == [0.0, 1.0]
    assert _bin_counts(hdr_bins) == [(2, 5), (3, 5)]

    # Counting failures instead flips every count.
    failure_rates = success_rates_by_factor(dataset, torch.zeros(1), num_bins=5)
    assert _bin_counts(failure_rates.bins_by_factor["offset"]) == [(0, 2), (1, 2), (1, 2), (0, 1), (3, 3)]

    # A wider range, as shared with another dataset, gives wider bins and leaves out the empty ones.
    shared_rates = success_rates_by_factor(
        dataset, dataset.default_observation(), num_bins=5, factor_ranges={"offset": (0.0, 20.0)}
    )
    shared_bins = shared_rates.bins_by_factor["offset"]
    assert [factor_bin.value_range for factor_bin in shared_bins] == [(0, 4), (4, 8), (8, 12)]
    assert _bin_counts(shared_bins) == [(3, 4), (2, 3), (0, 3)]


def test_success_rates_give_evenly_spaced_values_a_bin_each():
    """Evenly spaced values, no more of them than bins, each get their own bin, even rare ones."""
    dataset = _one_factor_dataset([1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0], [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    bins = success_rates_by_factor(dataset, dataset.default_observation(), num_bins=3).bins_by_factor["value"]
    assert [factor_bin.position for factor_bin in bins] == pytest.approx([1.0, 2.0, 3.0])
    assert _bin_counts(bins) == [(1, 1), (0, 1), (2, 6)]


def test_success_rates_put_grid_values_on_an_edge_in_the_bin_above():
    """Values drawn on a grid whose points fall on bin edges go to the bin above, on both sides of zero."""
    grid = np.linspace(-0.05, 0.05, 11)
    dataset = _one_factor_dataset(grid.tolist(), [1.0] * len(grid))
    bins = success_rates_by_factor(dataset, dataset.default_observation()).bins_by_factor["value"]
    # Bins of width 0.02 starting at -0.05: [-0.05, -0.04], [-0.03, -0.02], [-0.01, 0.0], [0.01, 0.02], [0.03, 0.05].
    assert [factor_bin.count.num_episodes for factor_bin in bins] == [2, 2, 2, 2, 3]
    assert [factor_bin.position for factor_bin in bins] == pytest.approx([-0.045, -0.025, -0.005, 0.015, 0.04])


def test_success_rates_require_every_outcome_to_match_the_observation():
    """With several outcomes, an episode counts only when all match; the observation needs one 0/1 per outcome."""
    factors = [FactorSpec("value", "continuous", range=(0.0, 3.0))]
    theta = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    outcomes = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]])
    dataset = SensitivityDataset(factors, theta, outcomes, outcome_names=("success", "collision"))

    rates = success_rates_by_factor(dataset, torch.tensor([1.0, 0.0]))

    assert (rates.overall.num_successes, rates.overall.num_episodes) == (2, 4)
    with pytest.raises(AssertionError, match="one value per outcome"):
        success_rates_by_factor(dataset, torch.ones(1))
    with pytest.raises(AssertionError, match="a 0 or 1 for each outcome"):
        success_rates_by_factor(dataset, torch.tensor([0.5, 0.0]))


def test_success_rates_follow_planted_effects():
    """On synthetic data, the end bins of each planted continuous effect have disjoint intervals."""
    dataset = make_continuous_dataset(seed=0)

    rates = success_rates_by_factor(dataset, dataset.default_observation())

    def end_intervals(factor_name: str) -> tuple[tuple[float, float], tuple[float, float]]:
        bins = rates.bins_by_factor[factor_name]
        return bins[0].count.wilson_interval(), bins[-1].count.wilson_interval()

    # Brighter light raises success; a heavier object and a farther camera lower it.
    low_light, high_light = end_intervals("light_intensity")
    assert low_light[1] < high_light[0]
    for factor_name in ("object_mass", "camera_distance"):
        low_value, high_value = end_intervals(factor_name)
        assert high_value[1] < low_value[0]


def _without_choice(dataset: SensitivityDataset, factor_name: str, removed_choice: str) -> SensitivityDataset:
    """The dataset's episodes that did not draw removed_choice, with that choice dropped from the factor."""
    factor = next(factor for factor in dataset.factors if factor.name == factor_name)
    removed_code = factor.choices.index(removed_choice)
    column = dataset.factor_columns[factor_name]
    keep = dataset.theta[:, column].squeeze(-1) != removed_code
    theta = dataset.theta[keep].clone()
    # Codes above the removed one move down, so the codes stay contiguous.
    theta[:, column] -= (theta[:, column] > removed_code).float()
    factors = [
        (
            FactorSpec(f.name, f.type, f.range, [c for c in f.choices if c != removed_choice])
            if f.name == factor_name
            else f
        )
        for f in dataset.factors
    ]
    return SensitivityDataset(factors, theta, dataset.x[keep], dataset.outcome_names)


def _stand_in_runs(datasets_by_run: dict[str, SensitivityDataset]) -> list[SensitivityRun]:
    """Runs whose recorded factor values stand in for posterior samples, counted in shared bins."""
    factor_ranges = shared_factor_ranges(list(datasets_by_run.values()))
    return [
        SensitivityRun(
            label,
            dataset,
            dataset.theta,
            success_rates_by_factor(dataset, dataset.default_observation(), factor_ranges=factor_ranges),
        )
        for label, dataset in datasets_by_run.items()
    ]


def test_plot_marginals_draws_every_run_on_shared_axes(tmp_path):
    """Each factor's panels draw every Run in its own color, and categorical choices line up by name."""
    import matplotlib.pyplot as plt

    first = make_mixed_dataset(seed=0, num_episodes=200)
    # The second Run never drew the "can" object type, so its codes differ from the first Run's.
    second = _without_choice(make_mixed_dataset(seed=1, num_episodes=200), "object_type", "can")
    runs = _stand_in_runs({"first": first, "second": second})
    output_path = tmp_path / "report.png"

    figure = plot_marginals(runs, first.default_observation(), output_path=str(output_path))

    assert output_path.is_file()
    posterior_axes = {ax.get_xlabel(): ax for ax in figure.axes if ax.get_ylabel().startswith("posterior")}
    rate_axes = {ax.get_xlabel(): ax for ax in figure.axes if ax.get_ylabel().startswith("rate of")}
    assert set(posterior_axes) == set(rate_axes) == {factor.name for factor in first.factors}
    for factor_name, rate_ax in rate_axes.items():
        posterior_ax = posterior_axes[factor_name]
        assert rate_ax.get_xlim() == posterior_ax.get_xlim()
        assert [label for label in posterior_ax.get_legend_handles_labels()[1] if label in ("first", "second")] == [
            "first",
            "second",
        ]
        # One dashed overall line and one set of Wilson bars per Run, in Run order.
        overall_lines = [line for line in rate_ax.lines if line.get_linestyle() == "--"]
        assert [line.get_ydata()[0] for line in overall_lines] == pytest.approx(
            [run.success_rates.overall.rate for run in runs]
        )
        assert len(rate_ax.containers) == len(runs)
        for run, error_bars in zip(runs, rate_ax.containers):
            bins = run.success_rates.bins_by_factor[factor_name]
            assert error_bars.lines[0].get_ydata() == pytest.approx([factor_bin.count.rate for factor_bin in bins])
            bar_ends = sorted(tuple(segment[:, 1]) for segment in error_bars.lines[2][0].get_segments())
            expected_ends = sorted(factor_bin.count.wilson_interval() for factor_bin in bins)
            assert bar_ends == [pytest.approx(ends) for ends in expected_ends]
            if factor_name == "light_intensity":
                assert error_bars.lines[0].get_xdata() == pytest.approx([factor_bin.position for factor_bin in bins])

    # Both Runs' points sit at their choice's position among all choices, side by side.
    object_type_ax = rate_axes["object_type"]
    assert [label.get_text() for label in object_type_ax.get_xticklabels()] == ["cube", "can", "mug"]
    first_points, second_points = (error_bars.lines[0].get_xdata() for error_bars in object_type_ax.containers)
    assert first_points == pytest.approx([-0.2, 0.8, 1.8])
    assert second_points == pytest.approx([0.2, 2.2])
    plt.close(figure)


def test_runs_must_vary_the_same_factors():
    """Runs that vary different factors, or a factor with different types, are rejected before fitting."""
    continuous = make_continuous_dataset(seed=0, num_episodes=50)
    mixed = make_mixed_dataset(seed=0, num_episodes=50)
    with pytest.raises(AssertionError, match="vary different factors"):
        analyze_runs({"continuous": continuous, "mixed": mixed}, continuous.default_observation())

    # The same episodes with light_intensity recorded as a "dim" or "bright" label, in the last column.
    as_categorical = SensitivityDataset(
        continuous.factors[1:] + [FactorSpec("light_intensity", "categorical", choices=["dim", "bright"])],
        torch.cat([continuous.theta[:, 1:], (continuous.theta[:, :1] > 2500.0).float()], dim=1),
        continuous.x,
    )
    with pytest.raises(AssertionError, match="vary different factors"):
        assert_runs_share_factors({"continuous": continuous, "as_categorical": as_categorical})

    as_grasped = SensitivityDataset(continuous.factors, continuous.theta, continuous.x, outcome_names=["grasped"])
    with pytest.raises(AssertionError, match="record different outcomes"):
        assert_runs_share_factors({"continuous": continuous, "as_grasped": as_grasped})


def test_shared_factor_ranges_and_choices_cover_every_run():
    """Shared ranges span every Run's range; shared choices keep the first Run's order, then add new ones."""
    first = SensitivityDataset(
        [FactorSpec("offset", "continuous", range=(0.0, 1.0)), FactorSpec("hdr", "categorical", choices=["b", "a"])],
        torch.tensor([[0.0, 0.0], [1.0, 1.0]]),
        torch.tensor([[1.0], [0.0]]),
    )
    second = SensitivityDataset(
        [FactorSpec("offset", "continuous", range=(-0.5, 0.5)), FactorSpec("hdr", "categorical", choices=["a", "c"])],
        torch.tensor([[-0.5, 0.0], [0.5, 1.0]]),
        torch.tensor([[1.0], [0.0]]),
    )
    assert shared_factor_ranges([first, second]) == {"offset": (-0.5, 1.0)}
    assert shared_factor_choices([first, second]) == {"hdr": ["b", "a", "c"]}


def test_analyze_runs_fits_each_run_and_counts_it_in_shared_bins():
    """Each Run gets its own posterior, unchanged by the other Runs, and both Runs' bins have the same edges."""
    datasets_by_run = {
        "light_sensitive": make_continuous_dataset(seed=0, num_episodes=300),
        "light_insensitive": make_continuous_dataset(seed=1, num_episodes=300, light_weight=0.0),
    }
    observation = torch.ones(1)

    runs = analyze_runs(datasets_by_run, observation, num_bins=4)

    assert [run.label for run in runs] == ["light_sensitive", "light_insensitive"]
    for run in runs:
        assert run.dataset is datasets_by_run[run.label]
        assert tuple(run.posterior_samples.shape) == (_NUM_SAMPLES, 3)
    for factor in runs[0].dataset.factors:
        edges = [
            [factor_bin.value_range for factor_bin in run.success_rates.bins_by_factor[factor.name]] for run in runs
        ]
        assert len(edges[0]) == 4
        assert edges[0] == edges[1]

    # The second Run's posterior is the same when it is fitted alone.
    (insensitive_alone,) = analyze_runs({"light_insensitive": datasets_by_run["light_insensitive"]}, observation)
    assert torch.equal(insensitive_alone.posterior_samples, runs[1].posterior_samples)


def test_episode_results_entries_map_labels_to_paths():
    """label=path keeps its label, a bare path takes its Run directory's name, and labels must be unique."""
    episode_results_by_run = _entries_to_episode_results_by_run(
        ["pi0=out/seed=1/episode_results_rebuild0.jsonl", "out/gr00t_run/episode_results_rebuild0.jsonl"]
    )
    assert {label: str(path) for label, path in episode_results_by_run.items()} == {
        "pi0": "out/seed=1/episode_results_rebuild0.jsonl",
        "gr00t_run": "out/gr00t_run/episode_results_rebuild0.jsonl",
    }
    with pytest.raises(AssertionError, match="Two Runs are labelled"):
        _entries_to_episode_results_by_run(["a/run/episode_results.jsonl", "b/run/episode_results.jsonl"])
    with pytest.raises(AssertionError, match="empty label"):
        _entries_to_episode_results_by_run(["=out/a/episode_results.jsonl"])


def test_episode_results_entries_keep_existing_paths_with_an_equals_sign_whole(tmp_path):
    """An entry that names an existing file is a bare path, even when a directory name contains "="."""
    path = tmp_path / "sweep_light=high" / "banana_pi0" / "episode_results_rebuild0.jsonl"
    path.parent.mkdir(parents=True)
    path.touch()
    assert _entries_to_episode_results_by_run([str(path)]) == {"banana_pi0": path}


def test_report_command_draws_two_runs_in_one_figure(tmp_path):
    """The report command reads one labelled episode_results.jsonl per Run and writes one figure."""
    generator = np.random.default_rng(0)
    entries = []
    for label, light_matters in (("light_sensitive", True), ("light_insensitive", False)):
        rows = []
        for _ in range(60):
            light = float(generator.uniform(0.0, 1000.0))
            success_probability = light / 1000.0 if light_matters else 0.5
            success = generator.random() < success_probability
            rows.append({"success": success, "variations": {"light.intensity": [light]}})
        path = tmp_path / label / "episode_results_rebuild0.jsonl"
        path.parent.mkdir()
        _write_jsonl(path, rows)
        entries.append(f"{label}={path}")
    output_path = tmp_path / "report.png"

    result = subprocess.run(
        [TestConstants.python_path, "-m", "isaaclab_arena.analysis.sensitivity.generate_report"]
        + ["--episode_results", *entries, "--output", str(output_path)],
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert result.returncode == 0, f"the report command failed:\n{result.stderr}"
    assert output_path.is_file()
