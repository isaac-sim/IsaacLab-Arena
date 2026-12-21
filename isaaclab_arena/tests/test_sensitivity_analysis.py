# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""End-to-end sensitivity-analysis tests on synthetic data with a known ground truth.

Each test fits a SensitivityAnalyzer on a dataset whose factor→outcome relationships are
planted by the synthetic module (brighter / lighter / closer / cube / oak raise success),
then asserts the posterior conditioned on success recovers them. The data is built in
memory, so these run on CPU without Isaac Sim. They cover both estimator paths: MNPE for a
mixed schema, NPE for a continuous-only one (3-D theta). The Run tests check that a report
compares several Runs on shared axes.
"""

from __future__ import annotations

import json
import numpy as np
import subprocess
import torch

import pytest
from sbi.inference.trainers.base import NeuralInference

from isaaclab_arena.analysis.sensitivity import analyzer as analyzer_module
from isaaclab_arena.analysis.sensitivity import generate_report as generate_report_module
from isaaclab_arena.analysis.sensitivity.analyzer import SensitivityAnalyzer
from isaaclab_arena.analysis.sensitivity.dataset import FactorSpec, SensitivityDataset
from isaaclab_arena.analysis.sensitivity.episode_results_reader import dataset_from_episode_results
from isaaclab_arena.analysis.sensitivity.generate_report import _entries_to_episode_results_by_run
from isaaclab_arena.analysis.sensitivity.plotting import MAX_RUNS_PER_REPORT, plot_marginals
from isaaclab_arena.analysis.sensitivity.sensitivity_run import (
    SensitivityRun,
    analyze_runs,
    assert_runs_share_factors,
    shared_factor_choices,
    shared_factor_ranges,
)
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


def _fail_if_fitted(*args, **kwargs):
    """Stand-in for SensitivityAnalyzer.fit that fails the test, for checks that must run before any fit."""
    pytest.fail("A Run was fitted before every Run was checked.")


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


def test_npe_draws_a_factor_without_effect_flat():
    """With no effect planted on light (NPE), about half of its success-conditioned samples fall in the middle half."""
    dataset = make_continuous_dataset(seed=0, light_weight=0.0)
    analyzer = SensitivityAnalyzer(dataset)

    torch.manual_seed(0)
    analyzer.fit()
    light = _factor_samples(analyzer, analyzer.sample_posterior(num_samples=_NUM_SAMPLES), "light_intensity")

    low, high = LIGHT.value_range
    quarter = (high - low) / 4
    middle_half_share = np.mean((light > low + quarter) & (light < high - quarter))
    # A flat curve puts half of the samples in the middle half. On this data the spline flow puts 0.48 there,
    # and sbi's default flow for NPE (MAF) put 0.68.
    assert 0.40 < middle_half_share < 0.58


def _write_jsonl(path, rows: list[dict]) -> None:
    """Write one JSON object per line to path."""
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_mnpe_fits_lighting_drawn_once_per_rebuild(tmp_path):
    """Two joined rebuilds, so light intensity took two values: MNPE fits and recovers the camera effect."""
    generator = torch.Generator().manual_seed(0)
    rows = []
    for intensity, hdr_image in [(1000.0, "home_office"), (3000.0, "billiard_hall")]:
        for _ in range(200):
            camera_offset = torch.rand(1, generator=generator).item()
            # A closer camera (smaller offset) raises success.
            success = torch.rand(1, generator=generator).item() < 0.9 - 0.8 * camera_offset
            variations = {
                "light.intensity": [intensity],
                "light.hdr_image": hdr_image,
                "camera.offset": [camera_offset],
            }
            rows.append({"success": success, "variations": variations})
    jsonl = tmp_path / "sensitivity_input.jsonl"
    _write_jsonl(jsonl, rows)
    dataset = dataset_from_episode_results(jsonl, outcome_names=["success"])
    analyzer = SensitivityAnalyzer(dataset)

    torch.manual_seed(0)
    analyzer.fit()
    samples = analyzer.sample_posterior(num_samples=_NUM_SAMPLES)

    assert tuple(samples.shape) == (_NUM_SAMPLES, 3)
    # Under this success rule, the offsets of successful episodes average about 0.37 on [0, 1].
    assert _factor_samples(analyzer, samples, "camera.offset[0]").mean() < 0.5


def test_analyzer_needs_a_continuous_factor():
    """MNPE can't fit categorical factors alone, so the analyzer stops before any fit."""
    factors = [FactorSpec("light.hdr_image", "categorical", choices=["billiard_hall", "home_office"])]
    dataset = SensitivityDataset(
        factors, torch.tensor([[0.0], [1.0], [0.0], [1.0]]), torch.tensor([[1.0], [0.0], [0.0], [1.0]])
    )

    with pytest.raises(AssertionError, match=r"Every factor is categorical \(light\.hdr_image\)"):
        SensitivityAnalyzer(dataset)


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


def test_analyze_runs_needs_binary_outcomes_and_a_0_or_1_observation():
    """An episode matches when every outcome equals the observation, which needs one 0/1 per outcome."""
    factors = [FactorSpec("value", "continuous", range=(0.0, 3.0))]
    theta = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    outcomes = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]])
    dataset = SensitivityDataset(factors, theta, outcomes, outcome_names=("success", "collision"))

    assert SensitivityRun("run", dataset, theta).num_observed_episodes(torch.tensor([1.0, 0.0])) == 2
    # Each of these fails before the slow fit starts.
    with pytest.raises(AssertionError, match="one value per outcome"):
        analyze_runs({"run": dataset}, torch.ones(1))
    with pytest.raises(AssertionError, match="a 0 or 1 for each outcome"):
        analyze_runs({"run": dataset}, torch.tensor([0.5, 0.0]))
    continuous_outcome = SensitivityDataset(factors, theta, torch.tensor([[0.2], [1.0], [0.0], [1.0]]))
    with pytest.raises(AssertionError, match="outcomes other than 0 and 1"):
        analyze_runs({"run": continuous_outcome}, torch.ones(1))


def test_analyze_runs_needs_five_matching_episodes_in_every_run(monkeypatch):
    """A Run with fewer than five episodes whose outcomes all equal the observation is rejected before any fit."""
    monkeypatch.setattr(SensitivityAnalyzer, "fit", _fail_if_fitted)
    factors = [FactorSpec("value", "continuous", range=(0.0, 9.0))]
    theta = torch.arange(10.0).unsqueeze(-1)
    outcome_names = ("success", "collision")
    # Five episodes succeeded without a collision, which is enough.
    matching = SensitivityDataset(
        factors, theta, torch.tensor([[1.0, 0.0]] * 5 + [[1.0, 1.0]] * 3 + [[0.0, 0.0]] * 2), outcome_names
    )
    # Four did. Every other episode succeeded or had no collision, which matches only one of the two outcomes.
    too_few = SensitivityDataset(
        factors, theta, torch.tensor([[1.0, 0.0]] * 4 + [[1.0, 1.0]] * 3 + [[0.0, 0.0]] * 3), outcome_names
    )

    with pytest.raises(AssertionError, match=r"Run 'too_few' has outcomes \[1\.0, 0\.0\] in 4 of its 10 episodes"):
        analyze_runs({"matching": matching, "too_few": too_few}, torch.tensor([1.0, 0.0]))


def test_analyze_runs_needs_five_episodes_per_choice_in_every_run(monkeypatch):
    """A Run with a categorical choice drawn in fewer than five episodes is rejected before any fit."""
    monkeypatch.setattr(SensitivityAnalyzer, "fit", _fail_if_fitted)
    factors = [
        FactorSpec("camera.offset", "continuous", range=(0.0, 1.0)),
        FactorSpec("light.hdr_image", "categorical", choices=["kitchen", "office", "workshop"]),
    ]
    offsets = torch.linspace(0.0, 1.0, 15)
    successes = torch.ones(15, 1)
    # Each choice was drawn in five episodes, which is enough.
    balanced = SensitivityDataset(
        factors, torch.stack([offsets, torch.tensor([0.0] * 5 + [1.0] * 5 + [2.0] * 5)], 1), successes
    )
    rare = SensitivityDataset(
        factors, torch.stack([offsets, torch.tensor([0.0] * 6 + [1.0] * 5 + [2.0] * 4)], 1), successes
    )

    with pytest.raises(
        AssertionError,
        match=(
            r"Run 'rare' has categorical choices drawn in fewer than 5 episodes: \{'light\.hdr_image': \{'workshop':"
            r" 4\}\}"
        ),
    ):
        analyze_runs({"balanced": balanced, "rare": rare}, torch.ones(1))


def test_analyze_runs_fits_a_rare_failure_and_a_rare_choice():
    """Five failures among 200 episodes, and a background drawn five times: the fit runs and samples at failure."""
    generator = torch.Generator().manual_seed(0)
    hdr_codes = torch.tensor([0.0] * 100 + [1.0] * 95 + [2.0] * 5)
    offsets = torch.rand(200, generator=generator)
    successes = torch.ones(200, 1)
    successes[torch.randperm(200, generator=generator)[:5]] = 0.0
    factors = [
        FactorSpec("camera.offset", "continuous", range=(0.0, 1.0)),
        FactorSpec("light.hdr_image", "categorical", choices=["kitchen", "office", "workshop"]),
    ]
    dataset = SensitivityDataset(factors, torch.stack([offsets, hdr_codes], 1), successes)

    (run,) = analyze_runs({"rare": dataset}, torch.zeros(1))

    assert tuple(run.posterior_samples.shape) == (_NUM_SAMPLES, 2)
    assert run.num_observed_episodes(torch.zeros(1)) == 5


class _StopAtSplit(Exception):
    """Stops a fit once sbi has split the episodes into training and validation."""


def _held_out_episode_indices(monkeypatch, dataset: SensitivityDataset) -> list[int]:
    """Indices of the episodes that sbi holds out for validation when a fit of dataset starts from torch seed 0."""
    split_episodes = NeuralInference.get_dataloaders
    held_out = []

    def record_split(inference, *args, **kwargs):
        split_episodes(inference, *args, **kwargs)
        held_out.extend(inference.val_indices.tolist())
        raise _StopAtSplit()

    with monkeypatch.context() as patch:
        patch.setattr(NeuralInference, "get_dataloaders", record_split)
        torch.manual_seed(0)
        with pytest.raises(_StopAtSplit):
            SensitivityAnalyzer(dataset).fit()
    return held_out


def _dataset_failing_at(episode_indices: list[int], num_episodes: int = 200) -> SensitivityDataset:
    """Two continuous factors over num_episodes episodes, which all succeed except those at episode_indices."""
    factors = [
        FactorSpec("camera.offset", "continuous", range=(0.0, 1.0)),
        FactorSpec("light", "continuous", range=(0.0, 1.0)),
    ]
    theta = torch.rand(num_episodes, 2, generator=torch.Generator().manual_seed(0))
    successes = torch.ones(num_episodes, 1)
    successes[episode_indices] = 0.0
    return SensitivityDataset(factors, theta, successes)


def test_analyze_runs_stops_when_sbi_holds_out_every_matching_episode(monkeypatch):
    """A Run whose failures all fall in sbi's held-out episodes fails after its fit; one failure in training is enough."""
    # The split depends only on the number of episodes and the seed, so every dataset here is split the same way.
    held_out = _held_out_episode_indices(monkeypatch, _dataset_failing_at([]))
    in_training = sorted(set(range(200)) - set(held_out))
    one_in_training = _dataset_failing_at(held_out[:4] + in_training[:1])
    all_held_out = _dataset_failing_at(held_out[:5])

    with pytest.raises(
        AssertionError, match=r"sbi held out all 5 episodes of Run 'all_held_out' with outcomes \[0\.0\]"
    ):
        analyze_runs({"one_in_training": one_in_training, "all_held_out": all_held_out}, torch.zeros(1))


def test_sample_posterior_stops_when_it_accepts_no_draws(monkeypatch):
    """Sampling a posterior fitted without any episode that matches the observation stops after the time limit."""
    held_out = _held_out_episode_indices(monkeypatch, _dataset_failing_at([]))
    monkeypatch.setattr(analyzer_module, "MAX_SAMPLING_SECONDS", 1.0)
    torch.manual_seed(0)
    analyzer = SensitivityAnalyzer(_dataset_failing_at(held_out[:5]))
    analyzer.fit()

    with pytest.raises(RuntimeError, match="max_sampling_time"):
        analyzer.sample_posterior(torch.zeros(1))


def _dataset_with_billiard_at(episode_indices: list[int], num_episodes: int = 200) -> SensitivityDataset:
    """A continuous factor and a background over num_episodes episodes; only those at episode_indices draw billiard."""
    generator = torch.Generator().manual_seed(0)
    offsets = torch.rand(num_episodes, generator=generator)
    hdr_codes = torch.ones(num_episodes)
    hdr_codes[episode_indices] = 0.0
    successes = (torch.rand(num_episodes, 1, generator=generator) < 0.5).float()
    factors = [
        FactorSpec("camera.offset", "continuous", range=(0.0, 1.0)),
        # Billiard comes first, so sbi fits without error when no training episode drew it.
        FactorSpec("light.hdr_image", "categorical", choices=["billiard", "office"]),
    ]
    return SensitivityDataset(factors, torch.stack([offsets, hdr_codes], 1), successes)


def test_analyze_runs_stops_when_sbi_holds_out_every_episode_of_a_choice(monkeypatch):
    """A Run whose billiard episodes all fall in sbi's held-out episodes fails after its fit; one in training is enough."""
    held_out = _held_out_episode_indices(monkeypatch, _dataset_with_billiard_at([]))
    in_training = sorted(set(range(200)) - set(held_out))
    one_in_training = _dataset_with_billiard_at(held_out[:4] + in_training[:1])
    all_held_out = _dataset_with_billiard_at(held_out[:5])

    with pytest.raises(
        AssertionError,
        match=(
            r"sbi held out every episode of Run 'all_held_out' that drew the categorical choices"
            r" \{'light\.hdr_image': \['billiard'\]\}"
        ),
    ):
        analyze_runs({"one_in_training": one_in_training, "all_held_out": all_held_out}, torch.ones(1))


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


_NUM_STAND_IN_SAMPLES = 100


def _stand_in_samples(
    dataset: SensitivityDataset, in_low_third: bool, codes_by_factor: dict[str, list[int]]
) -> torch.Tensor:
    """Posterior stand-ins: each continuous factor in the low or high third of its range, given categorical codes."""
    fractions = torch.linspace(0.0, 1.0 / 3.0, _NUM_STAND_IN_SAMPLES)
    if not in_low_third:
        fractions = 1.0 - fractions
    samples = torch.empty(_NUM_STAND_IN_SAMPLES, dataset.theta.shape[1])
    for factor in dataset.factors:
        column = dataset.factor_columns[factor.name]
        if factor.type == "continuous":
            low, high = factor.range
            samples[:, column] = (low + fractions * (high - low)).unsqueeze(-1)
        else:
            samples[:, column] = torch.tensor(codes_by_factor[factor.name], dtype=torch.float32).unsqueeze(-1)
    return samples


def _curve_peak(ax, run_label: str) -> float:
    """Factor value at which the Run's density curve in ax is highest."""
    curve = next(line for line in ax.get_lines() if line.get_label() == run_label)
    return float(curve.get_xdata()[np.argmax(curve.get_ydata())])


def test_plot_marginals_draws_every_run_on_shared_axes(tmp_path):
    """Each factor's panel draws every Run from its own samples in its own color, with choices lined up by name."""
    import matplotlib.pyplot as plt

    first = make_mixed_dataset(seed=0, num_episodes=200)
    # The second Run never drew the "can" object type, so its codes differ from the first Run's.
    second = _without_choice(make_mixed_dataset(seed=1, num_episodes=200), "object_type", "can")
    # The Runs' continuous samples sit in opposite thirds of each range and their choice counts are uneven, so a
    # curve drawn from the other Run's samples or a bar at the wrong choice changes what the assertions read.
    first_samples = _stand_in_samples(
        first,
        in_low_third=True,
        codes_by_factor={
            "object_type": [0] * 60 + [1] * 30 + [2] * 10,  # cube, can, mug
            "table_material": [0] * 20 + [1] * 30 + [2] * 50,  # oak, walnut, bamboo
        },
    )
    second_samples = _stand_in_samples(
        second,
        in_low_third=False,
        codes_by_factor={
            "object_type": [0] * 25 + [1] * 75,  # cube, mug
            "table_material": [0] * 70 + [1] * 20 + [2] * 10,
        },
    )
    runs = [SensitivityRun("first", first, first_samples), SensitivityRun("second", second, second_samples)]
    output_path = tmp_path / "report.png"

    figure = plot_marginals(runs, first.default_observation(), output_path=str(output_path))

    assert output_path.is_file()
    axes_by_factor = {ax.get_xlabel(): ax for ax in figure.axes if ax.get_xlabel()}
    assert set(axes_by_factor) == {factor.name for factor in first.factors}
    for ax in axes_by_factor.values():
        run_labels = [label for label in ax.get_legend_handles_labels()[1] if label in ("first", "second")]
        assert run_labels == ["first", "second"]
    # The title counts each Run's successful episodes.
    first_count = f"first: {int(first.x.sum())}/{first.num_episodes} episodes"
    second_count = f"second: {int(second.x.sum())}/{second.num_episodes} episodes"
    assert figure.get_suptitle() == f"Posterior marginals — {first_count}, {second_count} with success=1"

    # Each Run's density curve peaks in the third of the range that holds its own samples.
    for factor in first.factors:
        if factor.type == "continuous":
            low, high = factor.range
            assert _curve_peak(axes_by_factor[factor.name], "first") < low + (high - low) / 3
            assert _curve_peak(axes_by_factor[factor.name], "second") > high - (high - low) / 3

    # Both Runs' bars sit at their choice's position among all choices, side by side, as tall as each
    # choice's share of the Run's samples.
    object_type_ax = axes_by_factor["object_type"]
    assert [label.get_text() for label in object_type_ax.get_xticklabels()] == ["cube", "can", "mug"]
    first_bars, second_bars = object_type_ax.containers
    assert [bar.get_x() + bar.get_width() / 2 for bar in first_bars] == pytest.approx([-0.2, 0.8, 1.8])
    assert [bar.get_x() + bar.get_width() / 2 for bar in second_bars] == pytest.approx([0.2, 2.2])
    assert [bar.get_height() for bar in first_bars] == pytest.approx([0.6, 0.3, 0.1])
    assert [bar.get_height() for bar in second_bars] == pytest.approx([0.25, 0.75])
    first_bars, second_bars = axes_by_factor["table_material"].containers
    assert [bar.get_height() for bar in first_bars] == pytest.approx([0.2, 0.3, 0.5])
    assert [bar.get_height() for bar in second_bars] == pytest.approx([0.7, 0.2, 0.1])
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


def test_analyze_runs_fits_each_run_on_its_own_episodes():
    """Each Run gets its own posterior, which is the same when the Run is fitted alone."""
    datasets_by_run = {
        "light_sensitive": make_continuous_dataset(seed=0, num_episodes=300),
        "light_insensitive": make_continuous_dataset(seed=1, num_episodes=300, light_weight=0.0),
    }
    observation = torch.ones(1)

    runs = analyze_runs(datasets_by_run, observation)

    assert [run.label for run in runs] == ["light_sensitive", "light_insensitive"]
    for run in runs:
        assert run.dataset is datasets_by_run[run.label]
        assert tuple(run.posterior_samples.shape) == (_NUM_SAMPLES, 3)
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


def test_generate_report_takes_one_path_as_one_run(tmp_path, monkeypatch):
    """generate_report still takes a single episode_results.jsonl, as one Run labelled with its directory."""
    generator = np.random.default_rng(0)
    rows = []
    for _ in range(60):
        light = float(generator.uniform(0.0, 1000.0))
        rows.append({"success": generator.random() < light / 1000.0, "variations": {"light.intensity": [light]}})
    path = tmp_path / "pi0_run" / "episode_results_rebuild0.jsonl"
    path.parent.mkdir()
    _write_jsonl(path, rows)
    drawn_labels = []

    def record_drawn_labels(runs, observation, output_path):
        drawn_labels.extend(run.label for run in runs)

    monkeypatch.setattr(generate_report_module, "plot_marginals", record_drawn_labels)

    generate_report_module.generate_report(path, tmp_path / "report.png")

    assert drawn_labels == ["pi0_run"]


def test_report_command_draws_two_runs_in_one_figure(tmp_path):
    """The report command reads one labelled episode_results.jsonl per Run and draws them all in one figure."""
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
    assert "[INFO] Runs in the report: light_sensitive, light_insensitive" in result.stdout.splitlines()


def test_generate_report_limits_runs_before_reading_them(tmp_path):
    """A report of more Runs than it has colors stops before any Run is read or fitted."""
    # The files don't exist, so reading a Run before the check would fail with a different error.
    too_many_runs = {
        f"run{index}": tmp_path / f"run{index}" / "episode_results.jsonl" for index in range(MAX_RUNS_PER_REPORT + 1)
    }

    with pytest.raises(AssertionError, match=f"at most {MAX_RUNS_PER_REPORT} Runs; got {MAX_RUNS_PER_REPORT + 1}"):
        generate_report_module.generate_report(too_many_runs, tmp_path / "report.png")
