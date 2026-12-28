# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Read the per-episode recorder's output into SensitivityDatasets.

The output is read from an episode_results.jsonl, or from the Runs of an Experiment result. This
module is the only place that knows the recorder's on-disk format, so dataset.py stays a pure
in-memory container.
"""

from __future__ import annotations

import torch
from pathlib import Path
from typing import Any

from isaaclab_arena.analysis.sensitivity.dataset import FactorSpec, FactorType, SensitivityDataset
from isaaclab_arena.evaluation.arena_experiment_result import ArenaExperimentResult
from isaaclab_arena.evaluation.run_status import RunStatus
from isaaclab_arena.recording.episode_results import read_episode_records

_IMBALANCE_WARN_RATIO = 1.5
"""Warn when a categorical's most-sampled choice exceeds its least-sampled one by at least this factor."""


def dataset_from_episode_results(
    jsonl_path: str | Path,
    outcome_names: list[str] | tuple[str, ...] = ("success",),
    factor_names: list[str] | tuple[str, ...] | None = None,
) -> SensitivityDataset:
    """Build a SensitivityDataset from an episode_results.jsonl, discovering the factors from the data.

    Each line is one episode. The variations block holds the sampled factor draws, and the
    top-level fields named by outcome_names hold the outcomes. Other top-level fields are ignored.
    A number becomes a continuous factor, a numeric vector becomes one continuous factor per
    component (named key[i]), and a string becomes a categorical factor over its observed labels.

    Example line, one vector and one string factor:

        {"success": true,
         "variations": {"wrist_camera": [0.01, -0.02, 0.0], "hdr_image": "sunset"}}

    Args:
        jsonl_path: Path to the episode_results.jsonl, one JSON object per line.
        outcome_names: Top-level field(s) per line to use as outcomes.
        factor_names: Which recorded variations to analyze, by their variations-block name. A
            vector is selected by its base name and keeps every component. None analyzes all.

    Returns:
        A SensitivityDataset whose theta / x use the continuous-first layout the analyzers read.
    """
    return dataset_from_episode_records(_read_rows(jsonl_path), str(jsonl_path), outcome_names, factor_names)


def datasets_from_experiment_output(
    experiment_output_directory: str | Path,
    run_names: list[str] | tuple[str, ...] | None = None,
    outcome_names: list[str] | tuple[str, ...] = ("success",),
    factor_names: list[str] | tuple[str, ...] | None = None,
) -> dict[str, SensitivityDataset]:
    """Build one SensitivityDataset per Run of an Experiment, from the episodes of all the Run's rebuilds.

    Every Run read must have completed, since a failed Run's episodes may stop partway through the sweep.

    Args:
        experiment_output_directory: Experiment output directory holding arena_experiment_result.json.
        run_names: Which Runs to read, by unique name, in report order. None reads every Run of the
            Experiment.
        outcome_names: Top-level field(s) per episode to use as outcomes.
        factor_names: Which recorded variations to analyze, as in dataset_from_episode_results.

    Returns:
        Each Run's dataset, keyed by the Run's name.
    """
    experiment_result = ArenaExperimentResult.from_experiment_output(experiment_output_directory)
    run_names = list(run_names or experiment_result.runs)
    assert len(set(run_names)) == len(run_names), f"Each Run can be read once; got {run_names}."
    datasets_by_run = {}
    for run_name in run_names:
        assert run_name in experiment_result.runs, (
            f"The Experiment in {experiment_output_directory} has no Run {run_name!r}; its Runs are"
            f" {list(experiment_result.runs)}."
        )
        run_data = experiment_result.runs[run_name]
        assert run_data["status"] == RunStatus.COMPLETED.value, (
            f"Run {run_name!r} has status {run_data['status']!r}, so its episodes may stop partway through the"
            " sweep. Leave it out with --runs."
        )
        episodes = []
        for rebuild in run_data["rebuilds"]:
            episodes.extend(rebuild["episodes"])
        # Rows in error messages are counted across the Run's rebuilds.
        source = f"Run {run_name!r} (its rebuilds' episodes in order)"
        datasets_by_run[run_name] = dataset_from_episode_records(episodes, source, outcome_names, factor_names)
    return datasets_by_run


def dataset_from_episode_records(
    records: list[dict],
    source: str,
    outcome_names: list[str] | tuple[str, ...] = ("success",),
    factor_names: list[str] | tuple[str, ...] | None = None,
) -> SensitivityDataset:
    """Build a SensitivityDataset from episode records, discovering the factors as dataset_from_episode_results does.

    Args:
        records: One record per episode, each like a line of an episode_results.jsonl.
        source: Where the records come from, named in error messages.
        outcome_names: Top-level field(s) per record to use as outcomes.
        factor_names: Which recorded variations to analyze, as in dataset_from_episode_results.

    Returns:
        A SensitivityDataset whose theta / x use the continuous-first layout the analyzers read.
    """
    assert records, f"{source} has no episodes."
    factor_kinds, factor_values, factor_order = _discover_factor_values(records, outcome_names, source, factor_names)
    factors, theta = _build_factor_columns(factor_kinds, factor_values, factor_order, source)
    x = _build_outcome_columns(records, outcome_names, source)
    return SensitivityDataset(factors, theta, x, outcome_names)


def _read_rows(jsonl_path: str | Path) -> list[dict]:
    """Parse the JSONL file into a non-empty list of episode records."""
    rows = read_episode_records(jsonl_path)
    assert len(rows) > 0, f"Empty episode_results.jsonl at {jsonl_path}"
    return rows


def _flatten_variation_value(key: str, value: Any, row_index: int, source: str) -> list[tuple[str, float | str]]:
    """Turn one recorded variation draw into (factor_name, scalar) pairs.

    A numeric vector becomes one pair per component, each named key[i]. A bare number or string
    becomes a single pair under key. A bool is treated as a categorical label rather than a 0/1
    number.

    Args:
        key: The variation name, asset.variation.
        value: The recorded draw for one episode.
        row_index: Source row index, used in error messages.
        source: Where the rows come from, named in error messages.

    Returns:
        The (factor_name, scalar) pairs this draw contributes.
    """
    assert isinstance(value, (bool, int, float, str, list, tuple)), (
        f"Variation {key!r} in row {row_index} of {source} has unsupported value type "
        f"{type(value).__name__}: {value!r}. Expected a number, string, or numeric vector."
    )
    # bool is an int subclass, so check it before int/float and keep it categorical.
    if isinstance(value, bool):
        return [(key, str(value))]
    if isinstance(value, (int, float)):
        return [(key, float(value))]
    if isinstance(value, str):
        return [(key, value)]
    # list / tuple → one continuous scalar factor per component.
    # TODO(cvolk): components are named with an opaque positional suffix (key[0], key[1], ...),
    # so plots can't tell e.g. a camera's lateral axis from its depth axis. Follow-up PR: have
    # the recorder emit semantic component names (e.g. camera ROS frame x_right/y_down/z_forward)
    # rather than a bare vector, so the labels flow through this generic reader unchanged.
    assert len(value) > 0, f"Variation {key!r} in row {row_index} of {source} is an empty list."
    pairs: list[tuple[str, float | str]] = []
    for component_index, component in enumerate(value):
        assert isinstance(component, (int, float)) and not isinstance(component, bool), (
            f"Variation {key!r} in row {row_index} of {source} is a vector with a non-numeric "
            f"component at index {component_index}: {component!r}. Vector variations must be all-numeric."
        )
        pairs.append((f"{key}[{component_index}]", float(component)))
    return pairs


def _discover_factor_values(
    rows: list[dict],
    outcome_names: list[str] | tuple[str, ...],
    source: str,
    factor_names: list[str] | tuple[str, ...] | None,
) -> tuple[dict[str, str], dict[str, list[float | str]], list[str]]:
    """Scan the rows into per-factor value lists, checking the recorder contract.

    Flattens each row's variation draws (see _flatten_variation_value), keeps only the requested
    factor_names if given, and asserts every episode records the same factors and the requested
    outcomes. Returns the factor kinds, the per-row values, and the first-seen order.
    """
    selected = set(factor_names) if factor_names is not None else None
    if selected is not None:
        first_variations = rows[0].get("variations")
        assert isinstance(
            first_variations, dict
        ), f"Row 0 of {source} has no 'variations' block (or it is not a JSON object)."
        available = set(first_variations)
        missing = selected - available
        assert (
            not missing
        ), f"Requested factor(s) {sorted(missing)} not found in {source}; available variations: {sorted(available)}."

    factor_kinds: dict[str, str] = {}  # factor name → "continuous" | "categorical"
    factor_values: dict[str, list[float | str]] = {}  # factor name → per-row value, in row order
    factor_order: list[str] = []  # factor names in first-seen order, for a stable schema

    for row_index, row in enumerate(rows):
        assert "variations" in row and isinstance(row["variations"], dict), (
            f"Row {row_index} of {source} has no 'variations' block (or it is not a JSON object); "
            "episode_results rows must carry recorded variation draws."
        )
        seen_in_row: set[str] = set()
        for key, value in row["variations"].items():
            if selected is not None and key not in selected:
                continue
            for factor_name, scalar in _flatten_variation_value(key, value, row_index, source):
                kind = "categorical" if isinstance(scalar, str) else "continuous"
                if factor_name not in factor_kinds:
                    assert row_index == 0, (
                        f"Factor {factor_name!r} first appears in row {row_index} of {source}; "
                        "every episode must record the same variations."
                    )
                    factor_kinds[factor_name] = kind
                    factor_values[factor_name] = []
                    factor_order.append(factor_name)
                assert factor_kinds[factor_name] == kind, (
                    f"Factor {factor_name!r} is {factor_kinds[factor_name]} in earlier rows but {kind} "
                    f"in row {row_index} of {source}; a variation must keep a single type."
                )
                factor_values[factor_name].append(scalar)
                seen_in_row.add(factor_name)

        missing_in_row = [name for name in factor_order if name not in seen_in_row]
        assert not missing_in_row, (
            f"Row {row_index} of {source} is missing factor(s) {sorted(missing_in_row)}; "
            "every episode must record the same variations."
        )
        for name in outcome_names:
            assert name in row, (
                f"Row {row_index} of {source} is missing outcome field {name!r} "
                f"(requested outcomes: {list(outcome_names)})."
            )

    assert factor_order, f"No factors discovered in {source}: every row's 'variations' block was empty."
    return factor_kinds, factor_values, factor_order


def _build_factor_columns(
    factor_kinds: dict[str, str],
    factor_values: dict[str, list[float | str]],
    factor_order: list[str],
    source: str,
) -> tuple[list[FactorSpec], torch.Tensor]:
    """Turn the discovered per-factor values into the factor specs and the theta matrix.

    Continuous factors lead theta, then categoricals (integer-coded). A factor that took a single
    value is dropped (it carries no information, and a constant categorical breaks the estimator
    fit), and an all-constant input raises.
    """
    continuous_names = [name for name in factor_order if factor_kinds[name] == "continuous"]
    categorical_names = [name for name in factor_order if factor_kinds[name] == "categorical"]

    factors: list[FactorSpec] = []
    columns: list[torch.Tensor] = []
    dropped: list[str] = []
    for name in continuous_names:
        values = factor_values[name]
        lo, hi = min(values), max(values)
        if lo == hi:
            dropped.append(name)
            continue
        factors.append(FactorSpec(name=name, type=FactorType.CONTINUOUS, range=(lo, hi)))
        columns.append(torch.tensor(values, dtype=torch.float32).unsqueeze(1))
    for name in categorical_names:
        choices = sorted(set(factor_values[name]))
        if len(choices) == 1:
            dropped.append(name)
            continue
        _warn_if_unevenly_sampled(name, factor_values[name], choices)
        code_of = {choice: code for code, choice in enumerate(choices)}
        factors.append(FactorSpec(name=name, type=FactorType.CATEGORICAL, choices=choices))
        columns.append(
            torch.tensor([code_of[value] for value in factor_values[name]], dtype=torch.float32).unsqueeze(1)
        )

    if dropped:
        print(
            f"[INFO] Dropped {len(dropped)} constant factor(s) (single value across all episodes): {sorted(dropped)}."
        )
    assert factors, (
        f"All discovered factors in {source} are constant (each took a single value across all "
        "episodes). Nothing to analyze. Vary at least one factor."
    )
    return factors, torch.cat(columns, dim=1)


def _warn_if_unevenly_sampled(name: str, values: list[float | str], choices: list[str]) -> None:
    """Warn when a categorical's choices were sampled unevenly, since that biases its posterior.

    The analysis assumes factors were drawn from the uniform prior. Uneven draw counts per choice
    leak into the posterior (a no-effect factor then tracks its sampling frequency), so warn once
    the imbalance reaches _IMBALANCE_WARN_RATIO.
    """
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    if max(counts.values()) >= _IMBALANCE_WARN_RATIO * min(counts.values()):
        ordered_counts = {choice: counts[choice] for choice in choices}
        print(
            f"[WARNING] Categorical factor {name!r} was sampled unevenly across its choices "
            f"({ordered_counts}). Its posterior reflects this sampling frequency, not only its effect "
            "on the outcome. Balance the draws per choice for an unbiased result."
        )


def _build_outcome_columns(rows: list[dict], outcome_names: list[str] | tuple[str, ...], source: str) -> torch.Tensor:
    """Stack the requested top-level outcome fields into the x matrix, one column per outcome.

    Asserts each outcome value is numeric or boolean, so a stray non-numeric outcome fails with
    the same row-and-path context as a bad variation rather than a bare cast error.
    """
    columns: list[torch.Tensor] = []
    for name in outcome_names:
        values: list[float] = []
        for row_index, row in enumerate(rows):
            value = row[name]
            assert isinstance(value, (bool, int, float)), (
                f"Outcome {name!r} in row {row_index} of {source} is {type(value).__name__} {value!r}; "
                "outcomes must be numeric or boolean."
            )
            values.append(float(value))
        columns.append(torch.tensor(values, dtype=torch.float32).unsqueeze(1))
    return torch.cat(columns, dim=1)
