# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import matplotlib.pyplot as plt
import numpy as np
import re
from pathlib import Path
from scipy.stats import gaussian_kde
from typing import TYPE_CHECKING

from isaaclab_arena.analysis.sensitivity.sensitivity_run import (
    assert_runs_share_factors,
    shared_factor_choices,
    shared_factor_ranges,
)

if TYPE_CHECKING:
    import torch

    from isaaclab_arena.analysis.sensitivity.dataset import FactorSpec, SensitivityDataset
    from isaaclab_arena.analysis.sensitivity.sensitivity_run import SensitivityRun

_RUN_COLORS = ("steelblue", "indianred", "seagreen", "darkorange", "mediumpurple", "goldenrod")
"""Color of each Run, in report order."""

MAX_RUNS_PER_REPORT = len(_RUN_COLORS)
"""Most Runs one report draws, one color each."""

_PRIOR_COLOR = "grey"

_GROUP_WIDTH = 0.8
"""Width that the side-by-side bars of all Runs take up at one categorical choice."""


def plot_marginals(runs: list[SensitivityRun], observation: torch.Tensor, output_path: str | None = None):
    """Plot the posterior marginal of every factor in a single figure, for one or more Runs.

    A pure renderer: it draws already-sampled posterior draws and does not run inference.
    One panel per factor — a density curve for continuous factors, a probability bar chart
    for categorical ones, wrapped into a grid. Every Run is drawn in its own color on the same
    axes, so the Runs compare directly. Panels for components of the same vector variation share
    a y-axis, so their densities compare directly.

    Args:
        runs: The Runs to draw, in legend order, e.g. from analyze_runs. Labels must be unique and
            every Run must vary the same factors.
        observation: The outcome vector the Runs were conditioned on (shown in the title, with the
            number of each Run's episodes that match it).
        output_path: If given, save the figure here. The format follows the path's
            extension (.png, .pdf, …); parent directories are created.

    Returns:
        The matplotlib Figure.
    """
    labels = [run.label for run in runs]
    assert len(set(labels)) == len(labels), f"Run labels must be unique; got {labels}"
    assert len(runs) <= MAX_RUNS_PER_REPORT, f"A report draws at most {MAX_RUNS_PER_REPORT} Runs; got {len(runs)}"
    datasets = [run.dataset for run in runs]
    assert_runs_share_factors(dict(zip(labels, datasets)))
    factor_ranges = shared_factor_ranges(datasets)
    factor_choices = shared_factor_choices(datasets)
    factors = runs[0].dataset.factors
    # Wrap panels into a grid (at most 3 columns) so many factors stay readable.
    num_columns = min(3, len(factors))
    num_rows = math.ceil(len(factors) / num_columns)
    figure, axes = plt.subplots(num_rows, num_columns, figsize=(6.0 * num_columns, 4.5 * num_rows), squeeze=False)
    flat_axes = axes.flatten()
    continuous_axes_by_variation: dict[str, list] = {}
    for axis_index, factor in enumerate(factors):
        ax = flat_axes[axis_index]
        if factor.type == "continuous":
            _draw_continuous_marginals(ax, factor.name, factor_ranges[factor.name], runs)
            # Components of one vector variation (name[0], name[1], ...) share a scale.
            variation_name = re.sub(r"\[\d+\]$", "", factor.name)
            continuous_axes_by_variation.setdefault(variation_name, []).append(ax)
        else:
            _draw_categorical_marginals(ax, factor.name, factor_choices[factor.name], runs)
        ax.set_title(factor.name, fontsize=11)
    for unused_index in range(len(factors), len(flat_axes)):
        flat_axes[unused_index].axis("off")

    # Give the components of a vector variation a common y-axis so their densities compare directly.
    # A standalone scalar factor keeps its own scale, since unrelated factors can differ in magnitude.
    for grouped_axes in continuous_axes_by_variation.values():
        if len(grouped_axes) < 2:
            continue
        shared_top = max(grouped_ax.get_ylim()[1] for grouped_ax in grouped_axes)
        for grouped_ax in grouped_axes:
            grouped_ax.set_ylim(0, shared_top)

    observation_label = ", ".join(
        f"{name}={value:g}" for name, value in zip(runs[0].dataset.outcome_names, observation.tolist())
    )
    episode_counts = ", ".join(
        f"{run.label}: {run.num_observed_episodes(observation)}/{run.dataset.num_episodes} episodes" for run in runs
    )
    figure.suptitle(
        f"Posterior marginals — {episode_counts} with {observation_label}",
        fontsize=12,
        fontweight="bold",
    )
    figure.tight_layout(rect=[0, 0, 1, 0.95])

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
    return figure


def _draw_continuous_marginals(
    ax, factor_name: str, value_range: tuple[float, float], runs: list[SensitivityRun]
) -> None:
    """Posterior density of a continuous factor for each Run, on an axis that covers every Run's range.

    Draws each Run's KDE of its posterior samples over the Run's own range, marks the central 5-95% of
    the samples with dotted lines, and draws the Run's uniform prior as a flat reference over the same
    range. Reading the posterior against the prior shows whether conditioning on the outcome
    concentrated the factor, which a mean alone would miss for a factor swept symmetrically around its
    nominal value.
    """
    range_low, range_high = value_range
    for run_index, run in enumerate(runs):
        color = _RUN_COLORS[run_index]
        factor_samples = _factor_samples(run, factor_name)
        run_low, run_high = _factor_named(run.dataset, factor_name).range
        if float(np.std(factor_samples)) >= 1e-9:
            grid = np.linspace(run_low, run_high, 200)
            density = gaussian_kde(factor_samples)(grid)
            ax.plot(grid, density, color=color, linewidth=2, label=run.label)
            ax.fill_between(grid, 0, density, color=color, alpha=0.12)
            # Dotted lines rather than a shaded band, so the intervals of several Runs stay readable.
            low_percentile, high_percentile = np.percentile(factor_samples, [5, 95])
            ax.axvline(low_percentile, color=color, linestyle=":", linewidth=1.5, label=f"{run.label} 5-95%")
            ax.axvline(high_percentile, color=color, linestyle=":", linewidth=1.5)
        else:
            ax.axvline(float(np.mean(factor_samples)), color=color, linewidth=2, label=f"{run.label} constant")

        if run_high > run_low:
            # The uniform prior is the "no effect" reference the posterior is read against.
            ax.hlines(
                1.0 / (run_high - run_low),
                run_low,
                run_high,
                color=_PRIOR_COLOR,
                linestyle="--",
                linewidth=1.5,
                label="prior (uniform)" if run_index == 0 else None,
            )

    ax.set_ylim(bottom=0)
    ax.set_xlim(range_low, range_high)
    ax.set_xlabel(factor_name)
    ax.set_ylabel("posterior density")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)


def _draw_categorical_marginals(ax, factor_name: str, choices: list[str], runs: list[SensitivityRun]) -> None:
    """Bar chart of a categorical factor's posterior probability per choice, with one bar per Run.

    sbi returns categorical columns as floats over the integer-code support, so samples are
    rounded to the nearest code in [0, num_choices - 1] and tallied into frequencies. Each Run's
    bars sit at its choices' positions among the choices of all Runs.
    """
    for run_index, run in enumerate(runs):
        run_choices = _factor_named(run.dataset, factor_name).choices
        codes = np.clip(np.round(_factor_samples(run, factor_name)), 0, len(run_choices) - 1).astype(int)
        probabilities = np.bincount(codes, minlength=len(run_choices)) / len(codes)
        positions = _choice_positions(run_choices, choices) + _run_offset(run_index, len(runs))
        ax.bar(
            positions,
            probabilities,
            width=_GROUP_WIDTH / len(runs),
            color=_RUN_COLORS[run_index],
            alpha=0.8,
            label=run.label,
        )
    ax.set_xticks(range(len(choices)))
    ax.set_xticklabels(choices, rotation=30, ha="right")
    ax.set_xlim(-0.5, len(choices) - 0.5)
    ax.set_xlabel(factor_name)
    ax.set_ylabel("posterior probability")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3, axis="y")


def _run_offset(run_index: int, num_runs: int) -> float:
    """Offset of a Run's bar from its categorical choice's position, centring the Runs on it."""
    return (run_index - (num_runs - 1) / 2) * _GROUP_WIDTH / num_runs


def _choice_positions(run_choices: list[str], choices: list[str]) -> np.ndarray:
    """Position of each of a Run's choices among the choices of all Runs."""
    return np.array([choices.index(choice) for choice in run_choices], dtype=float)


def _factor_named(dataset: SensitivityDataset, factor_name: str) -> FactorSpec:
    """The dataset's factor with the given name."""
    return next(factor for factor in dataset.factors if factor.name == factor_name)


def _factor_samples(run: SensitivityRun, factor_name: str) -> np.ndarray:
    """A Run's posterior samples of one factor, as a 1D array."""
    return run.posterior_samples[:, run.dataset.factor_columns[factor_name]].squeeze(-1).cpu().numpy()
