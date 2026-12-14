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

if TYPE_CHECKING:
    import torch

    from isaaclab_arena.analysis.sensitivity.dataset import FactorSpec, SensitivityDataset
    from isaaclab_arena.analysis.sensitivity.success_rates import FactorBin, SuccessCount, SuccessRates

_CONTINUOUS_COLOR = "steelblue"
_CATEGORICAL_COLOR = "steelblue"
_PRIOR_COLOR = "grey"
_OVERALL_RATE_COLOR = "grey"


def plot_marginals(
    samples: torch.Tensor,
    dataset: SensitivityDataset,
    observation: torch.Tensor,
    success_rates: SuccessRates,
    output_path: str | None = None,
):
    """Plot every factor's posterior marginal above its success rate per bin, in a single figure.

    A pure renderer: it draws already-sampled posterior draws and already-counted success rates,
    and does not run inference. Each factor gets a posterior panel — a density curve for
    continuous factors, a probability bar chart for categorical ones — with its success-rate
    panel beneath it on the same x-axis. Factors are wrapped into a grid. Posterior panels for
    components of the same vector variation share a y-axis, so their densities compare directly.

    Args:
        samples: ``(num_samples, num_factors)`` posterior draws in the dataset's factor
            layout (continuous-first, original units), e.g. from ``SensitivityAnalyzer.sample_posterior``.
        dataset: The dataset, for the factor schema and column layout.
        observation: The outcome vector the samples were conditioned on (shown in the title).
        success_rates: Success counts of the same dataset at the same observation, e.g. from
            ``success_rates_by_factor``.
        output_path: If given, save the figure here. The format follows the path's
            extension (.png, .pdf, …); parent directories are created.

    Returns:
        The matplotlib Figure.
    """
    samples = samples.cpu().numpy()
    factors = dataset.factors
    observation_label = ", ".join(
        f"{name}={value:g}" for name, value in zip(dataset.outcome_names, observation.tolist())
    )
    # Wrap factors into a grid (at most 3 columns) so many factors stay readable. Each factor
    # takes two rows of the grid: its posterior panel and, beneath it, its success-rate panel.
    num_columns = min(3, len(factors))
    num_factor_rows = math.ceil(len(factors) / num_columns)
    num_rows = 2 * num_factor_rows
    figure, axes = plt.subplots(num_rows, num_columns, figsize=(6.0 * num_columns, 4.5 * num_rows), squeeze=False)
    continuous_axes_by_variation: dict[str, list] = {}
    for axis_index, factor in enumerate(factors):
        factor_row, column = divmod(axis_index, num_columns)
        ax = axes[2 * factor_row, column]
        factor_samples = samples[:, dataset.factor_columns[factor.name]].squeeze(-1)
        if factor.type == "continuous":
            _draw_continuous_marginal(ax, factor, factor_samples)
            # Components of one vector variation (name[0], name[1], ...) share a scale.
            variation_name = re.sub(r"\[\d+\]$", "", factor.name)
            continuous_axes_by_variation.setdefault(variation_name, []).append(ax)
        else:
            _draw_categorical_marginal(ax, factor, factor_samples)
        ax.set_title(factor.name, fontsize=11)
        rate_ax = axes[2 * factor_row + 1, column]
        _draw_success_rates(
            rate_ax, factor, success_rates.bins_by_factor[factor.name], success_rates.overall, observation_label
        )
        rate_ax.set_xlim(ax.get_xlim())
    for unused_index in range(len(factors), num_factor_rows * num_columns):
        factor_row, column = divmod(unused_index, num_columns)
        axes[2 * factor_row, column].axis("off")
        axes[2 * factor_row + 1, column].axis("off")

    # Give the components of a vector variation a common y-axis so their densities compare directly.
    # A standalone scalar factor keeps its own scale, since unrelated factors can differ in magnitude.
    for grouped_axes in continuous_axes_by_variation.values():
        if len(grouped_axes) < 2:
            continue
        shared_top = max(grouped_ax.get_ylim()[1] for grouped_ax in grouped_axes)
        for grouped_ax in grouped_axes:
            grouped_ax.set_ylim(0, shared_top)

    figure.suptitle(
        f"Posterior marginals and success rates — {dataset.num_episodes} episodes  (observed: {observation_label})",
        fontsize=12,
        fontweight="bold",
    )
    figure.tight_layout(rect=[0, 0, 1, 0.95])

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
    return figure


def _draw_continuous_marginal(ax, factor: FactorSpec, factor_samples: np.ndarray) -> None:
    """Posterior density of a continuous factor over its swept range.

    Draws the KDE of the posterior samples, the uniform prior as a flat reference, and shades
    the central 5-95% of the posterior. Reading the posterior against the prior shows whether
    conditioning on the outcome concentrated the factor, which a mean alone would miss for a
    factor swept symmetrically around its nominal value.
    """
    range_low, range_high = factor.range
    span = range_high - range_low

    if float(np.std(factor_samples)) >= 1e-9:
        grid = np.linspace(range_low, range_high, 200)
        density = gaussian_kde(factor_samples)(grid)
        ax.plot(grid, density, color=_CONTINUOUS_COLOR, linewidth=2, label="posterior")
        ax.fill_between(grid, 0, density, color=_CONTINUOUS_COLOR, alpha=0.2)
        ax.set_ylim(bottom=0)
        low_percentile, high_percentile = np.percentile(factor_samples, [5, 95])
        ax.axvspan(low_percentile, high_percentile, color=_CONTINUOUS_COLOR, alpha=0.15, label="5-95%")
    else:
        ax.axvline(float(np.mean(factor_samples)), color=_CONTINUOUS_COLOR, linewidth=2, label="constant")
        ax.set_ylim(bottom=0)

    if span > 0:
        # The uniform prior is the "no effect" reference the posterior is read against.
        ax.axhline(1.0 / span, color=_PRIOR_COLOR, linestyle="--", linewidth=1.5, label="prior (uniform)")

    ax.set_xlim(range_low, range_high)
    ax.set_xlabel(factor.name)
    ax.set_ylabel("posterior density")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)


def _draw_categorical_marginal(ax, factor: FactorSpec, factor_samples: np.ndarray) -> None:
    """Bar chart of a categorical factor's posterior probability per choice.

    sbi returns categorical columns as floats over the integer-code support, so samples are
    rounded to the nearest code in [0, num_choices - 1] and tallied into frequencies.
    """
    assert factor.choices is not None
    num_choices = len(factor.choices)
    codes = np.clip(np.round(factor_samples), 0, num_choices - 1).astype(int)
    probabilities = np.bincount(codes, minlength=num_choices) / len(codes)

    ax.bar(range(num_choices), probabilities, color=_CATEGORICAL_COLOR, alpha=0.8)
    ax.set_xticks(range(num_choices))
    ax.set_xticklabels(factor.choices, rotation=30, ha="right")
    ax.set_xlabel(factor.name)
    ax.set_ylabel("posterior probability")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3, axis="y")


def _draw_success_rates(
    ax, factor: FactorSpec, bins: list[FactorBin], overall: SuccessCount, observation_label: str
) -> None:
    """Success rate of each bin of one factor, with a 95% Wilson interval.

    The dashed line is the overall success rate, which the bins scatter around when the factor has
    no effect. Each point is labelled with its successes and episodes. For a continuous factor, a
    light horizontal bar spans the values of the bin's episodes.
    """
    positions = np.array([factor_bin.position for factor_bin in bins])
    rates = np.array([factor_bin.count.rate for factor_bin in bins])
    intervals = np.array([factor_bin.count.wilson_interval() for factor_bin in bins])
    # The Wilson interval contains the rate, so the clip only removes rounding error.
    error_below = np.clip(rates - intervals[:, 0], 0.0, None)
    error_above = np.clip(intervals[:, 1] - rates, 0.0, None)

    overall_label = f"overall ({overall.num_successes}/{overall.num_episodes})"
    ax.axhline(overall.rate, color=_OVERALL_RATE_COLOR, linestyle="--", linewidth=1.5, label=overall_label)
    if factor.type == "continuous":
        value_ranges = np.array([factor_bin.value_range for factor_bin in bins])
        ax.hlines(
            rates,
            value_ranges[:, 0],
            value_ranges[:, 1],
            color=_CONTINUOUS_COLOR,
            alpha=0.35,
            linewidth=4,
            label="bin value range",
        )
    # Bins at either end of the range sit on the axis limits, so their markers are not clipped.
    ax.errorbar(
        positions,
        rates,
        yerr=[error_below, error_above],
        fmt="o-" if factor.type == "continuous" else "o",
        color=_CONTINUOUS_COLOR,
        capsize=4,
        label="bin, 95% interval",
        clip_on=False,
    )
    for factor_bin in bins:
        ax.annotate(
            f"{factor_bin.count.num_successes}/{factor_bin.count.num_episodes}",
            (factor_bin.position, factor_bin.count.rate),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
            annotation_clip=False,
        )

    if factor.type == "categorical":
        ax.set_xticks(range(len(factor.choices)))
        ax.set_xticklabels(factor.choices, rotation=30, ha="right")
    # Pad past 0 and 1 so markers and count labels at those rates stay visible.
    ax.set_ylim(-0.05, 1.1)
    ax.set_xlabel(factor.name)
    ax.set_ylabel(f"rate of {observation_label}")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
