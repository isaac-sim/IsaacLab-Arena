# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import matplotlib.pyplot as plt
import torch
from pathlib import Path

from isaaclab_arena.analysis.sensitivity.analyzer import SensitivityAnalyzer
from isaaclab_arena.analysis.sensitivity.episode_results_reader import dataset_from_episode_results
from isaaclab_arena.analysis.sensitivity.plotting import plot_marginals
from isaaclab_arena.analysis.sensitivity.success_rates import success_rates_by_factor


def generate_report(
    episode_results_path: str | Path,
    output_path: str | Path,
    outcome_names: list[str] | tuple[str, ...] = ("success",),
    factor_names: list[str] | tuple[str, ...] | None = None,
    observation: list[float] | None = None,
    seed: int | None = 0,
    num_bins: int = 5,
) -> Path:
    """Build a sensitivity report from an episode_results.jsonl, fit, and save a figure.

    The figure shows each factor's posterior marginal above its success rate per bin. The factor
    schema is discovered from the recorder's per-episode variation draws. The output format
    follows the output_path extension (.png, .pdf, …).

    Args:
        episode_results_path: episode_results.jsonl produced by the per-episode recorder.
        output_path: Destination figure file (parent dirs created if absent).
        outcome_names: Which per-episode outcome(s) to condition on.
        factor_names: Which recorded variations to analyze. None analyzes all of them.
        observation: Outcome values to condition on, one per outcome name. None conditions on
            success (1) for every binary outcome.
        seed: Seed for torch's global RNG so a report is reproducible. Pass None to leave the
            RNG untouched.
        num_bins: Number of bins for each continuous factor's success rate.

    Returns:
        The resolved output path.
    """
    # Estimator training (fit) and posterior sampling both draw from torch's global RNG in
    # sequence, so seeding once here makes the whole report reproducible.
    if seed is not None:
        torch.manual_seed(seed)

    dataset = dataset_from_episode_results(episode_results_path, outcome_names, factor_names)
    observation_tensor = (
        dataset.default_observation() if observation is None else torch.tensor(observation, dtype=torch.float32)
    )
    # Counting needs no fit, so invalid outcomes or bins fail here before the slow training.
    success_rates = success_rates_by_factor(dataset, observation_tensor, num_bins)

    analyzer = SensitivityAnalyzer(dataset)
    analyzer.fit()
    samples = analyzer.sample_posterior(observation_tensor)
    output_path = Path(output_path)
    plot_marginals(samples, dataset, observation_tensor, output_path=str(output_path), success_rates=success_rates)
    plt.close("all")
    print(f"[INFO] Wrote report → {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Build a sensitivity report (a posterior-marginal panel and a success-rate panel per factor) from an "
            "episode_results.jsonl. Output format follows the --output extension."
        )
    )
    parser.add_argument(
        "--episode_results",
        type=str,
        required=True,
        help="Path to episode_results.jsonl produced by the per-episode recorder.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="eval/sensitivity_report.png",
        help="Output figure file. Format follows the extension (.png, .pdf, …). Default: eval/sensitivity_report.png.",
    )
    parser.add_argument(
        "--outcome",
        type=str,
        nargs="+",
        default=["success"],
        help="Which per-episode outcome(s) to condition on (top-level field(s) in each row). Default: success.",
    )
    parser.add_argument(
        "--factors",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Which recorded variations to analyze (keys in each row's variations block, a vector "
            "variation keeps all its components). Default: all recorded variations."
        ),
    )
    parser.add_argument(
        "--observation",
        type=float,
        nargs="+",
        default=None,
        help=(
            "Outcome values to condition on, one per --outcome (in order). "
            "Outcomes are binary, so use 1 for success or 0 for failure. Defaults to 1 (success)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for torch's global RNG so a report is reproducible. Default: 0.",
    )
    parser.add_argument(
        "--num_bins",
        type=int,
        default=5,
        help="Number of bins for each continuous factor's success rate. Default: 5.",
    )
    args = parser.parse_args()

    generate_report(
        args.episode_results,
        args.output,
        outcome_names=args.outcome,
        factor_names=args.factors,
        observation=args.observation,
        seed=args.seed,
        num_bins=args.num_bins,
    )


if __name__ == "__main__":
    main()
