# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import matplotlib.pyplot as plt
import torch
from pathlib import Path

from isaaclab_arena.analysis.sensitivity.dataset import SensitivityDataset
from isaaclab_arena.analysis.sensitivity.episode_results_reader import (
    dataset_from_episode_results,
    datasets_from_experiment_output,
)
from isaaclab_arena.analysis.sensitivity.plotting import MAX_RUNS_PER_REPORT, plot_marginals
from isaaclab_arena.analysis.sensitivity.sensitivity_run import analyze_runs, format_matching_episode_counts


def generate_report(
    episode_results_path: str | Path,
    output_path: str | Path,
    outcome_names: list[str] | tuple[str, ...] = ("success",),
    factor_names: list[str] | tuple[str, ...] | None = None,
    observation: list[float] | None = None,
    seed: int | None = 0,
) -> Path:
    """Build a sensitivity report from an episode_results.jsonl, fit, and save a figure.

    The factor schema is discovered from the recorder's per-episode variation draws. The output
    format follows the output_path extension (.png, .pdf, …).

    Args:
        episode_results_path: episode_results.jsonl produced by the per-episode recorder.
        output_path: Destination figure file (parent dirs created if absent).
        outcome_names: Which per-episode outcome(s) to condition on.
        factor_names: Which recorded variations to analyze. None analyzes all of them.
        observation: Outcome values to condition on, one per outcome name. None conditions on
            success (1) for every binary outcome.
        seed: Seed for torch's global RNG so a report is reproducible. Pass None to leave the
            RNG untouched.

    Returns:
        The resolved output path.
    """
    dataset = dataset_from_episode_results(episode_results_path, outcome_names, factor_names)
    return _write_report({Path(episode_results_path).name: dataset}, output_path, outcome_names, observation, seed)


def generate_experiment_report(
    experiment_output_directory: str | Path,
    output_path: str | Path,
    run_names: list[str] | tuple[str, ...] | None = None,
    outcome_names: list[str] | tuple[str, ...] = ("success",),
    factor_names: list[str] | tuple[str, ...] | None = None,
    observation: list[float] | None = None,
    seed: int | None = 0,
) -> Path:
    """Build a sensitivity report that draws Runs of an Experiment on the same axes, fit, and save a figure.

    Each Run's episodes are read from the Experiment result across all the Run's rebuilds, and its
    posterior is fitted on them alone. The Runs must vary the same factors.

    Args:
        experiment_output_directory: Experiment output directory holding arena_experiment_result.json.
        output_path: Destination figure file (parent dirs created if absent).
        run_names: Which Runs to draw, in legend order. None draws every Run of the Experiment.
        outcome_names: Which per-episode outcome(s) to condition on.
        factor_names: Which recorded variations to analyze. None analyzes all of them.
        observation: Outcome values to condition on, one per outcome name. None conditions on
            success (1) for every binary outcome.
        seed: Seed for torch's global RNG, set before each Run's fit so a report is reproducible.
            Pass None to leave the RNG untouched.

    Returns:
        The resolved output path.
    """
    datasets_by_run = datasets_from_experiment_output(
        experiment_output_directory, run_names, outcome_names, factor_names
    )
    return _write_report(datasets_by_run, output_path, outcome_names, observation, seed)


def _write_report(
    datasets_by_run: dict[str, SensitivityDataset],
    output_path: str | Path,
    outcome_names: list[str] | tuple[str, ...],
    observation: list[float] | None,
    seed: int | None,
) -> Path:
    """Print each Run's matching episodes per factor value, then fit and draw each Run's posterior.

    Args:
        datasets_by_run: Each Run's episodes, keyed by the Run's label, in legend order.
        output_path: Destination figure file (parent dirs created if absent).
        outcome_names: The outcomes the datasets were built with.
        observation: Outcome values to condition on, one per outcome name. None conditions on
            success (1) for every outcome.
        seed: Seed for torch's global RNG, set before each Run's fit. None leaves the RNG untouched.

    Returns:
        The resolved output path.
    """
    assert (
        len(datasets_by_run) <= MAX_RUNS_PER_REPORT
    ), f"A report draws at most {MAX_RUNS_PER_REPORT} Runs; got {len(datasets_by_run)}"
    # The counts below check that the outcomes are binary, and name the Run whose outcomes are not.
    observation_tensor = (
        torch.ones(len(outcome_names)) if observation is None else torch.tensor(observation, dtype=torch.float32)
    )
    print(f"[INFO] Runs in the report: {', '.join(datasets_by_run)}")
    print(format_matching_episode_counts(datasets_by_run, observation_tensor))
    runs = analyze_runs(datasets_by_run, observation_tensor, seed=seed)
    output_path = Path(output_path)
    plot_marginals(runs, observation_tensor, output_path=str(output_path))
    plt.close("all")
    print(f"[INFO] Wrote report → {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Build a sensitivity report (one posterior-marginal panel per factor) from an episode_results.jsonl,"
            " or from Runs of an Experiment drawn on shared axes. Output format follows the --output extension."
        )
    )
    episode_source = parser.add_mutually_exclusive_group(required=True)
    episode_source.add_argument(
        "--episode_results",
        type=str,
        help="Path to episode_results.jsonl produced by the per-episode recorder.",
    )
    episode_source.add_argument(
        "--experiment_output_directory",
        type=str,
        help=(
            "Experiment output directory holding arena_experiment_result.json. The report reads each Run's"
            " episodes from it, across all the Run's rebuilds, and draws the Runs on shared axes."
        ),
    )
    parser.add_argument(
        "--runs",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Runs of --experiment_output_directory to draw, by name, in legend order. Default: every Run of the"
            " Experiment."
        ),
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
        help="Seed for torch's global RNG, set before each Run's fit, so a report is reproducible. Default: 0.",
    )
    args = parser.parse_args()

    if args.episode_results is not None:
        assert args.runs is None, "--runs selects Runs of --experiment_output_directory, not of --episode_results."
        generate_report(
            args.episode_results,
            args.output,
            outcome_names=args.outcome,
            factor_names=args.factors,
            observation=args.observation,
            seed=args.seed,
        )
    else:
        generate_experiment_report(
            args.experiment_output_directory,
            args.output,
            run_names=args.runs,
            outcome_names=args.outcome,
            factor_names=args.factors,
            observation=args.observation,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
