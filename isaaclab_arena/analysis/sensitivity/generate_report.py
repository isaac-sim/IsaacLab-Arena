# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import matplotlib.pyplot as plt
import torch
from pathlib import Path

from isaaclab_arena.analysis.sensitivity.episode_results_reader import dataset_from_episode_results
from isaaclab_arena.analysis.sensitivity.plotting import MAX_RUNS_PER_REPORT, plot_marginals
from isaaclab_arena.analysis.sensitivity.sensitivity_run import analyze_runs


def generate_report(
    episode_results_by_run: dict[str, str | Path] | str | Path,
    output_path: str | Path,
    outcome_names: list[str] | tuple[str, ...] = ("success",),
    factor_names: list[str] | tuple[str, ...] | None = None,
    observation: list[float] | None = None,
    seed: int | None = 0,
) -> Path:
    """Build a sensitivity report from the episode_results.jsonl of one or more Runs, fit, and save a figure.

    The figure shows each factor's posterior marginal, with every Run drawn on the same axes. The
    factor schema is discovered from the recorder's per-episode variation draws, and every Run must
    vary the same factors. The output format follows the output_path
    extension (.png, .pdf, …).

    Args:
        episode_results_by_run: Each Run's episode_results.jsonl, produced by the per-episode
            recorder, keyed by the Run's label, in legend order. A single path is one Run, labelled
            with its parent directory.
        output_path: Destination figure file (parent dirs created if absent).
        outcome_names: Which per-episode outcome(s) to condition on.
        factor_names: Which recorded variations to analyze. None analyzes all of them.
        observation: Outcome values to condition on, one per outcome name. None conditions on
            success (1) for every binary outcome.
        seed: Seed for torch's global RNG, set before each Run's fit so a report is reproducible.
            Pass None to leave the RNG untouched.

    Returns:
        The resolved output path.
    """
    if isinstance(episode_results_by_run, (str, Path)):
        episode_results_by_run = {_label_from_path(Path(episode_results_by_run)): episode_results_by_run}
    # Checked before reading any Run, so a report with too many Runs stops before minutes of fitting.
    assert (
        len(episode_results_by_run) <= MAX_RUNS_PER_REPORT
    ), f"A report draws at most {MAX_RUNS_PER_REPORT} Runs; got {len(episode_results_by_run)}"
    datasets_by_run = {
        label: dataset_from_episode_results(path, outcome_names, factor_names)
        for label, path in episode_results_by_run.items()
    }
    print(f"[INFO] Runs in the report: {', '.join(datasets_by_run)}")
    first_dataset = next(iter(datasets_by_run.values()))
    observation_tensor = (
        first_dataset.default_observation() if observation is None else torch.tensor(observation, dtype=torch.float32)
    )
    runs = analyze_runs(datasets_by_run, observation_tensor, seed=seed)
    output_path = Path(output_path)
    plot_marginals(runs, observation_tensor, output_path=str(output_path))
    plt.close("all")
    print(f"[INFO] Wrote report → {output_path}")
    return output_path


def _entries_to_episode_results_by_run(entries: list[str]) -> dict[str, Path]:
    """Map each Run's label to its episode_results.jsonl, from label=path or bare path entries.

    A bare path is labelled with its parent directory, which Arena names after the Run. An entry that
    names an existing file is a bare path, even if the path contains "=".

    Args:
        entries: One entry per Run, either label=path or a bare path.

    Returns:
        Each Run's episode_results.jsonl path, keyed by its label, in the order of entries.
    """
    episode_results_by_run: dict[str, Path] = {}
    for entry in entries:
        if "=" in entry and not Path(entry).is_file():
            label, path = entry.split("=", 1)
            assert label, f"Entry {entry!r} has an empty label; write it as label=path."
            path = Path(path)
        else:
            path = Path(entry)
            label = _label_from_path(path)
        assert (
            label not in episode_results_by_run
        ), f"Two Runs are labelled {label!r}; label each one as label=path, for example pi0={entry}."
        episode_results_by_run[label] = path
    return episode_results_by_run


def _label_from_path(path: Path) -> str:
    """Label for a Run given by an unlabelled path: its parent directory, which Arena names after the Run."""
    return path.parent.name or path.stem


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Build a sensitivity report (one posterior-marginal panel per factor) from the episode_results.jsonl"
            " of one or more Runs, drawn on shared axes. Output format follows the --output extension."
        )
    )
    parser.add_argument(
        "--episode_results",
        type=str,
        nargs="+",
        required=True,
        help=(
            "episode_results.jsonl produced by the per-episode recorder, one per Run to compare, each as"
            " label=path or a path. A bare path is labelled with its parent directory, the Run's name."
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

    generate_report(
        _entries_to_episode_results_by_run(args.episode_results),
        args.output,
        outcome_names=args.outcome,
        factor_names=args.factors,
        observation=args.observation,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
