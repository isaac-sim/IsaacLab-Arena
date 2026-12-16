# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Compare the success of runs that replayed the same recorded file, start by start.

A start is one row of the replayed file. A run that replays a file stamps each episode with
``replay_source_record_index``, the row it started from, so runs that replayed the same file pair up episode by
episode on that index.

Example:
    python -m isaaclab_arena.analysis.paired_comparison \\
        --baseline pi05=outputs/<timestamp>/pi05/episode_results_rebuild0.jsonl \\
        --treatment gr00t=outputs/<timestamp>/gr00t/episode_results_rebuild0.jsonl
"""

from __future__ import annotations

import argparse
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from prettytable import PrettyTable
from scipy.stats import binomtest
from typing import Any

from isaaclab_arena.recording.episode_results import read_episode_records

START_INDEX_KEY = "replay_source_record_index"
"""Episode-record field holding the row of the replayed file that the episode started from."""


@dataclass(frozen=True)
class PairedSuccessComparison:
    """Success of a baseline run and a treatment run, counted per start."""

    num_both_succeeded: int
    """Starts where both runs succeeded."""

    num_only_baseline_succeeded: int
    """Starts where only the baseline run succeeded."""

    num_only_treatment_succeeded: int
    """Starts where only the treatment run succeeded."""

    num_neither_succeeded: int
    """Starts where neither run succeeded."""

    @property
    def num_starts(self) -> int:
        """Number of starts, each with one episode in both runs."""
        return (
            self.num_both_succeeded
            + self.num_only_baseline_succeeded
            + self.num_only_treatment_succeeded
            + self.num_neither_succeeded
        )

    @property
    def baseline_success_rate(self) -> float:
        """Fraction of starts the baseline run succeeded on."""
        return (self.num_both_succeeded + self.num_only_baseline_succeeded) / self.num_starts

    @property
    def treatment_success_rate(self) -> float:
        """Fraction of starts the treatment run succeeded on."""
        return (self.num_both_succeeded + self.num_only_treatment_succeeded) / self.num_starts

    @property
    def success_rate_difference(self) -> float:
        """Treatment minus baseline success rate."""
        return (self.num_only_treatment_succeeded - self.num_only_baseline_succeeded) / self.num_starts

    @property
    def success_rate_difference_interval(self) -> tuple[float, float]:
        """95% confidence interval for the treatment minus baseline success rate, as (low, high).

        Newcombe's hybrid score interval for paired outcomes (method 10 of Newcombe, Statistics in Medicine, 1998).
        """
        num_starts = self.num_starts
        num_baseline_successes = self.num_both_succeeded + self.num_only_baseline_succeeded
        num_treatment_successes = self.num_both_succeeded + self.num_only_treatment_succeeded
        baseline_rate = self.baseline_success_rate
        treatment_rate = self.treatment_success_rate
        baseline_low, baseline_high = _wilson_interval(num_baseline_successes, num_starts)
        treatment_low, treatment_high = _wilson_interval(num_treatment_successes, num_starts)

        # Correlation of the two runs' outcomes across starts. Newcombe shrinks a positive cross-product
        # difference by half the number of starts, and the correlation is zero when either run's outcome
        # does not vary.
        cross_product_difference = (
            self.num_both_succeeded * self.num_neither_succeeded
            - self.num_only_baseline_succeeded * self.num_only_treatment_succeeded
        )
        if cross_product_difference > 0:
            cross_product_difference = max(cross_product_difference - num_starts / 2, 0.0)
        marginal_product = (
            num_baseline_successes
            * (num_starts - num_baseline_successes)
            * num_treatment_successes
            * (num_starts - num_treatment_successes)
        )
        correlation = cross_product_difference / math.sqrt(marginal_product) if marginal_product > 0 else 0.0

        difference = self.success_rate_difference
        treatment_below = treatment_rate - treatment_low
        treatment_above = treatment_high - treatment_rate
        baseline_below = baseline_rate - baseline_low
        baseline_above = baseline_high - baseline_rate
        lower_margin = math.sqrt(
            treatment_below**2 - 2 * correlation * treatment_below * baseline_above + baseline_above**2
        )
        upper_margin = math.sqrt(
            treatment_above**2 - 2 * correlation * treatment_above * baseline_below + baseline_below**2
        )
        return difference - lower_margin, difference + upper_margin

    @property
    def mcnemar_p_value(self) -> float:
        """Two-sided exact McNemar p-value.

        The chance that the starts where only one run succeeded split at least this unevenly between the runs, if
        both runs succeed equally often.
        """
        num_discordant = self.num_only_baseline_succeeded + self.num_only_treatment_succeeded
        if num_discordant == 0:
            return 1.0
        return binomtest(self.num_only_treatment_succeeded, num_discordant, 0.5).pvalue


def episodes_by_start(records: Sequence[Mapping[str, Any]], run_name: str) -> dict[int, Mapping[str, Any]]:
    """Return one rebuild's episode records keyed by start, requiring one episode with a recorded success per start.

    Args:
        records: Episode records of one rebuild of the run.
        run_name: Name of the run, used in error messages.
    """
    episodes: dict[int, Mapping[str, Any]] = {}
    for record in records:
        assert START_INDEX_KEY in record, (
            f"Run '{run_name}' has an episode without '{START_INDEX_KEY}'. Only runs that replay a recorded"
            " variation file can be paired, so replay the file in the baseline run too."
        )
        start_index = int(record[START_INDEX_KEY])
        assert start_index not in episodes, (
            f"Run '{run_name}' has more than one episode for start {start_index}. Compare one rebuild per run, with"
            " at most one episode per row of the replayed file; the run that recorded the file cannot be paired."
        )
        assert isinstance(record.get("success"), bool), (
            f"Run '{run_name}' has no true or false success for start {start_index}. Tasks without a 'success'"
            " termination term record none."
        )
        episodes[start_index] = record
    return episodes


def compare_paired_success(
    baseline_episodes: Mapping[int, Mapping[str, Any]], treatment_episodes: Mapping[int, Mapping[str, Any]]
) -> PairedSuccessComparison:
    """Count where both, one, or neither run succeeded, pairing the runs' episodes by start.

    Both runs must cover the same starts. Paired episodes must also share their seed, and their relation placement
    when either recorded one; a different layout means the runs did not replay the same file.

    Args:
        baseline_episodes: The baseline run's episode records keyed by start, from episodes_by_start().
        treatment_episodes: The treatment run's episode records keyed by start, from episodes_by_start().
    """
    only_in_baseline = sorted(baseline_episodes.keys() - treatment_episodes.keys())
    only_in_treatment = sorted(treatment_episodes.keys() - baseline_episodes.keys())
    assert not only_in_baseline and not only_in_treatment, (
        f"The runs replayed different starts: {only_in_baseline} only in the baseline, {only_in_treatment} only in"
        " the treatment."
    )
    assert baseline_episodes, "Pairing needs at least one start."
    outcome_counts: Counter[tuple[bool, bool]] = Counter()
    for start_index, baseline_episode in baseline_episodes.items():
        treatment_episode = treatment_episodes[start_index]
        assert baseline_episode.get("seed") == treatment_episode.get("seed"), (
            f"The runs used different seeds at start {start_index}: {baseline_episode.get('seed')} and"
            f" {treatment_episode.get('seed')}. Pair runs with the same environment_builder.seed, and compare the"
            " same rebuild of each run."
        )
        assert baseline_episode.get("placement") == treatment_episode.get("placement"), (
            f"The runs started from different layouts at start {start_index}. Pair only runs that replayed the same"
            " file, with the placement recorded in it."
        )
        outcome_counts[baseline_episode["success"], treatment_episode["success"]] += 1
    return PairedSuccessComparison(
        num_both_succeeded=outcome_counts[True, True],
        num_only_baseline_succeeded=outcome_counts[True, False],
        num_only_treatment_succeeded=outcome_counts[False, True],
        num_neither_succeeded=outcome_counts[False, False],
    )


def _wilson_interval(num_successes: int, num_trials: int) -> tuple[float, float]:
    """95% Wilson score interval for a success rate, as (low, high)."""
    interval = binomtest(num_successes, num_trials).proportion_ci(0.95, method="wilson")
    return float(interval.low), float(interval.high)


def _name_and_path(argument: str) -> tuple[str, str]:
    """Split a ``NAME=PATH`` argument into the run name and its episode-results path."""
    name, separator, path = argument.partition("=")
    assert separator and name and path, f"Expected NAME=PATH, got '{argument}'."
    return name, path


def main(argv: Sequence[str] | None = None) -> None:
    """Print one row per treatment run, comparing its success with the baseline run's on the same starts."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--baseline",
        required=True,
        metavar="NAME=PATH",
        help="Name and episode-results JSONL of the baseline run.",
    )
    parser.add_argument(
        "--treatment",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Name and episode-results JSONL of a run to compare with the baseline. Repeat for several runs.",
    )
    args = parser.parse_args(argv)

    baseline_name, baseline_path = _name_and_path(args.baseline)
    baseline_episodes = episodes_by_start(read_episode_records(baseline_path), baseline_name)
    table = PrettyTable([
        "Treatment",
        "Starts",
        "Baseline rate",
        "Treatment rate",
        "Difference",
        "Difference 95% interval",
        "Only baseline",
        "Only treatment",
        "McNemar p",
    ])
    for argument in args.treatment:
        name, path = _name_and_path(argument)
        comparison = compare_paired_success(baseline_episodes, episodes_by_start(read_episode_records(path), name))
        table.add_row([
            name,
            comparison.num_starts,
            f"{comparison.baseline_success_rate:.3f}",
            f"{comparison.treatment_success_rate:.3f}",
            f"{comparison.success_rate_difference:+.3f}",
            "[{:+.3f}, {:+.3f}]".format(*comparison.success_rate_difference_interval),
            comparison.num_only_baseline_succeeded,
            comparison.num_only_treatment_succeeded,
            f"{comparison.mcnemar_p_value:.3g}",
        ])
    print(f"Baseline: {baseline_name}")
    print(table)
    if all(episode.get("placement") is None for episode in baseline_episodes.values()):
        print(
            "Note: the runs recorded no placement, so the command could not check that paired episodes started from"
            " the same layout and objects."
        )


if __name__ == "__main__":
    main()
