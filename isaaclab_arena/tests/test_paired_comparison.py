# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Test the paired comparison of runs that replayed the same recorded file, without Isaac Sim."""

import json
import math

import pytest

from isaaclab_arena.analysis.paired_comparison import (
    PairedSuccessComparison,
    compare_paired_success,
    episodes_by_start,
    main,
)


def _layout(start_index: int) -> dict:
    """The relation placement recorded for one row of the replayed file."""
    pose = {"position_xyz": [0.1 * start_index, 0.0, 0.8], "rotation_xyzw": [0.0, 0.0, 0.0, 1.0]}
    return {"layout_id": f"layout_{start_index:06d}", "poses": {"apple": pose}}


def _episode_records(
    successes: list[bool], finish_order: list[int], live_value: float = 0.0, with_layouts: bool = True, seed: int = 0
) -> list[dict]:
    """Episode records of a run that replayed one row per start, written in the order its episodes finished.

    Each record also holds a variation that was drawn live, not replayed, so its value differs between runs.
    """
    records = []
    for start_index in finish_order:
        record = {
            "replay_source_record_index": start_index,
            "seed": seed,
            "success": successes[start_index],
            "variations": {"camera.offset": [live_value + start_index]},
        }
        if with_layouts:
            record["placement"] = _layout(start_index)
        records.append(record)
    return records


def test_paired_counts_and_rates_follow_the_start_index():
    # Parallel episodes finish in a different order in each run.
    baseline = episodes_by_start(
        _episode_records([True, True, False, False, True, False], finish_order=[5, 4, 3, 2, 1, 0]), "baseline"
    )
    treatment = episodes_by_start(
        _episode_records([True, False, False, True, True, True], finish_order=[2, 0, 5, 1, 3, 4], live_value=0.5),
        "treatment",
    )

    comparison = compare_paired_success(baseline, treatment)

    assert comparison == PairedSuccessComparison(
        num_both_succeeded=2,
        num_only_baseline_succeeded=1,
        num_only_treatment_succeeded=2,
        num_neither_succeeded=1,
    )
    assert comparison.num_starts == 6
    assert comparison.baseline_success_rate == pytest.approx(3 / 6)
    assert comparison.treatment_success_rate == pytest.approx(4 / 6)
    assert comparison.success_rate_difference == pytest.approx(1 / 6)


@pytest.mark.parametrize(
    "num_only_baseline, num_only_treatment, expected_p_value",
    [
        (0, 0, 1.0),
        (5, 5, 1.0),
        # All 8 discordant starts favour one run: 2 * (1/2)**8.
        (0, 8, 2 / 256),
        # 1 of 4 discordant starts: 2 * P(X <= 1) for X ~ Binomial(4, 1/2) = 2 * 5/16.
        (1, 3, 10 / 16),
    ],
)
def test_mcnemar_p_value_is_exact(num_only_baseline, num_only_treatment, expected_p_value):
    comparison = PairedSuccessComparison(
        num_both_succeeded=3,
        num_only_baseline_succeeded=num_only_baseline,
        num_only_treatment_succeeded=num_only_treatment,
        num_neither_succeeded=2,
    )
    assert comparison.mcnemar_p_value == pytest.approx(expected_p_value)


_Z_95 = 1.959963984540054
"""Two-sided 95% quantile of the standard normal distribution."""


@pytest.mark.parametrize(
    "cells, expected_interval",
    [
        # Both runs succeed at all 10 starts: each Wilson interval is [10 / (10 + z^2), 1] and the runs do not
        # vary, so the interval is plus or minus z^2 / (10 + z^2).
        ((10, 0, 0, 0), (-(_Z_95**2) / (10 + _Z_95**2), _Z_95**2 / (10 + _Z_95**2))),
        # The runs disagree at every start: both rates are 16/32 with correlation -1, so the interval is plus or
        # minus the full width of the Wilson interval for 16 of 32.
        (
            (0, 16, 16, 0),
            (
                -2 * _Z_95 * math.sqrt(0.25 / 32 + _Z_95**2 / (4 * 32**2)) / (1 + _Z_95**2 / 32),
                2 * _Z_95 * math.sqrt(0.25 / 32 + _Z_95**2 / (4 * 32**2)) / (1 + _Z_95**2 / 32),
            ),
        ),
        # Positively correlated runs, where method 10 shrinks the correlation (20 * 3 - 2 * 7 > 32 / 2). The values
        # come from a separate implementation of the method.
        ((20, 2, 7, 3), (-0.03409, 0.33619)),
    ],
)
def test_success_rate_difference_interval_matches_newcombe(cells, expected_interval):
    comparison = PairedSuccessComparison(*cells)
    assert comparison.success_rate_difference_interval == pytest.approx(expected_interval, abs=1e-4)


def test_runs_must_replay_the_same_starts():
    three_starts = episodes_by_start(_episode_records([True] * 3, finish_order=[0, 1, 2]), "three")
    two_starts = episodes_by_start(_episode_records([True] * 3, finish_order=[0, 1]), "two")
    with pytest.raises(AssertionError, match=r"\[2\] only in the baseline"):
        compare_paired_success(three_starts, two_starts)
    with pytest.raises(AssertionError, match=r"\[2\] only in the treatment"):
        compare_paired_success(two_starts, three_starts)


def test_runs_that_started_from_different_layouts_are_rejected():
    baseline = episodes_by_start(_episode_records([True, False], finish_order=[0, 1]), "baseline")
    # Row 1 of another file reuses the layout id but places the apple elsewhere.
    treatment_records = _episode_records([True, False], finish_order=[0, 1])
    treatment_records[1]["placement"]["poses"]["apple"]["position_xyz"] = [0.5, 0.0, 0.8]
    treatment = episodes_by_start(treatment_records, "treatment")
    with pytest.raises(AssertionError, match="different layouts at start 1"):
        compare_paired_success(baseline, treatment)

    # A run that recorded no layout cannot be paired with one that did, whichever is the baseline.
    without_layouts = episodes_by_start(
        _episode_records([True, False], finish_order=[0, 1], with_layouts=False), "without"
    )
    with pytest.raises(AssertionError, match="different layouts at start 0"):
        compare_paired_success(without_layouts, baseline)
    with pytest.raises(AssertionError, match="different layouts at start 0"):
        compare_paired_success(baseline, without_layouts)


def test_runs_with_different_seeds_are_rejected():
    baseline = episodes_by_start(_episode_records([True, False], finish_order=[0, 1]), "baseline")
    # The second rebuild of a run adds one to its seed.
    treatment = episodes_by_start(_episode_records([True, False], finish_order=[0, 1], seed=1), "treatment")
    with pytest.raises(AssertionError, match="different seeds at start 0: 0 and 1"):
        compare_paired_success(baseline, treatment)


def test_a_second_episode_for_a_start_is_rejected():
    with pytest.raises(AssertionError, match="more than one episode for start 0"):
        episodes_by_start(_episode_records([True], finish_order=[0, 0]), "baseline")


def test_a_run_that_did_not_replay_is_rejected():
    with pytest.raises(AssertionError, match="Only runs that replay"):
        episodes_by_start([{"success": True}], "baseline")


# A task without a 'success' termination term records None; a hand-edited file may hold a string.
@pytest.mark.parametrize("success", [None, "false"])
def test_an_episode_without_a_boolean_success_is_rejected(success):
    records = _episode_records([success], finish_order=[0])
    with pytest.raises(AssertionError, match="no true or false success for start 0"):
        episodes_by_start(records, "baseline")


# Environments without relation placement record no layout, so the command notes that it could not check one.
@pytest.mark.parametrize("with_layouts", [True, False])
def test_command_line_prints_one_row_per_treatment(tmp_path, capsys, with_layouts):
    runs = {
        "pi05": _episode_records([True, False, False, True], finish_order=[3, 1, 0, 2], with_layouts=with_layouts),
        "gr00t": _episode_records([True] * 4, finish_order=[0, 1, 2, 3], with_layouts=with_layouts),
        "zero_action": _episode_records([False] * 4, finish_order=[2, 3, 0, 1], with_layouts=with_layouts),
    }
    paths = {}
    for name, records in runs.items():
        paths[name] = tmp_path / f"{name}.jsonl"
        paths[name].write_text("".join(json.dumps(record) + "\n" for record in records))

    main([
        "--baseline",
        f"pi05={paths['pi05']}",
        "--treatment",
        f"gr00t={paths['gr00t']}",
        "--treatment",
        f"zero_action={paths['zero_action']}",
    ])

    output = capsys.readouterr().out
    assert "Baseline: pi05" in output
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in output.splitlines() if line[:1] == "|"]
    assert rows[1:] == [
        ["gr00t", "4", "0.500", "1.000", "+0.500", "[-0.102, +0.850]", "0", "2", "0.5"],
        ["zero_action", "4", "0.500", "0.000", "-0.500", "[-0.850, +0.102]", "2", "0", "0.5"],
    ]
    assert ("recorded no placement" in output) == (not with_layouts)
