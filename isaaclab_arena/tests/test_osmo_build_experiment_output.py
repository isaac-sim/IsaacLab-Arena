# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Verify building one Experiment output from exact Experiment Runner task outputs."""

import json
import subprocess
import yaml
from pathlib import Path
from unittest.mock import patch

import pytest

from isaaclab_arena.evaluation.arena_experiment_result import (
    ARENA_AGGREGATED_RESOURCE_USAGE_FILENAME,
    ARENA_AGGREGATED_TIMINGS_FILENAME,
    ARENA_EXPERIMENT_RESULT_FILENAME,
    ARENA_SINGLE_RUN_RESOURCE_USAGE_FILENAME,
    ARENA_SINGLE_RUN_TIMINGS_FILENAME,
)
from isaaclab_arena.evaluation.experiment_resource_usage import (
    aggregate_experiment_resource_usage,
    write_run_resource_usage,
)
from isaaclab_arena.evaluation.experiment_timings import aggregate_experiment_timings, write_run_timings
from isaaclab_arena.evaluation.run_status import RunStatus
from isaaclab_arena.tests.utils.constants import TestConstants
from isaaclab_arena.utils.compute_resource.compute_resource_usage import ResourceUsage
from isaaclab_arena.utils.git_stamp import GitStamp
from isaaclab_arena.visualization.report import RunExecutionReport
from isaaclab_arena_benchmarking.benchmarks import registry
from isaaclab_arena_benchmarking.benchmarks.success_rate.success_rate_exporter import SuccessRateKpiExporter
from isaaclab_arena_benchmarking.tests.utils.influxdb_kpi_records_validation import (
    assert_influxdb_kpi_records_are_valid,
)
from osmo.scripts import build_experiment_output as build_experiment_output_script
from osmo.scripts.build_experiment_output import (
    ARENA_EXPERIMENT_DEFINITION_FILENAME,
    EXPERIMENT_RUNNER_RESULT_FILE_NAME,
    build_experiment_output,
    collect_run_outputs_into_experiment_output,
    load_experiment_runner_output_directories_by_run_name,
    load_experiment_runner_result,
    main,
    read_experiment_name_and_kpi_exporters,
)

START_TIMESTAMP_NS = 1792799000000000000
END_TIMESTAMP_NS = 1792800000000000000
GIT_SHA = "0123456789abcdef0123456789abcdef01234567"
GIT_BRANCH = "feature/provenance"
EXPERIMENT_NAME = "pnp_benchmark"
KPI_EXPORTERS = ["success_rate", "timing"]


def _run_metadata(environment_name: str, policy_variant: str) -> dict[str, object]:
    return {
        "environment": {
            "name": environment_name,
            "definition": f"definitions/{environment_name}.yaml",
            "tags": ["pick_and_place"],
        },
        "policy_variant": policy_variant,
    }


def _write_run_output(run_output_directory: Path, run_name: str, success: bool) -> None:
    run_output_directory.mkdir(parents=True)
    episode_result = {
        "job_name": run_name,
        "env_id": 0,
        "episode_in_env": 0,
        "success": success,
    }
    (run_output_directory / "episode_results_rebuild0.jsonl").write_text(
        json.dumps(episode_result) + "\n",
        encoding="utf-8",
    )


def _timing_record(name: str, count: int, total_ms: float) -> dict[str, object]:
    return {
        "type": "timing",
        "name": name,
        "app_name": "experiment_runner",
        "count": count,
        "mean_ms": total_ms / count,
        "total_ms": total_ms,
        "min_ms": total_ms / count,
        "max_ms": total_ms / count,
        "p10_ms": total_ms / count,
        "p50_ms": total_ms / count,
        "p90_ms": total_ms / count,
    }


def _write_run_timings(
    experiment_runner_output_directory: Path,
    run_name: str,
    timing_records: list[dict[str, object]],
) -> None:
    """Write the timings the Experiment Runner leaves: one file in the Run directory and the aggregate beside it."""
    run_output_directory = experiment_runner_output_directory / run_name
    with patch("isaaclab_arena_relations.utils.timer.get_timer_stats_json", return_value=timing_records):
        write_run_timings(run_output_directory)
    aggregate_experiment_timings(experiment_runner_output_directory, [run_name])
    usage = ResourceUsage()
    usage.vram.update(100.0)
    write_run_resource_usage(run_output_directory, usage)
    aggregate_experiment_resource_usage(experiment_runner_output_directory, [run_name])


def _write_experiment_runner_result(
    experiment_runner_output_directory: Path,
    execution_status: RunStatus,
    process_exit_code: int,
    run_metadata_by_name: dict[str, dict[str, object]],
    start_timestamp_ns: int = START_TIMESTAMP_NS,
    end_timestamp_ns: int = END_TIMESTAMP_NS,
    git_sha: str = GIT_SHA,
    git_branch: str = GIT_BRANCH,
) -> None:
    experiment_runner_output_directory.mkdir(parents=True, exist_ok=True)
    (experiment_runner_output_directory / EXPERIMENT_RUNNER_RESULT_FILE_NAME).write_text(
        json.dumps({
            "execution_status": execution_status.value,
            "process_exit_code": process_exit_code,
            "start_timestamp_ns": start_timestamp_ns,
            "end_timestamp_ns": end_timestamp_ns,
            "git_sha": git_sha,
            "git_branch": git_branch,
            "runs": run_metadata_by_name,
        })
        + "\n",
        encoding="utf-8",
    )


def test_loads_experiment_runner_output_directories_as_paths(tmp_path):
    experiment_runner_output_directories_file_path = tmp_path / "experiment-runner-output-directories.json"
    experiment_runner_output_directory = tmp_path / "experiment-runner-0-output"
    experiment_runner_output_directories_file_path.write_text(
        json.dumps({"first": str(experiment_runner_output_directory)}),
        encoding="utf-8",
    )

    experiment_runner_output_directories_by_run_name = load_experiment_runner_output_directories_by_run_name(
        experiment_runner_output_directories_file_path
    )

    assert experiment_runner_output_directories_by_run_name == {"first": experiment_runner_output_directory}


def test_loads_experiment_runner_result(tmp_path):
    experiment_runner_output_directory = tmp_path / "experiment-runner-output"
    expected_run_metadata = _run_metadata("first-environment", "pi05")
    _write_experiment_runner_result(
        experiment_runner_output_directory,
        RunStatus.COMPLETED,
        0,
        {"first": expected_run_metadata},
    )

    experiment_runner_result, run_metadata, git_stamp = load_experiment_runner_result(
        experiment_runner_output_directory,
        "first",
    )

    assert experiment_runner_result == RunExecutionReport(
        run_name="first",
        status=RunStatus.COMPLETED,
        process_exit_code=0,
    )
    assert run_metadata == {
        **expected_run_metadata,
        "start_timestamp_ns": START_TIMESTAMP_NS,
        "end_timestamp_ns": END_TIMESTAMP_NS,
    }
    assert git_stamp == GitStamp(git_sha=GIT_SHA, git_branch=GIT_BRANCH)


def test_rejects_inconsistent_experiment_runner_result(tmp_path):
    experiment_runner_output_directory = tmp_path / "experiment-runner-output"
    _write_experiment_runner_result(
        experiment_runner_output_directory,
        RunStatus.COMPLETED,
        1,
        {"first": _run_metadata("first-environment", "pi05")},
    )

    with pytest.raises(AssertionError, match="Experiment Runner result for Run 'first' is inconsistent"):
        load_experiment_runner_result(experiment_runner_output_directory, "first")


def test_rejects_experiment_runner_result_for_another_run(tmp_path):
    experiment_runner_output_directory = tmp_path / "experiment-runner-output"
    _write_experiment_runner_result(
        experiment_runner_output_directory,
        RunStatus.COMPLETED,
        0,
        {"another-run": _run_metadata("another-environment", "cosmos")},
    )

    with pytest.raises(AssertionError, match="must contain metadata for exactly that Run"):
        load_experiment_runner_result(experiment_runner_output_directory, "first")


def test_rejects_completed_experiment_runner_output_without_the_requested_run(tmp_path):
    experiment_runner_output_directory = tmp_path / "experiment-runner-0-output"
    (experiment_runner_output_directory / "another-run").mkdir(parents=True)
    _write_experiment_runner_result(
        experiment_runner_output_directory,
        RunStatus.COMPLETED,
        0,
        {"first": _run_metadata("first-environment", "pi05")},
    )

    with pytest.raises(AssertionError, match="Completed Run 'first' is missing its expected output directory"):
        collect_run_outputs_into_experiment_output(
            {"first": experiment_runner_output_directory},
            tmp_path / "experiment-output",
        )


def test_collects_run_outputs_without_building_report(tmp_path):
    experiment_runner_output_directory = tmp_path / "experiment-runner-0-output"
    _write_run_output(experiment_runner_output_directory / "first", "first", True)
    _write_run_timings(experiment_runner_output_directory, "first", [_timing_record("step", 1, 10.0)])
    first_run_metadata = _run_metadata("first-environment", "pi05")
    _write_experiment_runner_result(
        experiment_runner_output_directory,
        RunStatus.COMPLETED,
        0,
        {"first": first_run_metadata},
    )
    experiment_output_directory = tmp_path / "experiment-output"

    run_execution_reports, run_metadata_by_name, git_stamp = collect_run_outputs_into_experiment_output(
        {"first": experiment_runner_output_directory},
        experiment_output_directory,
    )

    assert run_execution_reports == [
        RunExecutionReport(run_name="first", status=RunStatus.COMPLETED, process_exit_code=0)
    ]
    assert run_metadata_by_name == {
        "first": {
            **first_run_metadata,
            "start_timestamp_ns": START_TIMESTAMP_NS,
            "end_timestamp_ns": END_TIMESTAMP_NS,
            "status": RunStatus.COMPLETED.value,
        }
    }
    assert git_stamp == GitStamp(git_sha=GIT_SHA, git_branch=GIT_BRANCH)
    assert (experiment_output_directory / "first/episode_results_rebuild0.jsonl").is_file()
    assert (experiment_output_directory / "first" / EXPERIMENT_RUNNER_RESULT_FILE_NAME).is_file()
    collected_run_timings = json.loads(
        (experiment_output_directory / "first" / ARENA_SINGLE_RUN_TIMINGS_FILENAME).read_text(encoding="utf-8")
    )
    assert isinstance(collected_run_timings, list)
    assert collected_run_timings == json.loads(
        (experiment_runner_output_directory / "first" / ARENA_SINGLE_RUN_TIMINGS_FILENAME).read_text(encoding="utf-8")
    )
    assert (experiment_output_directory / "first" / ARENA_SINGLE_RUN_RESOURCE_USAGE_FILENAME).read_text(
        encoding="utf-8"
    ) == (experiment_runner_output_directory / "first" / ARENA_SINGLE_RUN_RESOURCE_USAGE_FILENAME).read_text(
        encoding="utf-8"
    )
    assert not (experiment_output_directory / "index.html").exists()


def test_rejects_completed_experiment_runner_output_without_resources(tmp_path):
    experiment_runner_output_directory = tmp_path / "experiment-runner-0-output"
    _write_run_output(experiment_runner_output_directory / "first", "first", True)
    _write_run_timings(experiment_runner_output_directory, "first", [_timing_record("step", 1, 10.0)])
    run_resource_usage_path = experiment_runner_output_directory / "first" / ARENA_SINGLE_RUN_RESOURCE_USAGE_FILENAME
    run_resource_usage_path.unlink()
    _write_experiment_runner_result(
        experiment_runner_output_directory,
        RunStatus.COMPLETED,
        0,
        {"first": _run_metadata("first-environment", "pi05")},
    )

    with pytest.raises(AssertionError, match="Completed Run 'first' is missing its resource usage file") as error:
        collect_run_outputs_into_experiment_output(
            {"first": experiment_runner_output_directory},
            tmp_path / "experiment-output",
        )
    assert str(run_resource_usage_path) in str(error.value)


def test_rejects_completed_experiment_runner_output_without_timings(tmp_path):
    experiment_runner_output_directory = tmp_path / "experiment-runner-0-output"
    _write_run_output(experiment_runner_output_directory / "first", "first", True)
    _write_run_timings(experiment_runner_output_directory, "first", [_timing_record("step", 1, 10.0)])
    run_timings_path = experiment_runner_output_directory / "first" / ARENA_SINGLE_RUN_TIMINGS_FILENAME
    run_timings_path.unlink()
    assert (experiment_runner_output_directory / ARENA_AGGREGATED_TIMINGS_FILENAME).is_file()
    _write_experiment_runner_result(
        experiment_runner_output_directory,
        RunStatus.COMPLETED,
        0,
        {"first": _run_metadata("first-environment", "pi05")},
    )

    with pytest.raises(AssertionError, match="Completed Run 'first' is missing its timings file") as error:
        collect_run_outputs_into_experiment_output(
            {"first": experiment_runner_output_directory},
            tmp_path / "experiment-output",
        )
    assert str(run_timings_path) in str(error.value)


def test_rejects_runs_executed_at_different_commits(tmp_path):
    first_runner_output_directory = tmp_path / "first-runner-output"
    second_runner_output_directory = tmp_path / "second-runner-output"
    _write_experiment_runner_result(
        first_runner_output_directory,
        RunStatus.FAILED,
        1,
        {"first": _run_metadata("first-environment", "pi05")},
    )
    _write_experiment_runner_result(
        second_runner_output_directory,
        RunStatus.FAILED,
        1,
        {"second": _run_metadata("second-environment", "cosmos")},
        git_sha="f" * 40,
    )

    with pytest.raises(AssertionError, match="must be executed at the same Arena commit"):
        build_experiment_output(
            {"first": first_runner_output_directory, "second": second_runner_output_directory},
            tmp_path / "experiment-output",
            experiment_name=EXPERIMENT_NAME,
            kpi_exporters=KPI_EXPORTERS,
        )


def test_builds_experiment_output_from_separate_experiment_runner_outputs(tmp_path):
    first_experiment_runner_output_directory = tmp_path / "experiment-runner-0-output"
    second_experiment_runner_output_directory = tmp_path / "experiment-runner-1-output"
    first_run_output_directory = first_experiment_runner_output_directory / "first"
    second_run_output_directory = second_experiment_runner_output_directory / "second"
    _write_run_output(first_run_output_directory, "first", True)
    _write_run_output(second_run_output_directory, "second", False)
    _write_run_timings(
        first_experiment_runner_output_directory,
        "first",
        [_timing_record("step", 1, 10.0), _timing_record("step/policy_inference", 1, 4.0)],
    )
    _write_run_timings(
        second_experiment_runner_output_directory,
        "second",
        [_timing_record("step", 3, 30.0)],
    )
    _write_experiment_runner_result(
        first_experiment_runner_output_directory,
        RunStatus.COMPLETED,
        0,
        {"first": _run_metadata("first-environment", "pi05")},
    )
    _write_experiment_runner_result(
        second_experiment_runner_output_directory,
        RunStatus.COMPLETED,
        0,
        # The v0.4 submitter embedded environment metadata before task tags were added.
        {
            "second": {
                "environment": {"name": "second-environment", "definition": "definitions/second-environment.yaml"},
                "policy_variant": "cosmos",
            }
        },
        start_timestamp_ns=START_TIMESTAMP_NS + 1,
        end_timestamp_ns=END_TIMESTAMP_NS + 1,
    )
    experiment_output_directory = tmp_path / "experiment-output"

    report_path = build_experiment_output(
        {
            "first": first_experiment_runner_output_directory,
            "second": second_experiment_runner_output_directory,
        },
        experiment_output_directory,
        experiment_name=EXPERIMENT_NAME,
        kpi_exporters=KPI_EXPORTERS,
    )

    assert report_path == experiment_output_directory / "index.html"
    assert (experiment_output_directory / "first/episode_results_rebuild0.jsonl").is_file()
    assert (experiment_output_directory / "second/episode_results_rebuild0.jsonl").is_file()
    experiment_result = json.loads(
        (experiment_output_directory / ARENA_EXPERIMENT_RESULT_FILENAME).read_text(encoding="utf-8")
    )
    assert experiment_result["experiment_name"] == EXPERIMENT_NAME
    assert list(experiment_result["runs"]) == ["first", "second"]
    first_run_result = experiment_result["runs"]["first"]
    assert first_run_result["environment"] == {
        "name": "first-environment",
        "definition": "definitions/first-environment.yaml",
        "tags": ["pick_and_place"],
    }
    assert first_run_result["policy_variant"] == "pi05"
    assert first_run_result["status"] == "completed"
    assert first_run_result["rebuilds"] == [{
        "index": 0,
        "episodes": [{
            "job_name": "first",
            "env_id": 0,
            "episode_in_env": 0,
            "success": True,
        }],
    }]
    assert first_run_result["start_timestamp_ns"] == START_TIMESTAMP_NS
    assert first_run_result["end_timestamp_ns"] == END_TIMESTAMP_NS
    assert set(first_run_result) == {
        "environment",
        "policy_variant",
        "status",
        "start_timestamp_ns",
        "end_timestamp_ns",
        "rebuilds",
    }
    assert experiment_result["runs"]["second"]["policy_variant"] == "cosmos"
    assert experiment_result["runs"]["second"]["environment"]["tags"] == []
    assert experiment_result["runs"]["second"]["start_timestamp_ns"] == START_TIMESTAMP_NS + 1
    assert experiment_result["runs"]["second"]["end_timestamp_ns"] == END_TIMESTAMP_NS + 1
    assert experiment_result["git_stamp"] == {"git_sha": GIT_SHA, "git_branch": GIT_BRANCH}
    for run_output_directory in (first_run_output_directory, second_run_output_directory):
        collected_run_timings = json.loads(
            (experiment_output_directory / run_output_directory.name / ARENA_SINGLE_RUN_TIMINGS_FILENAME).read_text(
                encoding="utf-8"
            )
        )
        assert isinstance(collected_run_timings, list)
        assert collected_run_timings == json.loads(
            (run_output_directory / ARENA_SINGLE_RUN_TIMINGS_FILENAME).read_text(encoding="utf-8")
        )
    experiment_timings = json.loads(
        (experiment_output_directory / ARENA_AGGREGATED_TIMINGS_FILENAME).read_text(encoding="utf-8")
    )
    assert experiment_timings["totals"] == [
        {"name": "step", "count": 4, "total_ms": 40.0, "min_ms": 10.0, "max_ms": 10.0, "mean_ms": 10.0},
        {"name": "step/policy_inference", "count": 1, "total_ms": 4.0, "min_ms": 4.0, "max_ms": 4.0, "mean_ms": 4.0},
    ]
    assert [(record["run_name"], record["name"]) for record in experiment_timings["runs"]] == [
        ("first", "step"),
        ("first", "step/policy_inference"),
        ("second", "step"),
    ]
    experiment_resource_usage = json.loads(
        (experiment_output_directory / ARENA_AGGREGATED_RESOURCE_USAGE_FILENAME).read_text(encoding="utf-8")
    )
    assert [(record["run_name"], record["name"]) for record in experiment_resource_usage["runs"]] == [
        ("first", "vram"),
        ("second", "vram"),
    ]
    assert experiment_resource_usage["totals"][0]["count"] == 2
    report_contents = report_path.read_text(encoding="utf-8")
    assert "first" in report_contents
    assert "second" in report_contents
    assert "2 run(s) &middot; 2 completed &middot; 0 failed &middot; 2 episode(s)" in report_contents
    assert "Failed runs" not in report_contents
    assert {path.name for path in experiment_output_directory.glob("kpis_*.json")} == {
        "kpis_success_rates.json",
        "kpis_timing.json",
    }
    success_rate_kpis = json.loads(
        (experiment_output_directory / "kpis_success_rates.json").read_text(encoding="utf-8")
    )
    assert_influxdb_kpi_records_are_valid(success_rate_kpis)
    assert success_rate_kpis == [{
        "type": "per_experiment",
        "timestamp_ns": END_TIMESTAMP_NS + 1,
        **GitStamp(git_sha=GIT_SHA, git_branch=GIT_BRANCH).to_dict(),
        "benchmark_id": EXPERIMENT_NAME,
        "success_rate": 0.5,
        "num_episodes": 2,
        "num_runs": 2,
    }]
    timing_kpis = json.loads((experiment_output_directory / "kpis_timing.json").read_text(encoding="utf-8"))
    assert_influxdb_kpi_records_are_valid(timing_kpis)
    assert sorted(record["name"] for record in timing_kpis) == ["step", "step/policy_inference"]
    assert all(record["type"] == "timing" and "run_name" not in record for record in timing_kpis)
    assert all(record["benchmark_id"] == EXPERIMENT_NAME for record in timing_kpis)


def test_reports_failed_runner_without_its_partial_artifacts(tmp_path):
    completed_runner_output_directory = tmp_path / "completed-runner-output"
    failed_runner_output_directory = tmp_path / "failed-runner-output"
    _write_run_output(completed_runner_output_directory / "completed-run", "completed-run", True)
    _write_run_output(failed_runner_output_directory / "failed-run", "failed-run", False)
    _write_run_timings(completed_runner_output_directory, "completed-run", [_timing_record("step", 1, 10.0)])
    _write_run_timings(failed_runner_output_directory, "failed-run", [_timing_record("step", 1, 99.0)])
    _write_experiment_runner_result(
        completed_runner_output_directory,
        RunStatus.COMPLETED,
        0,
        {"completed-run": _run_metadata("completed-environment", "pi05")},
    )
    failed_run_metadata = _run_metadata("failed-environment", "cosmos")
    _write_experiment_runner_result(
        failed_runner_output_directory,
        RunStatus.FAILED,
        17,
        {"failed-run": failed_run_metadata},
    )
    experiment_output_directory = tmp_path / "experiment-output"

    report_path = build_experiment_output(
        {
            "completed-run": completed_runner_output_directory,
            "failed-run": failed_runner_output_directory,
        },
        experiment_output_directory,
        experiment_name=EXPERIMENT_NAME,
        kpi_exporters=KPI_EXPORTERS,
    )

    assert (experiment_output_directory / "completed-run/episode_results_rebuild0.jsonl").is_file()
    assert not (experiment_output_directory / "failed-run/episode_results_rebuild0.jsonl").exists()
    # A failed Run's timings describe a partial execution, so they are excluded like its episode results.
    assert (experiment_output_directory / "completed-run" / ARENA_SINGLE_RUN_TIMINGS_FILENAME).is_file()
    assert not (experiment_output_directory / "failed-run" / ARENA_SINGLE_RUN_TIMINGS_FILENAME).exists()
    assert (experiment_output_directory / "completed-run" / ARENA_SINGLE_RUN_RESOURCE_USAGE_FILENAME).is_file()
    assert not (experiment_output_directory / "failed-run" / ARENA_SINGLE_RUN_RESOURCE_USAGE_FILENAME).exists()
    experiment_timings = json.loads(
        (experiment_output_directory / ARENA_AGGREGATED_TIMINGS_FILENAME).read_text(encoding="utf-8")
    )
    assert [record["run_name"] for record in experiment_timings["runs"]] == ["completed-run"]
    assert experiment_timings["totals"][0]["total_ms"] == 10.0
    failed_result_path = experiment_output_directory / "failed-run" / EXPERIMENT_RUNNER_RESULT_FILE_NAME
    assert json.loads(failed_result_path.read_text(encoding="utf-8")) == {
        "execution_status": RunStatus.FAILED.value,
        "process_exit_code": 17,
        "start_timestamp_ns": START_TIMESTAMP_NS,
        "end_timestamp_ns": END_TIMESTAMP_NS,
        "git_sha": GIT_SHA,
        "git_branch": GIT_BRANCH,
        "runs": {"failed-run": failed_run_metadata},
    }
    experiment_result = json.loads(
        (experiment_output_directory / ARENA_EXPERIMENT_RESULT_FILENAME).read_text(encoding="utf-8")
    )
    assert experiment_result["runs"]["completed-run"]["status"] == "completed"
    failed_run_result = experiment_result["runs"]["failed-run"]
    assert failed_run_result["status"] == "failed"
    assert failed_run_result["rebuilds"] == []
    assert failed_run_result["start_timestamp_ns"] == START_TIMESTAMP_NS
    assert failed_run_result["end_timestamp_ns"] == END_TIMESTAMP_NS
    assert set(failed_run_result) == {
        "environment",
        "policy_variant",
        "status",
        "start_timestamp_ns",
        "end_timestamp_ns",
        "rebuilds",
    }
    report_contents = report_path.read_text(encoding="utf-8")
    assert "completed-run" in report_contents
    assert "failed-run" in report_contents
    assert "2 run(s) &middot; 1 completed &middot; 1 failed &middot; 1 episode(s)" in report_contents
    assert "Failed runs (1)" in report_contents
    assert "<code>17</code>" in report_contents
    assert "These runs did not complete and are excluded from episode results." in report_contents
    # An Experiment with a failed Run is not complete, so it produces no KPI files.
    assert list(experiment_output_directory.glob("kpis_*.json")) == []


def test_builds_failure_report_when_every_runner_failed(tmp_path):
    first_runner_output_directory = tmp_path / "first-runner-output"
    second_runner_output_directory = tmp_path / "second-runner-output"
    _write_experiment_runner_result(
        first_runner_output_directory,
        RunStatus.FAILED,
        1,
        {"first": _run_metadata("first-environment", "pi05")},
    )
    _write_experiment_runner_result(
        second_runner_output_directory,
        RunStatus.FAILED,
        2,
        {"second": _run_metadata("second-environment", "cosmos")},
    )
    experiment_output_directory = tmp_path / "experiment-output"

    report_path = build_experiment_output(
        {
            "first": first_runner_output_directory,
            "second": second_runner_output_directory,
        },
        experiment_output_directory,
        experiment_name=EXPERIMENT_NAME,
        kpi_exporters=KPI_EXPORTERS,
    )

    assert (experiment_output_directory / "first" / EXPERIMENT_RUNNER_RESULT_FILE_NAME).is_file()
    assert (experiment_output_directory / "second" / EXPERIMENT_RUNNER_RESULT_FILE_NAME).is_file()
    experiment_timings = json.loads(
        (experiment_output_directory / ARENA_AGGREGATED_TIMINGS_FILENAME).read_text(encoding="utf-8")
    )
    assert experiment_timings == {"totals": [], "runs": []}
    experiment_result = json.loads(
        (experiment_output_directory / ARENA_EXPERIMENT_RESULT_FILENAME).read_text(encoding="utf-8")
    )
    assert experiment_result["runs"]["first"]["status"] == "failed"
    assert experiment_result["runs"]["second"]["status"] == "failed"
    assert all("process_exit_code" not in run_result for run_result in experiment_result["runs"].values())
    report_contents = report_path.read_text(encoding="utf-8")
    assert "first" in report_contents
    assert "second" in report_contents
    assert "2 run(s) &middot; 0 completed &middot; 2 failed &middot; 0 episode(s)" in report_contents
    assert "Failed runs (2)" in report_contents
    assert "<code>1</code>" in report_contents
    assert "<code>2</code>" in report_contents
    assert "No results recorded yet." not in report_contents
    assert list(experiment_output_directory.glob("kpis_*.json")) == []


class _FailingSuccessRateExporter(SuccessRateKpiExporter):
    def build_records_from_output_dir(self, output_dir):
        raise RuntimeError("success rate exporter broke")


def test_failing_kpi_exporter_fails_the_collector_after_building_the_output(tmp_path, monkeypatch, capsys):
    experiment_runner_output_directory = tmp_path / "experiment-runner-output"
    _write_run_output(experiment_runner_output_directory / "run_a", "run_a", True)
    _write_run_timings(experiment_runner_output_directory, "run_a", [_timing_record("step", 1, 10.0)])
    _write_experiment_runner_result(
        experiment_runner_output_directory,
        RunStatus.COMPLETED,
        0,
        {"run_a": _run_metadata("environment", "pi05")},
    )
    experiment_output_directory = tmp_path / "experiment-output"
    monkeypatch.setitem(registry.get_exporters_by_name(), "success_rate", _FailingSuccessRateExporter)

    with pytest.raises(RuntimeError, match="success rate exporter broke"):
        build_experiment_output(
            {"run_a": experiment_runner_output_directory},
            experiment_output_directory,
            experiment_name=EXPERIMENT_NAME,
            kpi_exporters=KPI_EXPORTERS,
        )

    # The failure comes last: the rest of the Experiment output is complete and the other exporter still wrote.
    assert (experiment_output_directory / "index.html").is_file()
    assert not (experiment_output_directory / "kpis_success_rates.json").exists()
    assert (experiment_output_directory / "kpis_timing.json").is_file()
    assert "success_rate" in capsys.readouterr().out


def _write_experiment_definition(path: Path, name: str = EXPERIMENT_NAME, **extra_values) -> Path:
    path.write_text(yaml.safe_dump({"name": name, **extra_values, "runs": {}}), encoding="utf-8")
    return path


def test_collector_reads_the_experiment_name_and_kpi_exporters_from_the_definition(tmp_path):
    definition_path = _write_experiment_definition(tmp_path / "definition.yaml", kpi_exporters=["timing"])

    assert read_experiment_name_and_kpi_exporters(definition_path) == (EXPERIMENT_NAME, ["timing"])


def test_collector_exports_no_kpis_when_the_definition_has_no_exporters(tmp_path):
    definition_path = _write_experiment_definition(tmp_path / "definition.yaml", kpi_exporters=[])

    assert read_experiment_name_and_kpi_exporters(definition_path) == (EXPERIMENT_NAME, [])


def test_collector_reads_the_definition_from_the_experiment_output(tmp_path, monkeypatch):
    runner_output_directory = tmp_path / "experiment-runner-output"
    _write_run_output(runner_output_directory / "run_a", "run_a", True)
    _write_run_timings(runner_output_directory, "run_a", [_timing_record("step", 1, 10.0)])
    _write_experiment_runner_result(
        runner_output_directory, RunStatus.COMPLETED, 0, {"run_a": _run_metadata("environment", "pi05")}
    )
    runners_file = tmp_path / "runners.json"
    runners_file.write_text(json.dumps({"run_a": str(runner_output_directory)}), encoding="utf-8")
    experiment_output_directory = tmp_path / "experiment-output"
    experiment_output_directory.mkdir()
    _write_experiment_definition(
        experiment_output_directory / ARENA_EXPERIMENT_DEFINITION_FILENAME, kpi_exporters=["timing"]
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "build_experiment_output.py",
            "--experiment-runner-output-directories-file",
            str(runners_file),
            "--experiment-output-directory",
            str(experiment_output_directory),
        ],
    )

    main()

    experiment_result = json.loads(
        (experiment_output_directory / ARENA_EXPERIMENT_RESULT_FILENAME).read_text(encoding="utf-8")
    )
    assert experiment_result["experiment_name"] == EXPERIMENT_NAME
    assert (experiment_output_directory / "kpis_timing.json").is_file()


@pytest.mark.parametrize(
    ("run_a_status", "expected_exit_code"),
    [(RunStatus.COMPLETED, 0), (RunStatus.FAILED, 1)],
    ids=["one_run_failed", "every_run_failed"],
)
def test_collector_exits_with_status_1_after_building_the_output_only_when_every_run_failed(
    tmp_path, run_a_status, expected_exit_code
):
    run_a_runner_output_directory = tmp_path / "run-a-runner-output"
    if run_a_status is RunStatus.COMPLETED:
        _write_run_output(run_a_runner_output_directory / "run_a", "run_a", True)
        _write_run_timings(run_a_runner_output_directory, "run_a", [_timing_record("step", 1, 10.0)])
    _write_experiment_runner_result(
        run_a_runner_output_directory,
        run_a_status,
        0 if run_a_status is RunStatus.COMPLETED else 1,
        {"run_a": _run_metadata("environment", "pi05")},
    )
    run_b_runner_output_directory = tmp_path / "run-b-runner-output"
    _write_experiment_runner_result(
        run_b_runner_output_directory, RunStatus.FAILED, 1, {"run_b": _run_metadata("environment", "cosmos")}
    )
    runners_file = tmp_path / "runners.json"
    runners_file.write_text(
        json.dumps({"run_a": str(run_a_runner_output_directory), "run_b": str(run_b_runner_output_directory)}),
        encoding="utf-8",
    )
    experiment_output_directory = tmp_path / "experiment-output"
    experiment_output_directory.mkdir()
    _write_experiment_definition(experiment_output_directory / ARENA_EXPERIMENT_DEFINITION_FILENAME)

    # Run the script as the collect task does: sys.exit inside pytest would also stop a shared Isaac Sim app.
    collector_process = subprocess.run(
        [
            TestConstants.python_path,
            build_experiment_output_script.__file__,
            "--experiment-runner-output-directories-file",
            str(runners_file),
            "--experiment-output-directory",
            str(experiment_output_directory),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert collector_process.returncode == expected_exit_code, collector_process.stderr
    assert ("All 2 Runs failed." in collector_process.stderr) == (expected_exit_code == 1)
    # OSMO uploads the output of a failed task, so the Experiment output must be complete before the exit.
    assert (experiment_output_directory / "index.html").is_file()
    experiment_result = json.loads(
        (experiment_output_directory / ARENA_EXPERIMENT_RESULT_FILENAME).read_text(encoding="utf-8")
    )
    run_statuses = {run_name: run_result["status"] for run_name, run_result in experiment_result["runs"].items()}
    assert run_statuses == {"run_a": run_a_status.value, "run_b": "failed"}


def test_collector_writes_only_the_selected_kpi_records(tmp_path):
    experiment_runner_output_directory = tmp_path / "experiment-runner-output"
    _write_run_output(experiment_runner_output_directory / "run_a", "run_a", True)
    _write_run_timings(experiment_runner_output_directory, "run_a", [_timing_record("step", 1, 10.0)])
    _write_experiment_runner_result(
        experiment_runner_output_directory,
        RunStatus.COMPLETED,
        0,
        {"run_a": _run_metadata("environment", "pi05")},
    )
    experiment_output_directory = tmp_path / "experiment-output"

    build_experiment_output(
        {"run_a": experiment_runner_output_directory},
        experiment_output_directory,
        experiment_name=EXPERIMENT_NAME,
        kpi_exporters=["timing"],
    )

    assert (experiment_output_directory / "kpis_timing.json").is_file()
    assert not (experiment_output_directory / "kpis_success_rates.json").exists()


def test_collector_writes_no_kpi_records_when_no_exporter_is_selected(tmp_path):
    experiment_runner_output_directory = tmp_path / "experiment-runner-output"
    _write_run_output(experiment_runner_output_directory / "run_a", "run_a", True)
    _write_run_timings(experiment_runner_output_directory, "run_a", [_timing_record("step", 1, 10.0)])
    _write_experiment_runner_result(
        experiment_runner_output_directory,
        RunStatus.COMPLETED,
        0,
        {"run_a": _run_metadata("environment", "pi05")},
    )
    experiment_output_directory = tmp_path / "experiment-output"

    build_experiment_output(
        {"run_a": experiment_runner_output_directory},
        experiment_output_directory,
        experiment_name=EXPERIMENT_NAME,
        kpi_exporters=[],
    )

    assert list(experiment_output_directory.glob("kpis_*.json")) == []
