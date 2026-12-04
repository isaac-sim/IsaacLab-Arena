# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build one Arena Experiment output from independently executed Experiment Runner tasks.

The input JSON maps each Run name to its Experiment Runner task's output directory. Each runner result selects whether
its ``<run-name>/...`` output is included. Completed Run directories are copied into the
``<experiment-output>/<run-name>`` layout, while failed results are preserved without partial Run artifacts. The
``arena_experiment_result.json`` and ``index.html`` report list every Run execution and include episode details only
from completed Runs. ``arena_experiment_timings.json`` holds each completed Run's timings and their per-timer totals.
``arena_experiment_resource_usage.json`` does the same for each Run's resource usage.
``kpis_*.json`` files hold the Experiment's KPIs as records ready for InfluxDB; they are written only when every Run
completed. The Experiment name and the KPI exporters come from the ``arena_experiment_definition.yaml`` already in
the Experiment output. When any Run failed, the script exits with status 1 after the Experiment output is complete.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import yaml
from collections.abc import Mapping, Sequence
from pathlib import Path

from isaaclab_arena.evaluation.arena_experiment_result import (
    ARENA_SINGLE_RUN_RESOURCE_USAGE_FILENAME,
    ARENA_SINGLE_RUN_TIMINGS_FILENAME,
    ArenaExperimentResult,
)
from isaaclab_arena.evaluation.experiment_outputs import aggregate_experiment_run_outputs
from isaaclab_arena.evaluation.run_status import RunStatus
from isaaclab_arena.utils.git_stamp import GitStamp
from isaaclab_arena.visualization.report import RunExecutionReport, build_report
from isaaclab_arena_benchmarking.benchmarks.registry import export_kpis

EXPERIMENT_RUNNER_RESULT_FILE_NAME = "experiment_runner_result.json"
ARENA_EXPERIMENT_DEFINITION_FILENAME = "arena_experiment_definition.yaml"


def load_experiment_runner_result(
    experiment_runner_output_directory: Path,
    run_name: str,
) -> tuple[RunExecutionReport, dict[str, object], GitStamp]:
    """Load and validate an Experiment Runner result.

    Args:
        experiment_runner_output_directory: Root of one Experiment Runner task output.
        run_name: Run associated with the task output, used in validation messages.

    Returns:
        Validated Run execution result, its environment, policy, start time, and end time metadata, and the Arena git stamp
        that executed it.
    """
    experiment_runner_result_path = experiment_runner_output_directory / EXPERIMENT_RUNNER_RESULT_FILE_NAME
    experiment_runner_result = json.loads(experiment_runner_result_path.read_text(encoding="utf-8"))
    execution_status = RunStatus(experiment_runner_result["execution_status"])
    process_exit_code = experiment_runner_result["process_exit_code"]
    assert (execution_status is RunStatus.COMPLETED) == (
        process_exit_code == 0
    ), f"Experiment Runner result for Run '{run_name}' is inconsistent: '{experiment_runner_result_path}'"
    run_metadata_by_name = experiment_runner_result["runs"]
    assert isinstance(run_metadata_by_name, dict) and set(run_metadata_by_name) == {
        run_name
    }, f"Experiment Runner result for Run '{run_name}' must contain metadata for exactly that Run"
    run_metadata = run_metadata_by_name[run_name]
    assert isinstance(run_metadata, dict), f"Experiment Runner metadata for Run '{run_name}' must be a JSON object"
    git_stamp = GitStamp(
        git_sha=experiment_runner_result["git_sha"],
        git_branch=experiment_runner_result["git_branch"],
    )
    run_metadata = {
        **run_metadata,
        "start_timestamp_ns": experiment_runner_result["start_timestamp_ns"],
        "end_timestamp_ns": experiment_runner_result["end_timestamp_ns"],
    }
    run_execution_report = RunExecutionReport(
        run_name=run_name,
        status=execution_status,
        process_exit_code=process_exit_code,
    )
    return run_execution_report, run_metadata, git_stamp


def load_experiment_runner_output_directories_by_run_name(
    experiment_runner_output_directories_file_path: Path,
) -> dict[str, Path]:
    """Load ``run-name -> Experiment Runner task output directory`` from JSON.

    Args:
        experiment_runner_output_directories_file_path: JSON file containing one Experiment Runner output directory
            per Run.

    Returns:
        Run names mapped to Experiment Runner output directories.
    """
    with experiment_runner_output_directories_file_path.open(
        encoding="utf-8"
    ) as experiment_runner_output_directories_file:
        runner_output_directory_strings_by_run_name = json.load(experiment_runner_output_directories_file)

    assert (
        isinstance(runner_output_directory_strings_by_run_name, dict) and runner_output_directory_strings_by_run_name
    ), "Experiment Runner output directories must be a non-empty JSON mapping"
    experiment_runner_output_directories_by_run_name: dict[str, Path] = {}
    for run_name, runner_output_directory_string in runner_output_directory_strings_by_run_name.items():
        assert isinstance(run_name, str) and run_name, "Run names must be non-empty strings"
        assert (
            isinstance(runner_output_directory_string, str) and runner_output_directory_string
        ), f"Experiment Runner output directory for Run '{run_name}' must be a non-empty string"
        experiment_runner_output_directories_by_run_name[run_name] = Path(runner_output_directory_string)
    return experiment_runner_output_directories_by_run_name


def collect_run_outputs_into_experiment_output(
    experiment_runner_output_directories_by_run_name: Mapping[str, Path],
    experiment_output_directory: Path,
) -> tuple[list[RunExecutionReport], dict[str, dict[str, object]], GitStamp]:
    """Collect completed Run outputs and preserve failed execution results.

    Args:
        experiment_runner_output_directories_by_run_name: Run names mapped to Experiment Runner task output
            directories.
        experiment_output_directory: Destination Experiment directory containing one subdirectory per Run.

    Returns:
        Validated execution results, Run metadata, and the Arena git stamp shared by every Run.
    """
    assert experiment_runner_output_directories_by_run_name, "At least one Experiment Runner output is required"
    run_execution_reports: list[RunExecutionReport] = []
    run_metadata_by_name: dict[str, dict[str, object]] = {}
    git_stamp: GitStamp | None = None
    for run_name, experiment_runner_output_directory in experiment_runner_output_directories_by_run_name.items():
        ArenaExperimentResult.assert_run_name_is_safe_path_component(run_name)
        run_execution_report, run_metadata, run_git_stamp = load_experiment_runner_result(
            experiment_runner_output_directory,
            run_name,
        )
        assert git_stamp is None or git_stamp == run_git_stamp, (
            f"Run '{run_name}' was executed at {run_git_stamp}, but earlier Runs were executed at {git_stamp}; "
            "all Runs of one Experiment must be executed at the same Arena commit"
        )
        git_stamp = run_git_stamp
        run_execution_reports.append(run_execution_report)
        run_metadata_by_name[run_name] = {
            **run_metadata,
            "status": run_execution_report.status.value,
        }
        destination_run_output_directory = experiment_output_directory / run_name
        experiment_runner_result_path = experiment_runner_output_directory / EXPERIMENT_RUNNER_RESULT_FILE_NAME
        if run_execution_report.status is RunStatus.FAILED:
            print(
                f"[WARNING] Excluding failed Run '{run_name}' with process exit code "
                f"{run_execution_report.process_exit_code}"
            )
            destination_run_output_directory.mkdir(parents=True)
            shutil.copy2(
                experiment_runner_result_path,
                destination_run_output_directory / EXPERIMENT_RUNNER_RESULT_FILE_NAME,
            )
            continue

        source_run_output_directory = experiment_runner_output_directory / run_name
        assert (
            source_run_output_directory.is_dir()
        ), f"Completed Run '{run_name}' is missing its expected output directory: '{source_run_output_directory}'"
        source_run_timings_path = source_run_output_directory / ARENA_SINGLE_RUN_TIMINGS_FILENAME
        assert (
            source_run_timings_path.is_file()
        ), f"Completed Run '{run_name}' is missing its timings file: '{source_run_timings_path}'"
        source_run_resource_usage_path = source_run_output_directory / ARENA_SINGLE_RUN_RESOURCE_USAGE_FILENAME
        assert (
            source_run_resource_usage_path.is_file()
        ), f"Completed Run '{run_name}' is missing its resource usage file: '{source_run_resource_usage_path}'"
        shutil.copytree(
            source_run_output_directory,
            destination_run_output_directory,
        )
        shutil.copy2(
            experiment_runner_result_path,
            destination_run_output_directory / EXPERIMENT_RUNNER_RESULT_FILE_NAME,
        )
    assert git_stamp is not None
    return (
        sorted(run_execution_reports, key=lambda run_execution_report: run_execution_report.run_name),
        run_metadata_by_name,
        git_stamp,
    )


def build_experiment_output(
    experiment_runner_output_directories_by_run_name: Mapping[str, Path],
    experiment_output_directory: Path,
    experiment_name: str,
    kpi_exporters: Sequence[str],
) -> Path:
    """Build one complete Experiment output from Experiment Runner task outputs.

    Args:
        experiment_runner_output_directories_by_run_name: Run names mapped to Experiment Runner task output
            directories.
        experiment_output_directory: Experiment output directory containing one subdirectory per Run and
            ``index.html``.
        experiment_name: Name of the Experiment, written into the Experiment result.
        kpi_exporters: Names of the KPI exporters that write the Experiment's KPI records; empty to skip KPI export.

    Returns:
        Path to the generated Experiment report.
    """
    run_execution_reports, run_metadata_by_name, git_stamp = collect_run_outputs_into_experiment_output(
        experiment_runner_output_directories_by_run_name,
        experiment_output_directory,
    )
    ArenaExperimentResult.from_run_outputs(
        experiment_output_directory, run_metadata_by_name, git_stamp, experiment_name=experiment_name
    ).write()
    aggregate_experiment_run_outputs(
        experiment_output_directory,
        [report.run_name for report in run_execution_reports if report.status is RunStatus.COMPLETED],
    )
    report_path = build_report(experiment_output_directory, run_executions=run_execution_reports)
    # Last step, so the Experiment output is complete when a raising exporter fails the collector and with it the
    # OSMO workflow.
    export_kpis(experiment_output_directory, kpi_exporters)
    return report_path


def read_experiment_name_and_kpi_exporters(experiment_definition_path: Path) -> tuple[str, list[str]]:
    """Return the Experiment name and the KPI exporter names of an Experiment Definition YAML file."""
    experiment_definition = yaml.safe_load(experiment_definition_path.read_text(encoding="utf-8"))
    assert isinstance(experiment_definition, dict), f"{experiment_definition_path} must hold a YAML mapping"
    experiment_name = experiment_definition["name"]
    assert isinstance(experiment_name, str), f"Experiment 'name' must be a string, got {experiment_name!r}"
    return experiment_name, list(experiment_definition.get("kpi_exporters", []))


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-runner-output-directories-file",
        required=True,
        type=Path,
        help="JSON mapping of each Run name to its Experiment Runner task output directory",
    )
    parser.add_argument(
        "--experiment-output-directory",
        required=True,
        type=Path,
        help="Arena Experiment output containing one directory per Run",
    )
    return parser.parse_args()


def main() -> None:
    """Build one Experiment output from the Experiment Runner outputs described on the command line.

    Exits with status 1 once the Experiment output is complete if any Run failed.
    """
    parsed_arguments = _parse_arguments()
    experiment_runner_output_directories_by_run_name = load_experiment_runner_output_directories_by_run_name(
        parsed_arguments.experiment_runner_output_directories_file
    )
    experiment_name, kpi_exporters = read_experiment_name_and_kpi_exporters(
        parsed_arguments.experiment_output_directory / ARENA_EXPERIMENT_DEFINITION_FILENAME
    )
    build_experiment_output(
        experiment_runner_output_directories_by_run_name,
        parsed_arguments.experiment_output_directory,
        experiment_name,
        kpi_exporters,
    )
    # The Experiment Runner tasks exit 0 after a failed Run so that this collector still runs. Failing here is what
    # ends the OSMO workflow as failed; OSMO uploads this task's output whatever its exit code.
    experiment_result = ArenaExperimentResult.from_experiment_output(parsed_arguments.experiment_output_directory)
    failed_run_names = [
        run_name
        for run_name, run_data in experiment_result.runs.items()
        if run_data["status"] != RunStatus.COMPLETED.value
    ]
    if failed_run_names:
        sys.exit(
            f"[ERROR] {len(failed_run_names)} of {len(experiment_result.runs)} Runs failed:"
            f" {', '.join(failed_run_names)}. The Experiment output lists them; the log of each failed Run's"
            " Experiment Runner task shows its error."
        )


if __name__ == "__main__":
    main()
