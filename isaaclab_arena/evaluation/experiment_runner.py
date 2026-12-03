# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from isaaclab_arena.evaluation.arena_experiment_config_loader import (
    load_arena_experiment_from_config_file,
    validate_experiment_config_path,
)
from isaaclab_arena.evaluation.experiment_runner_cli import parse_experiment_runner_args
from isaaclab_arena.evaluation.legacy_experiment_runner import (
    legacy_json_experiment_requires_cameras,
    load_legacy_json_experiment_config,
    run_legacy_json_in_chunks,
)
from isaaclab_arena.hydra.typed_experiment_yaml_search import (
    find_environment_field_values,
    typed_experiment_requires_cameras,
)
from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext
from isaaclab_arena.video.video_recording import assert_viz_allows_viewport_recording, timestamped_run_dir
from isaaclab_arena_benchmarking.benchmarks.registry import export_kpis

if TYPE_CHECKING:
    from isaaclab_arena.evaluation.arena_experiment import ArenaExperimentCfg
    from isaaclab_arena.evaluation.arena_experiment_result import ArenaExperimentResult
    from isaaclab_arena.evaluation.arena_run import ArenaRunResult


# TODO(cvolk): Move experiment-level variation inspection out of this CLI entry point.
# Run orchestration belongs in evaluation; catalogue formatting belongs in variations.
def list_variations(experiment_cfg: ArenaExperimentCfg) -> None:
    """Print the Hydra-configurable variations for each run's environment."""
    from isaaclab_arena.evaluation.run_execution import build_arena_builder_from_run_cfg

    for run_cfg in experiment_cfg.runs.values():
        arena_builder = build_arena_builder_from_run_cfg(run_cfg)
        print(f"=== Variations for run '{run_cfg.name}' ===", flush=True)
        print(arena_builder.get_variations_catalogue_as_string(), flush=True)


def _experiment_requires_cameras(
    experiment_config_path: Path,
    legacy_experiment_config: dict | None,
    experiment_overrides: list[str],
) -> bool:
    """Return whether an Experiment enables environment cameras, reading it before startup."""
    if legacy_experiment_config is not None:
        return legacy_json_experiment_requires_cameras(legacy_experiment_config)
    return typed_experiment_requires_cameras(experiment_config_path, experiment_overrides)


def _camera_video_overrides(experiment_config_path: Path, experiment_overrides: list[str]) -> list[str]:
    """Return overrides that set ``environment.enable_cameras: true`` on each YAML Run that leaves it unset.

    Camera video records each Run's ``camera_obs`` observations, which exist only when the Run's environment spawns
    its cameras, so recording spawns them as ``policy_runner.py`` does. A Run that sets the value to anything other
    than true fails before Isaac Sim starts, because recording would override that choice.

    Args:
        experiment_config_path: Path to a typed YAML Experiment.
        experiment_overrides: Hydra overrides given for the Experiment.

    Returns:
        One ``runs.<name>.environment.enable_cameras=true`` override for each Run that leaves the value unset.
    """
    camera_values_by_run_name = find_environment_field_values(
        experiment_config_path, "enable_cameras", experiment_overrides, default=None
    )
    run_names_with_cameras_unset = []
    run_names_with_cameras_off = []
    for run_name, enable_cameras in camera_values_by_run_name.items():
        if enable_cameras is None:
            run_names_with_cameras_unset.append(run_name)
        # Only a boolean true counts as on: a string such as "off" becomes False in the typed config.
        elif enable_cameras is not True:
            run_names_with_cameras_off.append(run_name)
    assert not run_names_with_cameras_off, (
        f"--record_camera_video records the camera observations of each Run, but Runs {run_names_with_cameras_off}"
        " turn their cameras off with environment.enable_cameras. Run without --record_camera_video, or remove"
        " that setting from these Runs."
    )
    return [f"runs.{run_name}.environment.enable_cameras=true" for run_name in run_names_with_cameras_unset]


def _assert_camera_support_enabled(experiment_cfg: ArenaExperimentCfg, enable_cameras: bool) -> None:
    """Check that AppLauncher enabled camera support requested by typed Runs."""
    camera_run_names = [run_cfg.name for run_cfg in experiment_cfg.runs.values() if run_cfg.environment.enable_cameras]
    assert not camera_run_names or enable_cameras, (
        f"Runs {camera_run_names} enable environment cameras but AppLauncher started without camera support. "
        "The camera requirements read from the Experiment before startup disagree with the composed Experiment."
    )


def _assert_exact_experiment_output_directory_is_available(experiment_output_directory: Path) -> None:
    """Check that an exact Experiment output path is missing or empty."""
    if experiment_output_directory.exists():
        assert (
            experiment_output_directory.is_dir()
        ), f"Experiment output path exists but is not a directory: '{experiment_output_directory}'"
        existing_experiment_output_paths = list(experiment_output_directory.iterdir())
        assert len(existing_experiment_output_paths) == 0, (
            f"Experiment output directory '{experiment_output_directory}' is not empty. Choose another directory,"
            " clear it, or use --output_base_dir to create a timestamped Experiment directory."
        )


def _write_arena_experiment_result(
    experiment_cfg: ArenaExperimentCfg,
    run_results: list[ArenaRunResult],
    experiment_output_directory: Path,
) -> ArenaExperimentResult:
    """Combine every Run's metadata and episode results into one Experiment JSON file and return the result."""
    from isaaclab_arena.evaluation.arena_experiment_result import ArenaExperimentResult, build_arena_run_result_metadata

    run_results_by_name = {run_result.run_name: run_result for run_result in run_results}
    assert len(run_results_by_name) == len(run_results), "Experiment results must contain each Run exactly once"
    assert set(run_results_by_name) == set(
        experiment_cfg.runs
    ), "Experiment results must contain exactly the configured Runs"

    run_metadata_by_name = {
        run_name: {
            **build_arena_run_result_metadata(run_cfg),
            "status": run_results_by_name[run_name].status.value,
            "start_timestamp_ns": run_results_by_name[run_name].start_timestamp_ns,
            "end_timestamp_ns": run_results_by_name[run_name].end_timestamp_ns,
        }
        for run_name, run_cfg in experiment_cfg.runs.items()
    }
    experiment_result = ArenaExperimentResult.from_run_outputs(
        experiment_output_directory, run_metadata_by_name, experiment_name=experiment_cfg.name
    )
    experiment_result.write()
    return experiment_result


def _export_selected_kpis(experiment_output_directory: Path, experiment_cfg: ArenaExperimentCfg) -> None:
    """Write the KPI records for InfluxDB of the Experiment's ``kpi_exporters``, if any are selected.

    No KPI file is written when any of the Runs in the Experiment failed.

    Args:
        experiment_output_directory: Experiment output root holding the result file.
        experiment_cfg: Experiment whose ``kpi_exporters`` select the exporters; empty to skip KPI export.
    """
    if not experiment_cfg.kpi_exporters:
        print("[INFO] No KPI exporters selected; KPI export is skipped.")
        return
    export_kpis(experiment_output_directory, experiment_cfg.kpi_exporters)


def main():
    args_cli, experiment_overrides = parse_experiment_runner_args()
    if args_cli.record_viewport_video:
        assert_viz_allows_viewport_recording(args_cli.visualizer)
    experiment_config_path = validate_experiment_config_path(args_cli.experiment_config)
    legacy_experiment_config = load_legacy_json_experiment_config(
        experiment_config_path,
        experiment_overrides,
    )
    # Legacy JSON Experiments take no overrides, so their jobs keep their own enable_cameras values.
    if args_cli.record_camera_video and legacy_experiment_config is None:
        experiment_overrides = [
            *experiment_overrides,
            *_camera_video_overrides(experiment_config_path, experiment_overrides),
        ]

    # AppLauncher must enable camera support before SimulationApp starts. Check if this is required.
    # Viewport recording needs the renderer that camera support loads.
    if (
        args_cli.record_camera_video
        or args_cli.record_viewport_video
        or _experiment_requires_cameras(experiment_config_path, legacy_experiment_config, experiment_overrides)
    ):
        args_cli.enable_cameras = True

    # Print the variations catalogue for each run's environment and exit.
    if args_cli.list_variations:
        with SimulationAppContext(args_cli):
            experiment_cfg = load_arena_experiment_from_config_file(
                experiment_config_path,
                device=args_cli.device,
                overrides=experiment_overrides,
            )
            _assert_camera_support_enabled(experiment_cfg, args_cli.enable_cameras)
            list_variations(experiment_cfg)
        return

    # Chunked dispatch (--chunk_size N). Splits this config across subprocesses so each
    # gets a fresh SimulationApp. Required for long sweeps because some host memory leaks
    # each cycle and is only reclaimed when the process exits — in-process teardown can't
    # release it.
    if args_cli.chunk_size is not None:
        assert legacy_experiment_config is not None, "--chunk_size currently supports only legacy JSON Experiments"

        if len(legacy_experiment_config["jobs"]) > args_cli.chunk_size:
            # TODO(alexmillane): Choose one timestamped Experiment output directory in the parent and pass that
            # exact path to every legacy chunk worker. Each worker currently creates its own timestamped directory
            # from --output_base_dir.
            assert (
                args_cli.experiment_output_directory is None
            ), "--experiment_output_directory is not supported when --chunk_size dispatches multiple chunks"
            run_legacy_json_in_chunks(args_cli, legacy_experiment_config)
            return

    if args_cli.experiment_output_directory is not None:
        experiment_output_directory = args_cli.experiment_output_directory
        _assert_exact_experiment_output_directory_is_available(experiment_output_directory)
    else:
        experiment_output_directory = Path(timestamped_run_dir(args_cli.output_base_dir))
    experiment_output_directory.mkdir(parents=True, exist_ok=True)

    with SimulationAppContext(args_cli):
        from isaaclab_arena.evaluation.arena_experiment_result import ArenaExperimentResult
        from isaaclab_arena.evaluation.arena_run import build_runs_info_table
        from isaaclab_arena.evaluation.run_execution import execute_experiment
        from isaaclab_arena.evaluation.run_status import RunStatus
        from isaaclab_arena.evaluation.variation_summary import build_categorical_variation_table
        from isaaclab_arena.metrics.metrics_logger import MetricsLogger
        from isaaclab_arena.visualization.report import build_report, serve_until_ctrl_c

        experiment_cfg = load_arena_experiment_from_config_file(
            experiment_config_path,
            device=args_cli.device,
            overrides=experiment_overrides,
        )
        for run_name in experiment_cfg.runs:
            ArenaExperimentResult.assert_run_name_is_safe_path_component(run_name)
        _assert_camera_support_enabled(experiment_cfg, args_cli.enable_cameras)
        metrics_logger = MetricsLogger()

        print(build_runs_info_table(experiment_cfg.runs.values(), []))

        if args_cli.record_viewport_video:
            print(f"[INFO] Video recording enabled. Videos will be saved to: {experiment_output_directory}")

        run_results = execute_experiment(
            experiment_cfg,
            output_dir=experiment_output_directory,
            record_viewport_video=args_cli.record_viewport_video,
            record_camera_video=args_cli.record_camera_video,
            continue_on_error=args_cli.continue_on_error,
        )
        for run_result in run_results:
            if run_result.metrics is not None:
                metrics_logger.append_job_metrics(run_result.run_name, run_result.metrics)

        print(build_runs_info_table(experiment_cfg.runs.values(), run_results))
        metrics_logger.print_metrics()

        experiment_result = _write_arena_experiment_result(experiment_cfg, run_results, experiment_output_directory)
        variation_table = build_categorical_variation_table(experiment_result)
        if variation_table.rows:
            print(variation_table)

        from isaaclab_arena.evaluation.experiment_timings import aggregate_experiment_timings

        completed_run_names = [
            run_result.run_name for run_result in run_results if run_result.status is RunStatus.COMPLETED
        ]
        timings_path = aggregate_experiment_timings(experiment_output_directory, completed_run_names)
        print(f"Wrote Arena Experiment timings to: {timings_path}")

        # Write HTML report.
        report_path = build_report(experiment_output_directory)

        _export_selected_kpis(experiment_output_directory, experiment_cfg)

        if args_cli.serve_evaluation_report:
            serve_until_ctrl_c(report_path.parent, args_cli.evaluation_report_port, report_path.name)


if __name__ == "__main__":
    main()
