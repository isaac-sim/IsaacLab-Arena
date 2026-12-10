# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from isaaclab_arena.evaluation.arena_experiment_config_loader import build_arena_experiment_cfg
from isaaclab_arena.evaluation.episode_results_files import EXPERIMENT_DEFINITION_FILENAME
from isaaclab_arena.evaluation.experiment_runner_cli import parse_experiment_runner_args
from isaaclab_arena.hydra.untyped_experiment import read_untyped_experiment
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


def _experiment_requires_cameras(untyped_experiment: dict[str, Any]) -> bool:
    """Return whether any Run of the untyped Experiment enables ``environment.enable_cameras``."""
    return any(
        run_values["environment"].get("enable_cameras", False) for run_values in untyped_experiment["runs"].values()
    )


def _enable_cameras_for_camera_video(untyped_experiment: dict[str, Any]) -> None:
    """Set ``environment.enable_cameras`` to true on every Run of the untyped Experiment.

    Camera video records each Run's ``camera_obs`` observations, which exist only when the Run's environment spawns
    its cameras, so recording spawns them as ``policy_runner.py`` does, also in a Run that sets the value to false.
    Prints the Runs whose cameras it turns on.

    Args:
        untyped_experiment: Experiment from ``read_untyped_experiment``, with the shared values merged into each Run.
            Its Runs are changed in place.
    """
    # A false value is not always the author's choice: an Experiment written from a typed config, such as the one
    # an OSMO task runs, spells out every default, including enable_cameras: false.
    run_names_with_cameras_turned_on = []
    for run_name, run_values in untyped_experiment["runs"].items():
        environment_values = run_values["environment"]
        if environment_values.get("enable_cameras") is not True:
            run_names_with_cameras_turned_on.append(run_name)
            environment_values["enable_cameras"] = True
    if run_names_with_cameras_turned_on:
        print(
            f"[INFO] --record_camera_video turns on the cameras of Runs {run_names_with_cameras_turned_on}.",
            flush=True,
        )


def _assert_camera_support_enabled(experiment_cfg: ArenaExperimentCfg, enable_cameras: bool) -> None:
    """Check that AppLauncher enabled camera support requested by typed Runs."""
    camera_run_names = [run_cfg.name for run_cfg in experiment_cfg.runs.values() if run_cfg.environment.enable_cameras]
    # Camera support is decided from the values before startup, so an environment config whose enable_cameras
    # defaults to True is only seen here.
    assert not camera_run_names or enable_cameras, (
        f"Runs {camera_run_names} enable environment cameras by default, but AppLauncher started without camera "
        "support. Set environment.enable_cameras: true in these Runs, or pass --enable_cameras."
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


def _read_checkpoint_run(checkpoint: Path) -> dict:
    """Return an experiment configuration for continuing an episode from a given recorded event checkpoint.

    For a checkpoint in ``pickup/event_checkpoints/``, read the Run named ``pickup`` from the
    evaluation's saved experiment YAML. Set up one environment to finish that episode.
    """
    checkpoint = checkpoint.absolute()
    source_run = checkpoint.parent.parent
    experiment = read_untyped_experiment(source_run.parent / EXPERIMENT_DEFINITION_FILENAME)
    assert source_run.name in experiment["runs"], f"Experiment does not define the checkpoint's Run {source_run.name!r}"
    run = experiment["runs"][source_run.name]
    experiment["runs"] = {source_run.name: run}
    run.update(
        num_rebuilds=1,
        rollout_limit={"num_episodes": 1},
        recorded_variation_samples_paths=None,
        resume_checkpoint=str(checkpoint),
    )
    run.setdefault("environment_builder", {}).update(num_envs=1, recorded_variation_samples_path=None)
    return experiment


def main():
    args_cli, experiment_overrides = parse_experiment_runner_args()
    if args_cli.record_viewport_video:
        assert_viz_allows_viewport_recording(args_cli.visualizer)

    # Read the Experiment before SimulationApp starts: AppLauncher must know whether a Run needs cameras, and invalid
    # values fail before startup. The typed configs are built from the same values once the app runs. Viewport
    # recording needs the renderer that camera support loads.
    if args_cli.resume_checkpoint:
        untyped_experiment = _read_checkpoint_run(args_cli.resume_checkpoint)
    else:
        untyped_experiment = read_untyped_experiment(args_cli.experiment_config, experiment_overrides)
    if args_cli.record_camera_video:
        _enable_cameras_for_camera_video(untyped_experiment)
    if (
        args_cli.record_camera_video
        or args_cli.record_viewport_video
        or _experiment_requires_cameras(untyped_experiment)
    ):
        args_cli.enable_cameras = True

    # Print the variations catalogue for each run's environment and exit.
    if args_cli.list_variations:
        with SimulationAppContext(args_cli):
            experiment_cfg = build_arena_experiment_cfg(untyped_experiment, device=args_cli.device)
            _assert_camera_support_enabled(experiment_cfg, args_cli.enable_cameras)
            list_variations(experiment_cfg)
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
        from isaaclab_arena.visualization.report import build_report, serve_until_ctrl_c

        experiment_cfg = build_arena_experiment_cfg(untyped_experiment, device=args_cli.device)
        for run_name in experiment_cfg.runs:
            ArenaExperimentResult.assert_run_name_is_safe_path_component(run_name)
        _assert_camera_support_enabled(experiment_cfg, args_cli.enable_cameras)
        if any(run.checkpoint_events for run in experiment_cfg.runs.values()):
            from isaaclab_arena.hydra.typed_experiment_serializer import serialize_arena_experiment_to_yaml

            with (experiment_output_directory / EXPERIMENT_DEFINITION_FILENAME).open("x", encoding="utf-8") as stream:
                stream.write(serialize_arena_experiment_to_yaml(experiment_cfg))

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

        experiment_result = _write_arena_experiment_result(experiment_cfg, run_results, experiment_output_directory)
        print(build_runs_info_table(experiment_cfg.runs.values(), run_results, experiment_result))
        variation_table = build_categorical_variation_table(experiment_result)
        if variation_table.rows:
            print(variation_table)

        from isaaclab_arena.evaluation.experiment_outputs import aggregate_experiment_run_outputs

        aggregate_experiment_run_outputs(
            experiment_output_directory,
            [run_result.run_name for run_result in run_results if run_result.status is RunStatus.COMPLETED],
        )

        # Write HTML report.
        report_path = build_report(experiment_output_directory)

        _export_selected_kpis(experiment_output_directory, experiment_cfg)

        if args_cli.serve_evaluation_report:
            serve_until_ctrl_c(report_path.parent, args_cli.evaluation_report_port, report_path.name)


if __name__ == "__main__":
    main()
