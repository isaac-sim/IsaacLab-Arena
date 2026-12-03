# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import copy
import json
import numpy as np
import os
import subprocess
import yaml
from pathlib import Path
from types import SimpleNamespace

import imageio.v2 as imageio
import pytest

from isaaclab_arena.evaluation.arena_experiment_result import ARENA_EXPERIMENT_RESULT_FILENAME
from isaaclab_arena.evaluation.experiment_runner_cli import parse_experiment_runner_args
from isaaclab_arena.recording.episode_results import read_episode_records
from isaaclab_arena.tests.utils.constants import TestConstants
from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app
from isaaclab_arena.tests.utils.subprocess import run_subprocess
from isaaclab_arena_benchmarking.tests.utils.influxdb_kpi_records_validation import (
    assert_influxdb_kpi_records_are_valid,
)

HEADLESS = True
NUM_STEPS = 2
DEFAULT_VISUALIZER = "kit"


def test_experiment_runner_parses_native_hydra_overrides():
    args_cli, experiment_overrides = parse_experiment_runner_args([
        "--experiment_config",
        "experiment.yaml",
        "runs.baseline.rollout_limit.num_steps=2",
        "runs.baseline.environment.enable_cameras=true",
        "runs.baseline.environment_builder.record_trajectories=true",
    ])

    assert args_cli.experiment_config == "experiment.yaml"
    assert experiment_overrides == [
        "runs.baseline.rollout_limit.num_steps=2",
        "runs.baseline.environment.enable_cameras=true",
        "runs.baseline.environment_builder.record_trajectories=true",
    ]


def test_experiment_runner_exports_the_kpis_selected_by_the_experiment(monkeypatch, tmp_path):
    from isaaclab_arena.evaluation import experiment_runner

    exported_selections = []
    monkeypatch.setattr(
        experiment_runner,
        "export_kpis",
        lambda output_dir, names, **kwargs: exported_selections.append((output_dir, list(names), kwargs)),
    )

    experiment_runner._export_selected_kpis(tmp_path, SimpleNamespace(kpi_exporters=["success_rate", "timing"]))

    assert exported_selections == [(tmp_path, ["success_rate", "timing"], {})]


def test_experiment_runner_skips_kpi_export_when_the_experiment_selects_none(monkeypatch, tmp_path, capsys):
    from isaaclab_arena.evaluation import experiment_runner

    exported_selections = []
    monkeypatch.setattr(experiment_runner, "export_kpis", lambda *args, **kwargs: exported_selections.append(args))

    experiment_runner._export_selected_kpis(tmp_path, SimpleNamespace(kpi_exporters=[]))

    assert exported_selections == []
    assert "KPI export is skipped" in capsys.readouterr().out


def test_experiment_runner_parses_timestamped_base_or_exact_output_directory(tmp_path):
    exact_experiment_output_directory = tmp_path / "exact-experiment-output"
    timestamped_experiment_output_base_directory = tmp_path / "timestamped-experiment-outputs"

    default_arguments, default_experiment_overrides = parse_experiment_runner_args([
        "--experiment_config",
        "experiment.yaml",
    ])
    assert default_arguments.output_base_dir == "outputs"
    assert default_arguments.experiment_output_directory is None
    assert default_experiment_overrides == []

    timestamped_output_arguments, timestamped_output_experiment_overrides = parse_experiment_runner_args([
        "--output_base_dir",
        str(timestamped_experiment_output_base_directory),
    ])
    assert timestamped_output_arguments.output_base_dir == str(timestamped_experiment_output_base_directory)
    assert timestamped_output_arguments.experiment_output_directory is None
    assert timestamped_output_experiment_overrides == []

    exact_output_arguments, exact_output_experiment_overrides = parse_experiment_runner_args([
        "--experiment_config",
        "experiment.yaml",
        "--experiment_output_directory",
        str(exact_experiment_output_directory),
    ])
    assert exact_output_arguments.experiment_output_directory == exact_experiment_output_directory
    assert exact_output_experiment_overrides == []


def test_experiment_runner_rejects_timestamped_base_with_exact_output_directory(tmp_path):
    """Reject mutually exclusive output directory flags in a fresh process."""
    result = subprocess.run(
        [
            TestConstants.python_path,
            f"{TestConstants.evaluation_dir}/experiment_runner.py",
            "--output_base_dir",
            str(tmp_path / "timestamped-experiment-outputs"),
            "--experiment_output_directory",
            str(tmp_path / "exact-experiment-output"),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert result.returncode != 0
    assert "argument --experiment_output_directory: not allowed with argument --output_base_dir" in result.stderr


@pytest.mark.with_subprocess
def test_experiment_runner_rejects_unknown_non_hydra_arguments():
    """Reject misspelled CLI flags in a fresh process."""
    result = subprocess.run(
        [TestConstants.python_path, f"{TestConstants.evaluation_dir}/experiment_runner.py", "--headles"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert result.returncode != 0
    assert "Unrecognized arguments: --headles" in result.stderr


def write_jobs_config_to_file(jobs: list[dict], tmp_file_path: str):
    jobs_config = {"jobs": jobs}

    with open(tmp_file_path, "w", encoding="utf-8") as f:
        json.dump(jobs_config, f, indent=4)


def run_experiment_runner(
    experiment_config_path: str,
    headless: bool = HEADLESS,
    config_option: str = "--eval_jobs_config",
    extra_args: list[str] | None = None,
    capture_output: bool = False,
    timeout_sec: int | None = None,
) -> subprocess.CompletedProcess[str] | None:
    """Run the Experiment Runner as a subprocess with timeout.

    --continue_on_error is NOT passed, so the Experiment Runner re-raises on the
    first job failure, exiting non-zero.  run_subprocess() detects that and
    raises CalledProcessError, which surfaces as a test failure.

    Args:
        experiment_config_path: Path to the Experiment configuration file.
        headless: Whether to run in headless mode.
        config_option: CLI option used to pass the Experiment path.
        extra_args: Additional Experiment Runner arguments.
        capture_output: Whether to capture and return the subprocess output.
        timeout_sec: Override the default subprocess timeout in seconds.

    Returns:
        The completed subprocess when output is captured, otherwise None.
    """
    args = [TestConstants.python_path, f"{TestConstants.evaluation_dir}/experiment_runner.py"]
    args.append(config_option)
    args.append(experiment_config_path)
    args.extend(extra_args or [])
    if not headless:
        args.append("--viz")
        args.append(DEFAULT_VISUALIZER)

    return run_subprocess(args, capture_output=capture_output, timeout_sec=timeout_sec)


def test_written_experiment_result_has_integer_end_timestamp_for_every_run(monkeypatch, tmp_path):
    from isaaclab_arena.evaluation import arena_experiment_result
    from isaaclab_arena.evaluation.arena_run import ArenaRunResult
    from isaaclab_arena.evaluation.experiment_runner import _write_arena_experiment_result
    from isaaclab_arena.evaluation.run_status import RunStatus

    monkeypatch.setattr(
        arena_experiment_result,
        "build_arena_run_result_metadata",
        lambda run_cfg: {
            "environment": {"name": "env", "definition": "env"},
            "policy_variant": "zero_action",
        },
    )
    experiment_cfg = SimpleNamespace(
        name="pnp_benchmark", runs={"passing": SimpleNamespace(), "failing": SimpleNamespace()}
    )
    run_results = [
        ArenaRunResult(
            run_name="passing",
            status=RunStatus.COMPLETED,
            start_timestamp_ns=1792799000000000000,
            end_timestamp_ns=1792800000000000000,
        ),
        ArenaRunResult(
            run_name="failing",
            status=RunStatus.FAILED,
            start_timestamp_ns=1760313600000000000,
            end_timestamp_ns=1760313700000000000,
        ),
    ]
    (tmp_path / "passing").mkdir()

    experiment_result = _write_arena_experiment_result(experiment_cfg, run_results, tmp_path)

    assert experiment_result.to_dict()["experiment_name"] == "pnp_benchmark"
    runs = experiment_result.to_dict()["runs"]
    assert runs["passing"]["start_timestamp_ns"] == 1792799000000000000
    assert runs["passing"]["end_timestamp_ns"] == 1792800000000000000
    assert runs["failing"]["start_timestamp_ns"] == 1760313600000000000
    assert runs["failing"]["end_timestamp_ns"] == 1760313700000000000


@pytest.mark.with_subprocess
def test_experiment_runner_from_typed_yaml(tmp_path):
    """Execute a typed YAML Experiment through the Experiment Runner CLI."""
    experiment_config_path = tmp_path / "experiment.yaml"
    experiment_config_path.write_text(
        """
kpi_exporters: [success_rate, timing]
runs:
  yaml_baseline:
    environment:
      type: pick_and_place_maple_table
    policy:
      type: zero_action
    rollout_limit:
      num_steps: 10
""",
        encoding="utf-8",
    )

    result = run_experiment_runner(
        str(experiment_config_path),
        config_option="--experiment_config",
        extra_args=[
            "--experiment_output_directory",
            str(tmp_path / "output"),
            "runs.yaml_baseline.rollout_limit.num_steps=2",
        ],
        capture_output=True,
    )
    assert result is not None
    run_row = next(line for line in result.stdout.splitlines() if "yaml_baseline" in line and "pending" in line)
    run_cells = [cell.strip() for cell in run_row.split("|")[1:-1]]
    assert run_cells[4] == "2"
    assert (tmp_path / "output/index.html").is_file()
    assert (tmp_path / "output/yaml_baseline/episode_results_rebuild0.jsonl").is_file()
    experiment_result_path = tmp_path / "output" / ARENA_EXPERIMENT_RESULT_FILENAME
    experiment_result = json.loads(experiment_result_path.read_text(encoding="utf-8"))
    assert list(experiment_result["runs"]) == ["yaml_baseline"]
    run_result = experiment_result["runs"]["yaml_baseline"]
    assert run_result["environment"] == {
        "name": "pick_and_place_maple_table",
        "definition": "pick_and_place_maple_table",
    }
    assert run_result["policy_variant"] == "zero_action"
    assert run_result["status"] == "completed"
    assert isinstance(run_result["start_timestamp_ns"], int)
    assert isinstance(run_result["end_timestamp_ns"], int)
    assert set(run_result) == {
        "environment",
        "policy_variant",
        "status",
        "start_timestamp_ns",
        "end_timestamp_ns",
        "rebuilds",
    }
    # The timing file exists only when a timer ran, so it is checked when present.
    kpis_filenames = {path.name for path in (tmp_path / "output").glob("kpis_*.json")}
    assert "kpis_success_rates.json" in kpis_filenames
    assert kpis_filenames <= {"kpis_success_rates.json", "kpis_timing.json"}
    for kpis_filename in kpis_filenames:
        experiment_kpis = json.loads((tmp_path / "output" / kpis_filename).read_text(encoding="utf-8"))
        assert_influxdb_kpi_records_are_valid(experiment_kpis)
        assert {record["timestamp_ns"] for record in experiment_kpis} == {run_result["end_timestamp_ns"]}


@pytest.mark.with_subprocess
def test_experiment_runner_records_one_viewport_video_per_rebuild(tmp_path):
    """Record each rebuild's viewport to its own file, from a headless Kit visualizer."""
    experiment_config_path = tmp_path / "experiment.yaml"
    experiment_config_path.write_text(
        """
runs:
  viewport:
    environment:
      type: cube_goal_pose
    policy:
      type: zero_action
    rollout_limit:
      num_steps: 3
    num_rebuilds: 2
""",
        encoding="utf-8",
    )

    run_experiment_runner(
        str(experiment_config_path),
        extra_args=["--experiment_output_directory", str(tmp_path / "output"), "--record_viewport_video"],
    )

    video_paths = sorted((tmp_path / "output").rglob("*.mp4"))
    assert [path.name for path in video_paths] == ["viewport-rebuild0_0000.mp4", "viewport-rebuild1_0000.mp4"]
    # The recorder also writes a clip whose frames are all black, so check each rebuild's last frame was drawn.
    for video_path in video_paths:
        with imageio.get_reader(str(video_path)) as reader:
            frame_means = [np.asarray(frame).mean() for frame in reader]
        assert frame_means[-1] > 10, f"{video_path.name} is black"


def test_experiment_runner_rejects_viewport_recording_with_viz_none_before_simulation_starts(monkeypatch, tmp_path):
    """--viz none disables every visualizer, so viewport recording fails before Isaac Sim starts."""
    from isaaclab_arena.evaluation import experiment_runner

    class SimulationStarted(Exception):
        pass

    def fail_when_simulation_starts(_args_cli):
        raise SimulationStarted

    experiment_config_path = tmp_path / "experiment.yaml"
    experiment_config_path.write_text("runs: {}\n", encoding="utf-8")
    monkeypatch.setattr(experiment_runner, "SimulationAppContext", fail_when_simulation_starts)
    monkeypatch.setattr(
        "sys.argv",
        [
            "experiment_runner.py",
            "--experiment_config",
            str(experiment_config_path),
            "--viz",
            "none",
            "--record_viewport_video",
        ],
    )

    with pytest.raises(AssertionError, match="--viz none disables all visualizers"):
        experiment_runner.main()


@pytest.mark.with_subprocess
def test_experiment_runner_replays_recorded_variation_samples(tmp_path):
    """Record and replay variation samples through the typed Experiment Runner CLI."""
    source_config_path = (
        Path(TestConstants.arena_environments_dir)
        / "experiment_configs"
        / "placement_record_replay"
        / "variation_replay_e2e.yaml"
    )
    source_config = yaml.safe_load(source_config_path.read_text(encoding="utf-8"))
    source_run = source_config["runs"]["variation_e2e"]
    output_dir = tmp_path / "output"
    record_results_paths = [output_dir / "variation_record" / "episode_results_rebuild0.jsonl"]
    replay_run = copy.deepcopy(source_run)
    replay_run["environment_builder"]["seed"] = 123
    replay_run["recorded_variation_samples_paths"] = [str(path) for path in record_results_paths]
    replay_run.pop("num_rebuilds")
    experiment_config_path = tmp_path / "variation_replay_e2e.yaml"
    experiment_config_path.write_text(
        yaml.safe_dump({"runs": {"variation_record": source_run, "variation_replay": replay_run}}),
        encoding="utf-8",
    )

    run_experiment_runner(
        str(experiment_config_path),
        config_option="--experiment_config",
        extra_args=["--experiment_output_directory", str(output_dir)],
    )

    expected_variation_keys = {
        "light.hdr_image",
        "pick_up_object.disappear",
        "droid_rel_joint_pos.camera_extrinsics_wrist_camera",
    }
    for rebuild_index, record_results_path in enumerate(record_results_paths):
        recorded = read_episode_records(record_results_path)
        assert len(recorded) == source_run["rollout_limit"]["num_episodes"]
        assert all(set(record["variations"]) == expected_variation_keys for record in recorded)

        replay_results_path = output_dir / "variation_replay" / f"episode_results_rebuild{rebuild_index}.jsonl"
        replayed = read_episode_records(replay_results_path)

        assert len(replayed) == len(recorded)
        assert sorted(record["replay_source_record_index"] for record in replayed) == list(range(len(recorded)))
        for replay_record in replayed:
            source_record = recorded[replay_record["replay_source_record_index"]]
            assert replay_record["variations"] == source_record["variations"]


@pytest.mark.with_subprocess
def test_experiment_runner_finishes_episode_budget_across_rebuilds(tmp_path):
    """Override the timeout through the CLI and match each rebuild's episode allocation to trajectories."""
    import h5py

    experiment_config_path = tmp_path / "finite_episodes.yaml"
    experiment_config_path.write_text(
        """
runs:
  finite_episodes:
    environment:
      type: pick_and_place_maple_table
    environment_builder:
      num_envs: 2
      record_trajectories: true
    policy:
      type: zero_action
    rollout_limit:
      num_episodes: 7
    num_rebuilds: 2
""",
        encoding="utf-8",
    )
    output_dir = tmp_path / "output"
    run_experiment_runner(
        str(experiment_config_path),
        config_option="--experiment_config",
        extra_args=[
            "--experiment_output_directory",
            str(output_dir),
            "+runs.finite_episodes.environment_builder.env_cfg_override={episode_length_s:0.2}",
        ],
    )

    experiment_result = json.loads((output_dir / ARENA_EXPERIMENT_RESULT_FILENAME).read_text(encoding="utf-8"))
    run_result = experiment_result["runs"]["finite_episodes"]
    assert run_result["status"] == "completed"
    assert [len(rebuild["episodes"]) for rebuild in run_result["rebuilds"]] == [4, 3]
    run_dir = output_dir / "finite_episodes"
    for rebuild_index, expected_count in enumerate((4, 3)):
        records_path = run_dir / f"episode_results_rebuild{rebuild_index}.jsonl"
        records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines()]
        assert len(records) == expected_count
        # At the default 15 Hz control rate, the CLI's 0.2 s timeout is three steps.
        assert all(record["episode_length"] == 3 for record in records)
        records_by_identity = {(record["env_id"], record["episode_in_env"]): record for record in records}
        assert len(records_by_identity) == expected_count
        dataset_path = run_dir / f"dataset_finite_episodes_rebuild{rebuild_index}.hdf5"
        with h5py.File(dataset_path, "r") as dataset:
            assert len(dataset["data"]) == expected_count
            exported_identities = set()
            for demo in dataset["data"].values():
                identity = (int(demo["episode_id/env_id"][0]), int(demo["episode_id/episode_in_env"][0]))
                assert identity not in exported_identities
                exported_identities.add(identity)
                record = records_by_identity[identity]
                assert demo["actions"].shape[0] == record["episode_length"] > 0
                assert bool(demo["success"][0]) is record["success"]
            assert exported_identities == set(records_by_identity)


@pytest.mark.with_subprocess
def test_experiment_runner_two_jobs_zero_action(tmp_path):
    """Test experiment_runner with 2 jobs using zero_action policy on different objects."""
    jobs = [
        {
            "name": "gr1_open_microwave_cracker_box",
            "arena_env_args": {
                "environment": "gr1_open_microwave",
                "object": "cracker_box",
                "embodiment": "gr1_joint",
            },
            "num_steps": NUM_STEPS,
            "policy_type": "zero_action",
            "policy_args": {},
        },
        {
            "name": "gr1_open_microwave_sugar_box",
            "arena_env_args": {
                "environment": "gr1_open_microwave",
                "object": "sugar_box",
                "embodiment": "gr1_joint",
            },
            "num_steps": NUM_STEPS,
            "policy_type": "zero_action",
            "policy_args": {},
        },
    ]

    temp_config_path = str(tmp_path / "test_experiment_runner_two_jobs_zero_action.json")
    write_jobs_config_to_file(jobs, temp_config_path)
    run_experiment_runner(temp_config_path)


@pytest.mark.with_subprocess
def test_experiment_runner_multiple_environments(tmp_path):
    """Test experiment_runner with jobs across different environments."""
    jobs = [
        {
            "name": "kitchen_pick_cracker_box",
            "arena_env_args": {
                "environment": "kitchen_pick_and_place",
                "object": "cracker_box",
                "embodiment": "gr1_joint",
            },
            "num_steps": NUM_STEPS,
            "policy_type": "zero_action",
            "policy_args": {},
        },
        {
            "name": "kitchen_pick_power_drill",
            "arena_env_args": {
                "environment": "put_item_in_fridge_and_close_door",
                "object": "power_drill",
                "embodiment": "gr1_pink",
            },
            "num_steps": NUM_STEPS,
            "policy_type": "zero_action",
            "policy_args": {},
        },
    ]

    temp_config_path = str(tmp_path / "test_experiment_runner_multiple_environments.json")
    write_jobs_config_to_file(jobs, temp_config_path)
    run_experiment_runner(temp_config_path)


@pytest.mark.with_subprocess
def test_experiment_runner_different_embodiments(tmp_path):
    """Test experiment_runner with jobs using different embodiments."""
    jobs = [
        {
            "name": "kitchen_pick_gr1_pink",
            "arena_env_args": {
                "environment": "kitchen_pick_and_place",
                "object": "tomato_soup_can",
                "embodiment": "gr1_pink",
            },
            "num_steps": NUM_STEPS,
            "policy_type": "zero_action",
            "policy_args": {},
        },
        {
            "name": "kitchen_pick_franka",
            "arena_env_args": {
                "environment": "kitchen_pick_and_place",
                "object": "tomato_soup_can",
                "embodiment": "franka_ik",
            },
            "num_steps": NUM_STEPS,
            "policy_type": "zero_action",
            "policy_args": {},
        },
    ]

    temp_config_path = str(tmp_path / "test_experiment_runner_different_embodiments.json")
    write_jobs_config_to_file(jobs, temp_config_path)
    run_experiment_runner(temp_config_path)


@pytest.mark.with_subprocess
def test_experiment_runner_from_existing_config():
    """Test experiment_runner using the zero_action_jobs_config.json and verify no jobs failed."""
    config_path = f"{TestConstants.arena_environments_dir}/eval_jobs_configs/zero_action_jobs_config.json"
    assert os.path.exists(config_path), f"Config file not found: {config_path}"
    run_experiment_runner(config_path)


@pytest.mark.with_subprocess
def test_experiment_runner_with_variations(tmp_path):
    """Test experiment_runner applies a per-job variations block via Hydra overrides."""
    jobs = [
        {
            "name": "maple_table_hdr_variation",
            "arena_env_args": {
                "environment": "pick_and_place_maple_table",
                "embodiment": "droid_abs_joint_pos",
            },
            "num_steps": NUM_STEPS,
            "policy_type": "zero_action",
            "policy_config_dict": {},
            "variations": {"light": {"hdr_image": {"enabled": True}}},
        },
    ]

    temp_config_path = str(tmp_path / "test_experiment_runner_with_variations.json")
    write_jobs_config_to_file(jobs, temp_config_path)
    run_experiment_runner(temp_config_path)


CAMERA_VIDEO_EXPERIMENT_YAML = """
runs:
  cameras_unset:
    environment:
      type: pick_and_place_maple_table
    policy:
      type: zero_action
  cameras_on:
    environment:
      type: pick_and_place_maple_table
      enable_cameras: true
    policy:
      type: zero_action
"""


def test_camera_video_overrides_turn_on_each_unset_runs_cameras(tmp_path):
    from isaaclab_arena.evaluation import experiment_runner
    from isaaclab_arena.hydra.typed_experiment_loader import load_arena_experiment_from_yaml
    from isaaclab_arena.policy.zero_action_policy import ZeroActionPolicyCfg
    from isaaclab_arena_environments.pick_and_place_maple_table_environment import PickAndPlaceMapleTableEnvironmentCfg

    experiment_config_path = tmp_path / "experiment.yaml"
    experiment_config_path.write_text(CAMERA_VIDEO_EXPERIMENT_YAML, encoding="utf-8")

    camera_video_overrides = experiment_runner._camera_video_overrides(experiment_config_path, [])
    experiment_cfg = load_arena_experiment_from_yaml(
        experiment_config_path,
        environment_cfg_types={"pick_and_place_maple_table": PickAndPlaceMapleTableEnvironmentCfg},
        policy_cfg_type_resolver=lambda name: {"zero_action": ZeroActionPolicyCfg}[name],
        overrides=camera_video_overrides,
    )

    assert camera_video_overrides == ["runs.cameras_unset.environment.enable_cameras=true"]
    assert all(run_cfg.environment.enable_cameras is True for run_cfg in experiment_cfg.runs.values())


@pytest.mark.parametrize("enable_cameras", ["false", "off"])
def test_experiment_runner_rejects_camera_video_for_runs_with_cameras_off_before_simulation_starts(
    monkeypatch, tmp_path, enable_cameras
):
    from isaaclab_arena.evaluation import experiment_runner

    class SimulationStarted(Exception):
        pass

    def fail_when_simulation_starts(_args_cli):
        raise SimulationStarted

    experiment_config_path = tmp_path / "experiment.yaml"
    experiment_config_path.write_text(CAMERA_VIDEO_EXPERIMENT_YAML, encoding="utf-8")
    monkeypatch.setattr(experiment_runner, "SimulationAppContext", fail_when_simulation_starts)
    monkeypatch.setattr(
        "sys.argv",
        [
            "experiment_runner.py",
            "--experiment_config",
            str(experiment_config_path),
            "--output_base_dir",
            str(tmp_path / "outputs"),
            "--viz",
            "none",
            "--record_camera_video",
            f"runs.cameras_unset.environment.enable_cameras={enable_cameras}",
        ],
    )

    with pytest.raises(AssertionError, match=r"Runs \['cameras_unset'\] turn their cameras off"):
        experiment_runner.main()


def test_graph_spec_run_spawns_cameras_turned_on_by_an_override(monkeypatch):
    """An enable_cameras override sets the graph-spec config field, which must reach the environment CLI."""
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.evaluation import legacy_graph_environment_cli

    class EnvironmentArgsRead(Exception):
        pass

    environment_args_read = []

    def read_environment_args(environment_args):
        environment_args_read.append(environment_args)
        raise EnvironmentArgsRead

    monkeypatch.setattr(legacy_graph_environment_cli, "legacy_environment_args_to_cli_args", read_environment_args)
    graph_environment_cfg = legacy_graph_environment_cli.LegacyGraphEnvironmentCfg(
        enable_cameras=True, env_spec_path="env_graph.yaml", per_run_overrides={}
    )

    with pytest.raises(EnvironmentArgsRead):
        legacy_graph_environment_cli.build_arena_builder_from_legacy_graph(
            graph_environment_cfg, ArenaEnvBuilderCfg(), hydra_overrides=[]
        )

    assert environment_args_read == [{"environment": "env_graph.yaml", "enable_cameras": True}]


@pytest.mark.with_subprocess
def test_experiment_runner_enable_cameras(tmp_path):
    """Test experiment_runner with enable_cameras set to true."""
    jobs = [
        {
            "name": "kitchen_pick_and_place_no_cameras",
            "arena_env_args": {
                "environment": "kitchen_pick_and_place",
                "object": "cracker_box",
                "embodiment": "franka_ik",
            },
            "num_steps": NUM_STEPS,
            "policy_type": "zero_action",
            "policy_args": {},
        },
        {
            "name": "kitchen_pick_and_place",
            "arena_env_args": {
                "enable_cameras": True,
                "environment": "kitchen_pick_and_place",
                "object": "cracker_box",
                "embodiment": "franka_ik",
            },
            "num_steps": NUM_STEPS,
            "policy_type": "zero_action",
            "policy_args": {},
        },
    ]

    temp_config_path = str(tmp_path / "test_experiment_runner_enable_cameras.json")
    write_jobs_config_to_file(jobs, temp_config_path)
    run_experiment_runner(temp_config_path)


@pytest.mark.with_subprocess
def test_experiment_runner_graph_spec_with_variation(tmp_path):
    """Eval a graph-spec env (built from YAML) with --enable_cameras and a camera variation.

    Mirrors the example-environment camera-variation job but sources the env from a graph spec
    YAML, exercising that the Experiment Runner builds graph-spec envs and that --enable_cameras reaches
    the embodiment so the wrist camera (and its variation) resolve.
    """
    graph_spec_yaml = f"{TestConstants.test_data_dir}/pick_and_place_maple_table_env_graph.yaml"
    assert os.path.exists(graph_spec_yaml), f"Graph spec YAML not found: {graph_spec_yaml}"
    jobs = [
        {
            "name": "maple_table_graph_spec_camera_variation",
            "arena_env_args": {
                "enable_cameras": True,
                "environment": graph_spec_yaml,
            },
            "num_steps": NUM_STEPS,
            "policy_type": "zero_action",
            "policy_args": {},
            "variations": {
                "light": {"hdr_image": {"enabled": True}},
                "droid_abs_joint_pos": {"camera_extrinsics_wrist_camera": {"enabled": True}},
            },
        },
    ]

    temp_config_path = str(tmp_path / "test_experiment_runner_graph_spec_with_variation.json")
    write_jobs_config_to_file(jobs, temp_config_path)
    run_experiment_runner(temp_config_path)


def _test_eval_config_variation_lands_in_events_cfg(simulation_app):
    """Enable a wrist camera extrinsics variation and check that it shows up as an event term in the cfg."""
    from isaaclab_arena.evaluation.legacy_eval_config import run_cfgs_from_legacy_eval_config
    from isaaclab_arena.evaluation.run_execution import build_arena_builder_from_run_cfg

    camera_name = "wrist_camera"
    event_name = f"{camera_name}_extrinsics_variation"

    experiment_config = {
        "jobs": [{
            "name": "maple_table_camera_extrinsics",
            "arena_env_args": {
                "num_envs": 1,
                "enable_cameras": True,
                "environment": "pick_and_place_maple_table",
                "embodiment": "droid_abs_joint_pos",
            },
            "num_steps": NUM_STEPS,
            "policy_type": "zero_action",
            "policy_config_dict": {},
            # Enabling wrist camera extrinsics variation.
            "variations": {"droid_abs_joint_pos": {f"camera_extrinsics_{camera_name}": {"enabled": True}}},
        }]
    }
    (run_cfg,) = run_cfgs_from_legacy_eval_config(experiment_config, device="cuda:0")
    arena_builder = build_arena_builder_from_run_cfg(run_cfg)
    _, env_cfg, env_kwargs = arena_builder.build_registered()
    env = arena_builder.make_registered(env_cfg, env_kwargs)
    try:
        env_cfg = env.unwrapped.cfg
        assert hasattr(env_cfg.events, event_name), (
            f"Variation enabled via the run's variations block must add '{event_name}' to env_cfg.events; "
            f"got event fields: {sorted(vars(env_cfg.events))}."
        )
        event_cfg = getattr(env_cfg.events, event_name)
        assert event_cfg.func.__name__ == "apply_camera_extrinsics_from_sampler"
        assert event_cfg.mode == "reset"
        assert event_cfg.params["asset_cfg"].name == camera_name
    finally:
        env.close()
    return True


@pytest.mark.with_cameras
def test_eval_config_variation_lands_in_events_cfg():
    assert run_function_with_persistent_simulation_app(
        _test_eval_config_variation_lands_in_events_cfg,
        headless=HEADLESS,
        enable_cameras=True,
    )
