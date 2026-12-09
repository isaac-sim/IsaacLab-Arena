# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check the original camera and trajectory evidence for a completed Arena Experiment."""

from __future__ import annotations

import argparse
import contextlib
import h5py
import json
import math
import numpy as np
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import imageio_ffmpeg

from isaaclab_arena.evaluation.arena_experiment_result import (
    ARENA_EXPERIMENT_DEFINITION_FILENAME,
    ARENA_EXPERIMENT_RESULT_FILENAME,
    ArenaExperimentResult,
)
from isaaclab_arena.evaluation.episode_budget import requested_episodes_per_rebuild
from isaaclab_arena.evaluation.episode_results_files import parse_episode_video_filename
from isaaclab_arena.evaluation.run_status import RunStatus
from isaaclab_arena.hydra.untyped_experiment import read_untyped_experiment


def _initial_state_problem(initial: h5py.Group | None) -> str | None:
    """Check the state tensors consumed by InteractiveScene.reset_to for each recorded asset."""
    if not isinstance(initial, h5py.Group):
        return "Trajectory is missing initial scene state"
    fields = {
        "articulation": ("root_pose", "root_velocity", "joint_position", "joint_velocity"),
        "rigid_object": ("root_pose", "root_velocity"),
        "deformable_object": ("nodal_position", "nodal_velocity"),
        "cable_object": ("segment_pose", "segment_velocity"),
        "gripper": (),
    }
    found = False
    for category, required in fields.items():
        for asset in initial.get(category, {}):
            found = True
            for field in required or (None,):
                tensor_path = f"{category}/{asset}/{field}" if field else f"{category}/{asset}"
                tensor = initial.get(tensor_path)
                if (
                    not isinstance(tensor, h5py.Dataset)
                    or not tensor.size
                    or tensor.shape[:1] != (1,)
                    or tensor.dtype.kind not in "fibu"
                    or not np.isfinite(tensor[()]).all()
                ):
                    return f"Invalid initial state tensor {tensor_path}"
    return None if found else "Trajectory is missing initial scene state"


def _trajectory_info(root: Path, path: Path, name: str, demo: h5py.Group) -> dict:
    actions = demo.get("actions")
    valid_actions = (
        isinstance(actions, h5py.Dataset) and actions.ndim == 2 and actions.shape[1] > 0 and actions.dtype.kind in "fiu"
    )
    problems = []
    if not valid_actions:
        problems.append("Missing or invalid trajectory actions")
    elif not np.isfinite(actions[:]).all():
        problems.append("Trajectory contains a nonfinite action")
    state_problem = _initial_state_problem(demo.get("initial_state"))
    if state_problem is not None:
        problems.append(state_problem)
    success = demo.attrs.get("success")
    return {
        "path": path.relative_to(root).as_posix(),
        "demo": name,
        "actions": actions.shape[0] if valid_actions else None,
        "success": bool(success) if success is not None else None,
        "issues": problems,
    }


def _demo_episode_id(demo: h5py.Group, field: str) -> int:
    identity = demo.get(f"episode_id/{field}")
    if isinstance(identity, h5py.Dataset) and identity.shape == (1,) and identity.dtype.kind in "iu":
        index = int(identity[0])
        if index >= 0:
            return index
    raise ValueError(f"has no valid episode_id/{field}; cannot match it to a result")


def _index_trajectories(run_dir: Path, issues: list[str]) -> dict:
    demos = defaultdict(list)
    pattern = re.compile(rf"dataset_{re.escape(run_dir.name)}_rebuild(\d+)(?:_failed)?\.hdf5")
    for path in sorted(run_dir.glob("*.hdf5")):
        match = pattern.fullmatch(path.name)
        if match is None:
            continue
        try:
            with h5py.File(path, "r") as dataset:
                data = dataset["data"]
                sim_args = json.loads(data.attrs.get("env_args", "{}")).get("sim_args", {})
                dt, decimation = sim_args.get("dt"), sim_args.get("decimation")
                period = None
                if (
                    isinstance(dt, (float, int))
                    and dt > 0
                    and math.isfinite(dt)
                    and type(decimation) is int
                    and decimation > 0
                ):
                    period = dt * decimation
                for name, demo in data.items():
                    location = f"{path.name}:/data/{name}"
                    try:
                        key = (
                            int(match[1]),
                            _demo_episode_id(demo, "env_id"),
                            _demo_episode_id(demo, "episode_in_env"),
                        )
                        info = _trajectory_info(run_dir.parent, path, name, demo)
                        info["control_step_dt"] = period
                        demos[key].append(info)
                    except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
                        issues.append(f"{location} {exc}")
        except (KeyError, OSError, AttributeError, TypeError, ValueError) as exc:
            issues.append(f"Cannot read {path.name}: {exc}")
    return demos


def _index_videos(run_dir: Path) -> dict:
    videos = defaultdict(lambda: defaultdict(list))
    # Experiment Runner writes the original observation-camera recordings directly into the Run directory.
    for path in sorted(run_dir.glob("*.mp4")):
        parsed = parse_episode_video_filename(path.name)
        if parsed is None or parsed.prefix != "robot-cam":
            continue
        key = (parsed.rebuild_index, parsed.env_index, parsed.episode_index)
        videos[key][parsed.camera_name].append(path)
    return videos


def _video_frame_count_and_fps(path: Path) -> tuple[int, float]:
    """Read the encoded frame rate and count every decodable frame without sending pixels to Python."""
    with contextlib.closing(imageio_ffmpeg.read_frames(path, output_params=["-frames:v", "1"])) as reader:
        fps = next(reader)["fps"]
    decode = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-xerror",
            "-threads",
            "1",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-vsync",
            "0",
            "-progress",
            "pipe:1",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    if decode.returncode:
        raise ValueError(decode.stderr.strip() or f"FFmpeg exited {decode.returncode}")
    progress = dict(line.split("=", 1) for line in decode.stdout.splitlines() if "=" in line)
    if progress.get("progress") != "end" or "frame" not in progress:
        raise ValueError("FFmpeg returned no completed frame count")
    return int(progress["frame"]), fps


def _check_episode(root: Path, run: str, key: tuple, record: dict, demos: list, videos: dict, cameras: set) -> dict:
    rebuild, env_id, episode = key
    problems = []
    length = record.get("episode_length")
    success = record.get("success")
    if record.get("resumed_from"):
        problems.append("Checkpoint continuation contains only the episode suffix; review the source evaluation.")
    if record.get("job_name", run) != run:
        problems.append(f"Episode job_name {record['job_name']!r} disagrees with Run {run!r}")
    if type(length) is not int or length < 1:
        problems.append("Missing or invalid episode_length")
    if type(success) is not bool:
        problems.append("Missing boolean episode outcome")

    period = record.get("control_step_dt", (record.get("progress") or {}).get("control_step_dt"))
    if period is not None and (type(period) not in (int, float) or not math.isfinite(period) or period <= 0):
        problems.append("Invalid episode control_step_dt")
        period = None

    trajectory = demos[0] if len(demos) == 1 else None
    if trajectory is None:
        problems.append(f"Expected one matching HDF5 demo, found {len(demos)}")
    else:
        if trajectory["actions"] is None or trajectory["actions"] != length:
            problems.append(f"Trajectory has {trajectory['actions']} actions for episode_length {length}")
        problems.extend(trajectory["issues"])
        if trajectory["success"] is not None and trajectory["success"] != success:
            problems.append("Trajectory outcome disagrees with episode result")
        trajectory_period = trajectory["control_step_dt"]
        if period is None:
            period = trajectory_period
        elif trajectory_period is not None and not math.isclose(period, trajectory_period, rel_tol=1e-6):
            problems.append("Trajectory control period disagrees with episode result")

    camera_paths = {}
    frames = {}
    video_fps = {}
    if not videos:
        problems.append("Missing original camera video")
    for camera in sorted(cameras):
        paths = videos.get(camera, [])
        if len(paths) != 1:
            problems.append(f"Expected one video for camera {camera}, found {len(paths)}")
            continue
        path = paths[0]
        camera_paths[camera] = path.relative_to(root).as_posix()
        try:
            frame_count, video_fps[camera] = _video_frame_count_and_fps(path)
        except (OSError, RuntimeError, ValueError) as exc:
            problems.append(f"Unreadable video {path.name}: {str(exc).splitlines()[0]}")
            continue
        frames[camera] = frame_count
        # CameraObsVideoRecorder writes one frame per nonterminal step. Applying action 0 produces frame 0.
        if not frame_count:
            problems.append(f"{path.name} has no decodable frames")
        elif type(length) is int and frame_count != length - 1:
            problems.append(f"{path.name} has {frame_count} frames, expected {length - 1} nonterminal steps")
    return {
        "run": run,
        "rebuild_index": rebuild,
        "env_id": env_id,
        "episode_in_env": episode,
        "episode_length": length,
        "success": success,
        "seed": record.get("seed"),
        "control_step_dt": period,
        "trajectory": trajectory,
        "videos": camera_paths,
        "video_frames": frames,
        "video_fps": video_fps,
        "issues": problems,
        "ready": not problems,
    }


def _requested_counts(config: dict) -> list[int | None] | None:
    limit = config.get("rollout_limit", {})
    # A source definition may refer to a producer's environment variable or typed default. The result file carries
    # the resolved budget. Re-evaluating those references on the analyst's machine can give a different count.
    replay_paths = config.get("recorded_variation_samples_paths") or []
    if isinstance(replay_paths, str) or isinstance(limit, str):
        return None
    rebuilds = len(replay_paths) or config.get("num_rebuilds", 1)
    total, per_rebuild = limit.get("num_episodes"), limit.get("num_episodes_per_rebuild")
    if any(isinstance(value, str) for value in (rebuilds, total, per_rebuild)):
        return None
    if per_rebuild and any(isinstance(count, str) for count in per_rebuild):
        return None
    return requested_episodes_per_rebuild(rebuilds, total, per_rebuild)


def inventory_failure_evidence(
    root: Path,
    *,
    experiment_config: Path | None = None,
    overrides: list[str] | None = None,
    runs: list[str] | None = None,
    cameras: list[str] | None = None,
) -> dict:
    """Join outcomes, replay inputs and camera footage by Run, rebuild, env and episode.

    Paths in the returned inventory are relative to the experiment output root. A missing budget is reported as
    unknown. Each requested camera must be present, defaulting to all camera names observed in the same rebuild.
    """
    root = Path(root)
    if not (root / ARENA_EXPERIMENT_RESULT_FILENAME).is_file():
        return {
            "runs": {},
            "episodes": [],
            "issues": [f"Missing {ARENA_EXPERIMENT_RESULT_FILENAME} in {root}"],
            "ready": False,
        }
    result = ArenaExperimentResult.from_experiment_output(root)
    saved_config = root / ARENA_EXPERIMENT_DEFINITION_FILENAME
    if experiment_config is None and saved_config.is_file():
        experiment_config = saved_config
    config_runs = None
    if experiment_config is not None or overrides:
        config_runs = read_untyped_experiment(experiment_config, overrides)["runs"]
    selected = set(runs) if runs is not None else set(result.runs)
    if runs is None and config_runs is not None:
        selected.update(config_runs)
    issues = []
    run_summaries = {}
    episodes = []
    for run in sorted(selected):
        ArenaExperimentResult.assert_run_name_is_safe_path_component(run)
        if run not in result.runs:
            issues.append(f"{run}: missing Run in experiment result")
            continue
        data = result.runs[run]
        run_issues = []
        if data["status"] != RunStatus.COMPLETED.value:
            run_issues.append(f"Run status is {data['status']!r}")
        run_dir = root / run
        demos = _index_trajectories(run_dir, run_issues)
        videos = _index_videos(run_dir)
        rebuild_cameras = defaultdict(set)
        for key, video_cameras in videos.items():
            rebuild_cameras[key[0]].update(video_cameras)

        counts = data.get("requested_episodes_per_rebuild")
        if config_runs is not None:
            if run in config_runs:
                configured_counts = _requested_counts(config_runs[run])
                if counts is not None and configured_counts is not None and counts != configured_counts:
                    run_issues.append(
                        f"Saved episode budgets {counts} disagree with the supplied Experiment Definition"
                        f" {configured_counts}"
                    )
                elif counts is None:
                    counts = configured_counts
            else:
                run_issues.append("Run is absent from the supplied Experiment Definition")
        records = {}
        duplicates = set()
        rebuild_counts = {}
        for rebuild in data["rebuilds"]:
            index = rebuild["index"]
            if index in rebuild_counts:
                run_issues.append(f"Duplicate rebuild {index}")
            rebuild_counts[index] = len(rebuild["episodes"])
            for record in rebuild["episodes"]:
                key = (index, record.get("env_id"), record.get("episode_in_env"))
                if not all(type(i) is int and i >= 0 for i in key):
                    run_issues.append(f"Invalid result identity {key}")
                elif key in records:
                    duplicates.add(key)
                else:
                    records[key] = record
        if counts is not None:
            for index, expected in enumerate(counts):
                actual = rebuild_counts.get(index)
                if actual is None or (expected is not None and actual != expected):
                    run_issues.append(f"Rebuild {index}: requested {expected} episodes, found {actual or 0}")
            for index in sorted(rebuild_counts.keys() - set(range(len(counts)))):
                run_issues.append(f"Unexpected rebuild {index}")
        if not records:
            run_issues.append("No completed episodes in experiment result")
        for orphan in sorted((videos.keys() | demos.keys()) - records.keys()):
            run_issues.append(f"Evidence for {orphan} has no matching episode result")

        run_episodes = []
        for key, record in sorted(records.items()):
            required_cameras = set(cameras) if cameras else rebuild_cameras[key[0]]
            entry = _check_episode(root, run, key, record, demos[key], videos[key], required_cameras)
            if key in duplicates:
                entry["issues"].append(f"Duplicate result identity {key}")
                entry["ready"] = False
            run_episodes.append(entry)
        episodes.extend(run_episodes)
        run_summaries[run] = {
            "requested": sum(counts) if counts and None not in counts else None,
            "completed": len(records),
            "ready": sum(item["ready"] for item in run_episodes),
            "environment": data["environment"],
            "policy_variant": data["policy_variant"],
            "status": data["status"],
        }
        issues.extend(f"{run}: {issue}" for issue in run_issues)
    return {
        "experiment_name": result.experiment_name,
        "git_stamp": result.git_stamp.to_dict(),
        "runs": run_summaries,
        "episodes": episodes,
        "issues": issues,
        "ready": bool(episodes) and not issues and all(item["ready"] for item in episodes),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path, help="Completed Experiment Runner output directory")
    parser.add_argument("--experiment-config", type=Path, help="Original Experiment Definition for budget checks")
    parser.add_argument("--override", action="append", help="Original Hydra override, repeatable")
    parser.add_argument("--run", action="append", help="Run to inspect, repeatable (default: all)")
    parser.add_argument("--camera", action="append", help="Required camera name, repeatable (default: all observed)")
    args = parser.parse_args()
    inventory = inventory_failure_evidence(
        args.output_root,
        experiment_config=args.experiment_config,
        overrides=args.override,
        runs=args.run,
        cameras=args.camera,
    )
    print(json.dumps(inventory, indent=2))
    return 0 if inventory["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
