# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Evaluate tracked events by replaying a selected completed episode's recorded actions."""

from __future__ import annotations

import h5py
import json
import math
import torch
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from isaaclab_arena.evaluation.arena_experiment_result import ArenaExperimentResult

if TYPE_CHECKING:
    from isaaclab_arena.evaluation.arena_run import ArenaRunCfg
    from isaaclab_arena.evaluation.event_checkpoints import EventCheckpoints


def _source_episode(run_result: dict, rebuild: int, demo: h5py.Group) -> dict:
    """Join the HDF5 identity to exactly one completed episode in this rebuild."""
    assert run_result["status"] == "completed", "Replay requires a completed Run"
    ids = {}
    for name in ("env_id", "episode_in_env"):
        key = f"episode_id/{name}"
        assert (
            key in demo and demo[key].shape == (1,) and demo[key].dtype.kind in "iu"
        ), f"Invalid or missing {demo.name}/{key}"
        ids[name] = int(demo[key][0])
    matches = []
    for item in run_result["rebuilds"]:
        if item["index"] == rebuild:
            matches.extend(row for row in item["episodes"] if all(row[k] == value for k, value in ids.items()))
    assert len(matches) == 1, f"Expected one source episode for rebuild {rebuild}, {ids}. Found {len(matches)}"
    row = matches[0]
    assert not row.get(
        "resumed_from"
    ), "This demo starts at an event checkpoint. Use resume_checkpoint to recover its episode history."
    if row["success"] is not None and "success" in demo.attrs:
        assert bool(demo.attrs["success"]) == row["success"], f"HDF5 outcome and episode result disagree for {ids}"
    assert "actions" in demo and demo["actions"].ndim == 2, f"Expected batched action vectors in {demo.name}"
    assert len(demo["actions"]) == row["episode_length"] > 0, f"Source result and action count disagree for {ids}"
    assert "initial_state" in demo, f"Dataset {demo.name} lacks a recorded initial state"
    return row


def _select_dataset(evaluation: Path, run: str, rebuild: int, demo: str, relative_path: str | None) -> Path:
    stem = f"dataset_{run}_rebuild{rebuild}"
    candidates = [Path(run) / f"{stem}.hdf5", Path(run) / f"{stem}_failed.hdf5"]
    if relative_path is not None:
        path = Path(relative_path)
        assert (
            path in candidates
        ), f"Select the inventory trajectory.path for Run {run}, rebuild {rebuild}: {candidates}"
        return path
    matches = []
    for path in candidates:
        if (evaluation / path).is_file():
            with h5py.File(evaluation / path, "r") as file:
                if demo in file["data"]:
                    matches.append(path)
    assert len(matches) == 1, f"Found {len(matches)} datasets containing {demo}. Select --dataset from the inventory."
    return matches[0]


def _state_fields(group: h5py.Group, prefix: str = "") -> dict[str, h5py.Dataset]:
    """Index physical state fields. Arena additionally records derived kinematics in the same group."""
    fields = {}
    for name, entry in group.items():
        if not prefix and name == "kinematics":
            continue
        path = f"{prefix}/{name}" if prefix else name
        if isinstance(entry, h5py.Group):
            fields.update(_state_fields(entry, path))
        else:
            fields[path] = entry
    return fields


def _scene_fields(state: dict, prefix: str = "") -> dict[str, torch.Tensor]:
    fields = {}
    for name, value in state.items():
        path = f"{prefix}/{name}" if prefix else name
        if isinstance(value, dict):
            fields.update(_scene_fields(value, path))
        else:
            fields[path] = value
    return fields


def _read_initial_state(demo: h5py.Group, scene_state: dict, device) -> dict:
    """Read relative scene state and check every simulated asset and tensor shape before resetting."""
    recorded = _state_fields(demo["initial_state"])
    live = _scene_fields(scene_state)
    assert recorded and recorded.keys() == live.keys(), (
        f"Scene fields differ from {demo.name}. Missing {live.keys() - recorded.keys()},"
        f" unexpected {recorded.keys() - live.keys()}"
    )
    for key, dataset in recorded.items():
        assert dataset.shape == live[key].shape, f"Initial state shape mismatch for {key}"
        node = scene_state
        components = key.split("/")
        for component in components[:-1]:
            node = node[component]
        node[components[-1]] = torch.as_tensor(dataset[()], device=device)
    return scene_state


class _StateComparison:
    """Compare selected recorded states to relative scene state at the same post-action recorder hook."""

    def __init__(self, demo: h5py.Group, atol: float):
        self.expected = _state_fields(demo["states"]) if "states" in demo else {}
        self.atol = atol
        self.first_mismatch = None
        self.checked_steps = 0
        self.mismatched_steps = 0
        for name, dataset in self.expected.items():
            assert len(dataset) == len(demo["actions"]), f"Source states are misaligned with actions for {name}"

    def check(self, step: int, state: dict):
        live = _scene_fields(state)
        assert live.keys() == self.expected.keys(), "Replay scene and source have different post-step state fields"
        assert step == self.checked_steps + 1, "Replay post-step observations must follow recorded action order"
        self.checked_steps = step
        for key, dataset in self.expected.items():
            value = live[key][0]
            expected = torch.as_tensor(dataset[step - 1], device=value.device)
            assert value.shape == expected.shape, f"Post-step state shape differs for {key}"
            # q and -q represent the same orientation. Align root and cable segment quaternions before comparing.
            if key.endswith(("/root_pose", "/segment_pose")):
                q = value[..., 3:]
                sign = torch.where((q * expected[..., 3:]).sum(dim=-1, keepdim=True) < 0, -1, 1)
                value = torch.cat((value[..., :3], sign * q), dim=-1)
            if not torch.isfinite(value).all() or not torch.allclose(value, expected, rtol=0, atol=self.atol):
                error = (value.float() - expected.float()).abs().max().item()
                self.mismatched_steps += 1
                if self.first_mismatch is None:
                    self.first_mismatch = {
                        "step": step,
                        "field": key,
                        "max_abs_error": error if math.isfinite(error) else None,
                    }
                break

    def result(self) -> dict:
        return {
            "status": "unavailable" if not self.expected else ("diverged" if self.first_mismatch else "matched"),
            "checked_steps": self.checked_steps,
            "mismatched_steps": self.mismatched_steps,
            "absolute_tolerance": self.atol,
            "first_mismatch": self.first_mismatch,
        }


def _replay_actions(
    run_cfg: ArenaRunCfg,
    rebuild: int,
    source: dict,
    demo: h5py.Group,
    atol: float,
    checkpoints: EventCheckpoints | None,
) -> dict:
    from isaaclab.managers.recorder_manager import (
        DatasetExportMode,
        RecorderManagerBaseCfg,
        RecorderTerm,
        RecorderTermCfg,
    )

    from isaaclab_arena.evaluation.arena_run import RolloutLimitCfg
    from isaaclab_arena.evaluation.run_execution import build_arena_builder_from_run_cfg
    from isaaclab_arena.variations.variation_base import get_enabled_variations_by_key

    comparison = _StateComparison(demo, atol)

    class CompareAfterAction(RecorderTerm):
        def record_post_step(self):
            comparison.check(int(self._env.episode_length_buf[0]), self._env.scene.get_state(is_relative=True))
            return None, None

    actions = torch.from_numpy(demo["actions"][()])
    with NamedTemporaryFile(mode="w", suffix=".jsonl", encoding="utf-8") as selected:
        # The replay scheduler assigns records in file order. Give its only slot the selected demo's row.
        selected.write(json.dumps(source) + "\n")
        selected.flush()
        builder_cfg = replace(
            run_cfg.environment_builder,
            seed=source["seed"] if source["seed"] is not None else run_cfg.environment_builder.seed + rebuild,
            num_envs=1,
            recorded_variation_samples_path=selected.name,
            record_trajectories=False,
        )
        selected_run = replace(
            run_cfg,
            environment_builder=builder_cfg,
            recorded_variation_samples_paths=None,
            num_rebuilds=1,
            rollout_limit=RolloutLimitCfg(num_episodes=1),
        )
        builder = build_arena_builder_from_run_cfg(selected_run, rebuild)
        env_cfg, kwargs = builder.build_env_cfg()
        active_variations = get_enabled_variations_by_key(builder.get_all_variations())
        missing = active_variations.keys() - source.get("variations", {}).keys()
        assert not missing, f"Source lacks samples for enabled variations: {sorted(missing)}"
        env_cfg.recorders = RecorderManagerBaseCfg(dataset_export_mode=DatasetExportMode.EXPORT_NONE)
        if comparison.expected:
            env_cfg.recorders.replay_comparison = RecorderTermCfg(class_type=CompareAfterAction)
        wrapped = builder.make_registered(env_cfg, kwargs)
        try:
            # Isaac Lab's reset_to is an unwrapped initialization entry point, as in replay_demos.py.
            # Limit starts to one so the terminal step cannot replace it or clear its event history.
            env = wrapped.unwrapped
            env.configure_episode_limit(1)
            initial = _read_initial_state(demo, env.scene.get_state(is_relative=True), env.device)
            env.reset_to(initial, torch.tensor([0], device=env.device), is_relative=True)
            if checkpoints is not None:
                checkpoints.attach(env, policy=None)
            assert actions.shape[1] == env.action_manager.total_action_dim, "Source action layout does not fit this Run"
            terminated = truncated = False
            steps = 0
            for steps, action in enumerate(actions.to(env.device), start=1):
                _, _, done, timed_out, _ = env.step(action.unsqueeze(0))
                terminated, truncated = bool(done[0]), bool(timed_out[0])
                if terminated or truncated:
                    break
            tracker = env.progress_tracker
            occurrences = tracker.get_tracked_event_occurrences()[0] if tracker is not None else []
            success = None
            if "success" in env.termination_manager.active_terms:
                success = bool(env.termination_manager.get_term("success")[0])
            report = {
                "steps": steps,
                "terminated": terminated,
                "truncated": truncated,
                "success": success,
                "matches_source_boundary": steps == len(actions) and (terminated or truncated),
                "control_step_dt": float(env.step_dt),
                "tracked_events": [{"name": occurrence.name, "step": occurrence.step} for occurrence in occurrences],
                "state_comparison": comparison.result(),
            }
            if checkpoints is not None:
                report["event_checkpoints"] = checkpoints.episode_fields(0, 0).get("event_checkpoints", [])
            return report
        finally:
            if checkpoints is not None:
                checkpoints.detach(wrapped.unwrapped)
            wrapped.close()


def replay_episode(
    evaluation: Path,
    run_cfg: ArenaRunCfg,
    rebuild: int,
    demo_name: str,
    *,
    dataset_path: str | None = None,
    state_atol: float = 0.01,
    checkpoint_events: list[str] | None = None,
    checkpoint_output: Path | None = None,
) -> dict:
    """Replay one HDF5 demo in an independently constructed environment and return its evidence report.

    The trusted Run configuration must match the source evaluation, including variation settings. A step of one
    identifies the state immediately after applying actions[0]. Only the selected demo's actions are executed.
    """
    from isaaclab_arena.evaluation.arena_experiment_result import build_arena_run_result_metadata

    assert math.isfinite(state_atol) and state_atol >= 0, "State tolerance must be finite and nonnegative"
    assert Path(demo_name).name == demo_name and demo_name, "Select a single HDF5 demo name"
    result = ArenaExperimentResult.from_experiment_output(evaluation)
    run = run_cfg.name
    assert run in result.runs and Path(run).name == run, f"Unknown Run {run!r}"
    run_result = result.runs[run]
    assert (
        build_arena_run_result_metadata(run_cfg)["environment"]["name"] == run_result["environment"]["name"]
    ), f"Experiment definition and recorded Run {run!r} select different environments"
    dataset = _select_dataset(evaluation, run, rebuild, demo_name, dataset_path)
    with h5py.File(evaluation / dataset, "r") as file, torch.inference_mode():
        assert demo_name in file["data"], f"Demo {demo_name!r} missing from {dataset}"
        demo = file["data"][demo_name]
        source = _source_episode(run_result, rebuild, demo)
        recorded_episode = {
            "experiment": result.experiment_name,
            "run": run,
            "rebuild": rebuild,
            "env_id": source["env_id"],
            "episode_in_env": source["episode_in_env"],
            "dataset": str(dataset),
            "demo": demo_name,
        }
        checkpoints = None
        if checkpoint_events:
            from isaaclab_arena.evaluation.event_checkpoints import EventCheckpoints

            assert checkpoint_output is not None and not checkpoint_output.resolve().is_relative_to(
                evaluation.resolve()
            ), "Select a checkpoint output directory outside the original evaluation"
            checkpoints = EventCheckpoints(
                events=checkpoint_events,
                resume_path=None,
                fresh_policy=False,
                output_dir=checkpoint_output,
                run=run,
                rebuild=rebuild,
                replay_source=recorded_episode,
            )
        replay = _replay_actions(run_cfg, rebuild, source, demo, state_atol, checkpoints)
    return {
        "source": {
            **recorded_episode,
            "git_stamp": result.git_stamp.to_dict(),
            "episode_length": source["episode_length"],
            "success": source["success"],
        },
        "tracked_event_factories": run_cfg.environment_builder.tracked_event_factories,
        "replay": replay,
    }


def main():
    from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
    from isaaclab_arena.evaluation.arena_experiment_config_loader import build_arena_experiment_cfg
    from isaaclab_arena.evaluation.episode_results_files import find_episode_video_files
    from isaaclab_arena.hydra.untyped_experiment import read_untyped_experiment
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext

    parser = get_isaaclab_arena_cli_parser()
    parser.add_argument("--experiment_config", required=True, type=Path, help="Trusted source Experiment Definition")
    parser.add_argument("--evaluation", required=True, type=Path, help="Completed evaluation directory")
    parser.add_argument("--run", required=True)
    parser.add_argument("--rebuild", type=int, default=0)
    parser.add_argument("--demo", required=True, help="HDF5 group name, e.g. demo_7")
    parser.add_argument(
        "--dataset", help="Inventory trajectory.path relative to evaluation, required for ambiguous demo names"
    )
    parser.add_argument(
        "--override", action="append", help="Original Hydra override applied during capture (repeatable)"
    )
    parser.add_argument("--event_factory", action="append", default=[], help="Trusted module:function (repeatable)")
    parser.add_argument(
        "--checkpoint_event",
        action="append",
        default=[],
        metavar="NAME",
        help=(
            "Save a replay-derived checkpoint for this event next to the report (repeatable). Resume with a fresh"
            " policy."
        ),
    )
    parser.add_argument(
        "--state_atol", type=float, default=0.01, help="Absolute tolerance per physical state component"
    )
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path outside the source evaluation")
    args = parser.parse_args()
    assert not args.output.exists(), f"Replay result already exists: {args.output}"
    assert not args.output.resolve().is_relative_to(
        args.evaluation.resolve()
    ), "Write replay outputs outside source data"
    untyped = read_untyped_experiment(args.experiment_config, args.override)
    assert args.run in untyped["runs"], f"Unknown configured Run {args.run!r}"
    ArenaExperimentResult.assert_run_name_is_safe_path_component(args.run)
    # Experiment Runner's --record_camera_video can turn cameras on after reading the original YAML.
    # Restore those sensors even when the original Experiment Definition left them disabled.
    environment = untyped["runs"][args.run]["environment"]
    if find_episode_video_files(args.evaluation / args.run):
        environment["enable_cameras"] = True
    args.enable_cameras = args.enable_cameras or environment.get("enable_cameras", False)
    with SimulationAppContext(args):
        run = build_arena_experiment_cfg(untyped, device=args.device).runs[args.run]
        factories = run.environment_builder.tracked_event_factories
        run.environment_builder.tracked_event_factories = list(dict.fromkeys([*factories, *args.event_factory]))
        report = replay_episode(
            args.evaluation,
            run,
            args.rebuild,
            args.demo,
            dataset_path=args.dataset,
            state_atol=args.state_atol,
            checkpoint_events=args.checkpoint_event,
            checkpoint_output=args.output.parent,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
        print(f"Saved replay evidence for {args.demo} to {args.output}", flush=True)


if __name__ == "__main__":
    main()
