# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Save a tracked event's post-action state and start a new closed-loop rollout from it."""

from __future__ import annotations

import json
import numpy as np
import os
import random
import tempfile
import torch
import uuid
from dataclasses import fields, is_dataclass
from enum import Enum
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from isaaclab_arena.utils.git_stamp import GitStamp

if TYPE_CHECKING:
    from collections.abc import Iterable

    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnv
    from isaaclab_arena.progress_tracking.tracked_event_cfg import TrackedEventOccurrence


def _tensor_row(tree, env_id):
    """Copy one environment's tensors to CPU, keeping the batch dimension for restore."""
    if isinstance(tree, dict):
        return {name: _tensor_row(value, env_id) for name, value in tree.items()}
    # Retaining a view here would serialize the backing storage of every parallel env.
    return tree[env_id : env_id + 1].detach().to(device="cpu", copy=True).contiguous()


def _to_device(tree, device):
    if isinstance(tree, dict):
        return {name: _to_device(value, device) for name, value in tree.items()}
    return tree.to(device)


def _config_data(value):
    """Describe declared configuration without serializing runtime objects or memory addresses."""
    if isinstance(value, partial):
        return [_config_data(value.func), _config_data(value.args), _config_data(value.keywords)]
    if isinstance(value, type) or callable(value):
        return [
            getattr(value, "__module__", type(value).__module__),
            getattr(value, "__qualname__", type(value).__qualname__),
        ]
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {f.name: _config_data(getattr(value, f.name)) for f in fields(value) if not f.name.startswith("_")}
    if isinstance(value, dict):
        return {key: _config_data(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_config_data(item) for item in value]
    if isinstance(value, (np.ndarray, torch.Tensor)):
        return value.tolist()
    if isinstance(value, slice):
        return [value.start, value.stop, value.step]
    if isinstance(value, str):
        return str(value)
    if value is None or isinstance(value, (int, str, bool, float)):
        return value
    return type(value).__qualname__


def _environment_signature(env):
    """Describe the scene, controls and task settings that must be compatible on restore."""
    scene = _config_data(env.cfg.scene)
    scene.pop("num_envs", None)
    # The spawn config may contain the placement sampled for env 0. On restore,
    # the checkpoint supplies the actual pose and velocity from the saved environment.
    for assets in (
        env.scene.articulations,
        env.scene.rigid_objects,
        env.scene.deformable_objects,
        env.scene.cable_objects,
    ):
        for name in assets:
            spawn_state = scene[name].get("init_state", {})
            spawn_state.pop("pos", None)
            spawn_state.pop("rot", None)
    config = {
        "scene": scene,
        "actions": _config_data(env.cfg.actions),
        "observations": _config_data(env.cfg.observations),
        "terminations": _config_data(env.cfg.terminations),
        "progress": _config_data(env.cfg.task_progress),
        "episode_metrics": _config_data(env.cfg.episode_recorders),
        "interval_events": {
            name: _config_data(env.event_manager.get_term_cfg(name))
            for name in env.event_manager.active_terms.get("interval", [])
        },
        "physics": _config_data(env.cfg.sim.physics),
        "gravity": list(env.cfg.sim.gravity),
        "step_dt": env.step_dt,
        "decimation": env.cfg.decimation,
        "max_episode_length": env.max_episode_length,
        "instruction": env.get_language_instruction(),
    }
    return config


def _check_configuration(expected, actual, path="environment"):
    # PhysX enables scene queries for picking in the Kit viewer. A headless checkpoint can gain that capability.
    if path == "environment.physics.enable_scene_query_support" and expected is False and actual is True:
        return
    if isinstance(expected, dict) and isinstance(actual, dict):
        assert (
            expected.keys() == actual.keys()
        ), f"Checkpoint fields differ at {path}: {expected.keys() ^ actual.keys()}"
        for key in expected:
            _check_configuration(expected[key], actual[key], f"{path}.{key}")
    else:
        assert expected == actual, f"Checkpoint mismatch at {path}: expected {expected!r}, got {actual!r}"


def _rng_state(device):
    algo, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algo, torch.from_numpy(keys.astype(np.int64)), pos, has_gauss, cached),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None,
    }


def _restore_rng(state, device):
    random.setstate(state["python"])
    algo, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((algo, keys.numpy().astype(np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


class EventCheckpointHandler:
    """Handle capturing and restoring events through checkpoints."""

    def __init__(
        self,
        events: Iterable[str],
        resume_path: str | Path | None,
        output_dir: str | Path,
        run: str,
        rebuild: int,
    ):
        self.events = set(events)
        self.output_dir = Path(output_dir)
        self.run = run
        self.rebuild = rebuild
        self.git_stamp = GitStamp.from_environment().to_dict()
        self.references = {}
        self.pending = {}
        self.resume_path = Path(resume_path).resolve() if resume_path else None
        self.origin = None
        self.loaded_checkpoint = None
        if self.resume_path:
            self.loaded_checkpoint = torch.load(self.resume_path, map_location="cpu", weights_only=True)
            assert self.loaded_checkpoint["format"] == "arena-event-v1", "Unsupported Arena event checkpoint format."
            assert not self.loaded_checkpoint["terminal"], "A terminal checkpoint has no next policy step."

    def prepare_builder(self, cfg: ArenaEnvBuilderCfg) -> None:
        """Give the builder the source episode's seed, variations and placement before it constructs the scene."""
        if self.loaded_checkpoint is None:
            return
        assert cfg.num_envs == 1, "Restore a single occurrence with num_envs=1."
        samples = self.loaded_checkpoint["samples"]
        cfg.seed = self.loaded_checkpoint["seed"]
        cfg.recorded_variation_samples_path = None
        if samples:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", dir=self.output_dir, prefix="resume_samples_", suffix=".jsonl", delete=False
            ) as stream:
                stream.write(json.dumps(samples) + "\n")
                cfg.recorded_variation_samples_path = stream.name

    def attach(self, env: IsaacLabArenaManagerBasedRLEnv) -> None:
        """Check that the live environment supports checkpointing and register a listener for selected events."""
        from isaaclab.actuators.actuator_pd import DCMotor, IdealPDActuator, ImplicitActuator
        from isaaclab.envs.mdp.actions.binary_joint_actions import BinaryJointAction
        from isaaclab.envs.mdp.actions.joint_actions import JointAction
        from isaaclab.utils.string import string_to_callable

        tracker = env.progress_tracker
        assert tracker is not None, "Event checkpoints require task progress tracking."
        unknown = self.events.difference(tracker.tracked_event_names)
        assert not unknown, f"Unknown tracked events {sorted(unknown)}. Available: {tracker.tracked_event_names}"
        obs = env.observation_manager
        assert not any(obs._group_obs_term_history_buffer.values()) and not any(
            obs._group_obs_term_delay_buffer.values()
        ), "Checkpoint continuation does not support observation histories or delays."
        assert not env.command_manager.active_terms, "Checkpoint continuation does not support stateful command terms."
        for name in env.action_manager.active_terms:
            term = env.action_manager.get_term(name)
            assert isinstance(
                term, (JointAction, BinaryJointAction)
            ), f"Checkpoint continuation supports joint-action controllers; {name!r} uses {type(term).__name__}."
        for robot in env.scene.articulations.values():
            for name, cfg in robot.cfg.actuators.items():
                actuator_type = (
                    string_to_callable(cfg.class_type) if isinstance(cfg.class_type, str) else cfg.class_type
                )
                assert actuator_type in (
                    ImplicitActuator,
                    IdealPDActuator,
                    DCMotor,
                ), f"Actuator {name!r} ({actuator_type.__name__}) has no checkpoint adapter."
        self.environment_signature = _environment_signature(env)
        if self.events:
            tracker.on_tracked_event = self._on_event
        env.event_checkpoint_handler = self

    def _on_event(self, event: TrackedEventOccurrence) -> None:
        """Queue the occurrence until the environment reaches the capture point for this step."""
        if event.name in self.events:
            self.pending.setdefault(event.env_idx, []).append(event)

    def detach(self, env: IsaacLabArenaManagerBasedRLEnv) -> None:
        """Remove the checkpoint listener when a rollout ends or raises."""
        if env.progress_tracker is not None:
            env.progress_tracker.on_tracked_event = None
        env.event_checkpoint_handler = None

    def capture(self, env: IsaacLabArenaManagerBasedRLEnv, env_ids: torch.Tensor, terminal: bool) -> None:
        """Save one checkpoint for each environment where a selected event occurred.

        If the episode ends, capture the environment just before reset. If not,
        capture it once Isaac Lab has computed the observation for the next action.
        """
        from isaaclab_arena.recording.common_terms import record_placement_sample, record_variation_samples

        # Check if there are any pending events that have not been processed/captured yet.
        if not self.pending:
            return

        # Determine which environments have events to capture.
        env_ids_to_capture = set(env_ids.tolist()).intersection(self.pending)
        scene = env.scene.get_state(is_relative=True) if env_ids_to_capture else None

        for env_id in sorted(env_ids_to_capture):
            occurrences = self.pending.pop(env_id)
            step = occurrences[0].step
            names = sorted(event.name for event in occurrences)
            episode = env.get_episode_index(env_id)

            # Record source information for the checkpoint being recorded came from.
            checkpoint_source = {
                "run": self.run,
                "rebuild": self.rebuild,
                "env_id": env_id,
                "episode_in_env": episode,
                "step": step,
                "events": names,
            }

            # Record samples data for the checkpoint.
            samples = {}
            for key, value in (
                ("variations", record_variation_samples(env, env_id)),
                ("placement", record_placement_sample(env, env_id)),
            ):
                if value is not None:
                    samples[key] = value

            # Record target joint data for the checkpoint.
            targets = {}
            for name, robot in env.scene.articulations.items():
                targets[name] = {
                    key: _tensor_row(getattr(robot.data, key).torch, env_id)
                    for key in ("joint_pos_target", "joint_vel_target", "joint_effort_target")
                }

            # Assemble the data that will be saved to the checkpoint file.
            payload = {
                "format": "arena-event-v1",
                "git_stamp": self.git_stamp,
                "source": checkpoint_source,
                "terminal": terminal,
                "seed": env.cfg.seed,
                "samples": samples,
                "environment": self.environment_signature,
                "scene": _tensor_row(scene, env_id),
                "joint_targets": targets,
                "common_step": env.common_step_counter,
                "sim_step": env._sim_step_counter,
                "action": _tensor_row(env.action_manager.action, env_id),
                "prev_action": _tensor_row(env.action_manager.prev_action, env_id),
                # Terminal capture precedes the automatic reset and the next policy observation.
                "observation": None if terminal else _tensor_row(env.obs_buf, env_id),
                "rest_positions": env.object_initial_rest_pose_recorder.checkpoint_state(
                    env_id, env.scene.env_origins[env_id]
                ),
                "progress": env.progress_tracker.checkpoint_state(env_id),
                "rng": _rng_state(env.device),
                "episode_metrics": env.episode_recorder.checkpoint_state(env_id),
                "interval_timers": [
                    float(timer[0 if timer.numel() == 1 else env_id])
                    for timer in env.event_manager._interval_term_time_left
                ],
            }

            # Save the checkpoint to a temporary file and then link it to the final path.
            directory = self.output_dir / "event_checkpoints"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"r{self.rebuild}-env{env_id}-ep{episode}-step{step}-{uuid.uuid4().hex}.pt"
            with tempfile.NamedTemporaryFile(dir=directory) as stream:
                torch.save(payload, stream)
                stream.flush()
                # Make the final path visible only after the whole checkpoint has been written.
                os.link(stream.name, path)
            reference = {**checkpoint_source, "terminal": terminal, "path": str(path.relative_to(self.output_dir))}
            self.references.setdefault((env_id, episode), []).append(reference)
            # The index is useful even if the rollout stops before its JSONL episode record is written.
            with (directory / f"index-{self.rebuild}.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(reference) + "\n")
            print(f"Saved event checkpoint for {', '.join(names)} at episode step {step}: {path}", flush=True)
        if not terminal:
            # Idle environments also advance physics and can emit tracker events. They have no assigned episode.
            self.pending.clear()

    def episode_fields(self, env_id: int, episode: int) -> dict:
        """Hand a finished episode's checkpoint references and optional resume origin to the results writer."""
        fields = {}
        if references := self.references.pop((env_id, episode), []):
            fields["event_checkpoints"] = references
        if self.origin is not None and episode == 0:
            fields["resumed_from"] = self.origin
        return fields

    def restore(self, env: IsaacLabArenaManagerBasedRLEnv) -> dict:
        """Restore the scene and episode state from the checkpoint and return the observation for the next policy action."""

        from isaaclab_arena.recording.common_terms import record_variation_samples

        state = self.loaded_checkpoint
        checkpoint_source = state["source"]

        # Check that the new environment has compatible settings and the same sampled variations.
        _check_configuration(state["environment"], self.environment_signature)
        _check_configuration(state["samples"].get("variations"), record_variation_samples(env, 0), "variations")

        # Put the robot and objects back where they were.
        env.scene.reset_to(_to_device(state["scene"], env.device), is_relative=True)

        # Restore the actions and the joint targets the controller was following.
        env.action_manager.process_action(state["action"].to(env.device))
        env.action_manager.prev_action.copy_(state["prev_action"])
        for name, targets in state["joint_targets"].items():
            robot = env.scene.articulations[name]
            robot.set_joint_position_target_index(target=targets["joint_pos_target"].to(env.device))
            robot.set_joint_velocity_target_index(target=targets["joint_vel_target"].to(env.device))
            robot.set_joint_effort_target_index(target=targets["joint_effort_target"].to(env.device))
        env.scene.write_data_to_sim()
        env.sim.forward()
        if env.has_rtx_sensors:
            env.sim.render()

        # Continue counting from the saved step so the episode keeps its original time limit.
        env.episode_length_buf[0] = checkpoint_source["step"]
        env.common_step_counter = state["common_step"]
        env._task_progress_step = state["common_step"]
        env._sim_step_counter = state["sim_step"]

        # Restore what Arena had already measured, including task progress and each object's initial rest position.
        env.object_initial_rest_pose_recorder.restore_checkpoint_state(
            0, env.scene.env_origins[0], state["rest_positions"]
        )
        env.progress_tracker.restore_checkpoint_state(0, state["progress"])
        env.episode_recorder.restore_checkpoint_state(0, state["episode_metrics"])

        # Restore the remaining time until the next scheduled event is suppose to run.
        for timer, value in zip(env.event_manager._interval_term_time_left, state["interval_timers"], strict=True):
            timer.fill_(value)
        env.extras["progress_tracking"] = env.progress_tracker.get_progress_snapshot()
        _restore_rng(state["rng"], env.device)

        # Give the policy the observation recorded at this step for its first action.
        env.obs_buf = _to_device(state["observation"], env.device)

        # The initial reset already recorded the spawn pose. Start the new trajectory at the restored pose.
        env.recorder_manager.reset(env.reset_env_ids)
        env.recorder_manager.record_post_reset(env.reset_env_ids)

        # Record which checkpoint this run started from so it can be traced back to the original episode.
        self.origin = checkpoint_source | {"path": str(self.resume_path)}
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / f"resume_origin_rebuild{self.rebuild}.json").open("x", encoding="utf-8") as stream:
            json.dump(self.origin, stream, indent=2)
            stream.write("\n")
        print(f"Restored {self.resume_path}. Next policy action is episode step {self.origin['step'] + 1}.", flush=True)
        return env.obs_buf
