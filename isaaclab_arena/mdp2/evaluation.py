# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run Arena evaluations on a standard Lab MDP2RLEnv.

An Arena builder and a Lab Gym registration both supply an MDP2RLEnvCfg. At build time we
add the recording stages that need access to the scene before Lab resets it. At run time
the Gym wrapper gives Arena's shared rollout loop the episode information it needs.
"""

from __future__ import annotations

import datetime
import gymnasium as gym
import importlib
import json
import math
import torch
import weakref
from contextlib import ExitStack
from copy import copy, deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from isaaclab.app import validate_launch
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnv, MDP2RLEnvCfg, Stage, Step
from isaaclab_tasks.utils.hydra import resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

from isaaclab_arena.environment_spec.env_cfg_override import apply_env_cfg_override
from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg, EmbodimentCamerasCfg
from isaaclab_arena.environments.arena_environment_factory import LabMDP2EnvironmentCfg
from isaaclab_arena.mdp2.episode_progress import MDP2EpisodeProgress, needs_progress_before_reset, tasks_with_paths
from isaaclab_arena.mdp2.trajectories import MDP2Trajectories, dataset_recorder_cfg, requires_physics_step_recording
from isaaclab_arena.video.video_recording import VideoRecordingCfg, add_viewport_visualizer, wrap_env_for_video

if TYPE_CHECKING:
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.evaluation.arena_run import ArenaRunCfg
    from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderManager


def _load_lab_environment(run: ArenaRunCfg) -> tuple[str, MDP2RLEnvCfg]:
    """Load the config registered with Gym and apply this run's overrides to a private copy.

    A Lab registration supplies the whole scene. Without an Arena builder there is no
    placement pool, variation catalogue or embodiment camera config to customize.
    """
    assert isinstance(run.environment, LabMDP2EnvironmentCfg)
    module, _, gym_id = run.environment.gym_id.rpartition(":")
    assert gym_id, "A lab_mdp2 environment requires environment.gym_id."
    if module:
        importlib.import_module(module)
    options = run.environment_builder
    assert (
        not run.variations and not options.recorded_variation_samples_path
    ), f"{gym_id} supplies no Arena variations or placements to configure or replay"
    assert (
        options.placement_seed is None and options.resolve_on_reset is None
    ), f"{gym_id} supplies no Arena placement solver for the requested placement options"
    assert (
        options.cameras == EmbodimentCamerasCfg()
    ), f"{gym_id} declares its cameras in its Lab scene config. Use env_cfg_override to configure them."
    cfg = deepcopy(load_cfg_from_registry(gym_id, "env_cfg_entry_point"))
    assert isinstance(cfg, MDP2RLEnvCfg), f"{gym_id} must supply a Lab MDP2RLEnvCfg"
    cfg = resolve_presets(cfg, [options.presets] if options.presets else [])
    if options.env_cfg_override:
        apply_env_cfg_override(cfg, options.env_cfg_override)
    cfg.scene.num_envs = options.num_envs
    cfg.sim.device = options.device
    if options.disable_fabric:
        cfg.sim.use_fabric = False
    if options.env_spacing != ArenaEnvBuilderCfg.env_spacing:
        cfg.scene.env_spacing = options.env_spacing
    cfg.seed = options.seed
    if options.visualizer is not None:
        validate_launch(cfg, {"visualizer": options.visualizer, "require_kit": True})
    return gym_id, cfg


def _add_recording_observations(cfg: MDP2RLEnvCfg) -> bool:
    """Expose raw RGB frames for video while preserving the policy's observation keys.

    Returns:
        True if the wrapper must hide a newly added camera group from the policy.
        An existing camera_obs group remains visible to both the recorder and the policy.
    """
    from isaaclab.sensors import CameraCfg

    from isaaclab_arena.mdp2.embodiment_terms import camera_rgb

    if any("camera_obs" in task.observations for _, task in tasks_with_paths(cfg.task)):
        return False
    cameras = {}
    for name, sensor in vars(cfg.scene).items():
        if isinstance(sensor, CameraCfg) and "rgb" in sensor.data_types:
            cameras[name] = mdp2.Observation(camera_rgb, inputs={"image": mdp2.Entity(name).rgb})
    assert cameras, "Camera recording was requested but the Lab scene declares no RGB cameras."
    cfg.task = mdp2.compose(
        cfg.task,
        mdp2.TaskCfg(
            observations={
                "camera_obs": mdp2.ObservationGroup(terms=cameras, concatenate=False),
            }
        ),
    )
    return True


class MDP2EpisodeState:
    """Expose Lab's episode state to Arena policies, recorders and reports.

    Lab schedules the episodes and records their outcomes. Arena captures any extra
    metrics before the automatic reset and writes the result after step() returns.
    Only step-limited runs need local episode IDs because Lab allocates no budget.
    """

    def __init__(
        self,
        env: MDP2RLEnv,
        run: ArenaRunCfg,
        instruction: str | None,
        metrics: EpisodeRecorderManager | None,
        trajectories: MDP2Trajectories | None,
        log: TextIO,
    ):
        self.env = env
        self.job = run.name
        self.instruction = instruction
        self.metrics = metrics
        self.trajectories = trajectories
        self.log = log
        self.reset_env_ids = torch.empty(0, device=env.device, dtype=torch.long)
        self.progress = MDP2EpisodeProgress(env)
        self.terminal_metrics: dict[int, dict] = {}
        self.terminal_progress: dict[int, dict] = {}
        self.quantity_names = [op.name.split(".", 1)[1] for op in env.mdp.ops[mdp2.Phase.QUANTITIES] if op.record]
        # Lab stores recorded quantities alongside the episode identity and duration.
        # By the time Arena reads a row, a duplicate key has already replaced the original value.
        lab_fields = {"world", "episode", "length", "terminated", "truncated"}
        if env.cfg.episode_budget is not None:
            if env.state.episode_number is not None:
                lab_fields.add("episode_number")
            if env.state.revision is not None:
                lab_fields.add("revision")
        for name in self.quantity_names:
            assert name not in lab_fields, f"Recorded quantity '{name}' would replace a Lab episode field. Rename it."
        self.timeout_name = next(
            (
                f"{path}.{key}" if path else key
                for path, task in tasks_with_paths(env.cfg.task)
                for key, term in task.terminations.items()
                if isinstance(term, mdp2.TimeLimit)
            ),
            None,
        )
        self._budgeted = env.cfg.episode_budget is not None
        if self._budgeted:
            # TODO: Use public Lab accessors when available. These are live views of
            # Lab's buffers, including the decision to retire or restart a world.
            self.active_episode_mask = env._active
            self._restart_mask = env._resets.torch
            self._episode_indices = env._episode_index
        else:
            # Lab 3.1 has no episode records or per-world indices for step-limited runs.
            self.active_episode_mask = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
            self._step_limited_indices = [0] * env.num_envs
            self._step_records: list[dict] = []

    @property
    def completed_episode_count(self) -> int:
        """Number of episodes Lab has finished across all environments."""
        if self._budgeted:
            return self.env.episodes_completed
        return sum(self._step_limited_indices)

    def configure_episode_limit(self, num_episodes: int) -> None:
        """Check the requested limit against the budget Lab used to allocate its episode buffers."""
        assert self.env.cfg.episode_budget == num_episodes, "The rollout must use the configured Lab episode budget"

    def get_language_instruction(self) -> str | None:
        return self.instruction

    def get_episode_index(self, env_id: int) -> int:
        """Return the current episode index within this environment."""
        if self._budgeted:
            return int(self._episode_indices[env_id])
        return self._step_limited_indices[env_id]

    def recording_episode_index(self, env_id: int) -> int:
        """Identify the transition being recorded, including a clip that ends on its first frame."""
        # Lab increments the index at evaluation, before reset and video callbacks run.
        index = self.get_episode_index(env_id)
        return index - int(self.env.transition.done.torch[env_id]) if self._budgeted else index

    def reset(self) -> None:
        """Start recording after the rollout's initial reset. Lab handles later resets inside step()."""
        if self.metrics:
            self.metrics.reset()
        if self.trajectories:
            self.trajectories.start(self.active_episode_mask)

    def before_reset(self, lab: MDP2RLEnv) -> None:
        """Sample every step, then save final values only for environments about to reset."""
        if self.trajectories:
            self.trajectories.before_reset(lab)
        done = lab.transition.done.torch
        if self.progress.repeated_paths and not self.progress.use_lab_events:
            self.progress.record_occurrences(lab, self.active_episode_mask, done)
        if self.metrics:
            self.metrics.post_step()

        # A budgeted Lab run already stores terminal quantities and milestone timestamps on the GPU.
        if self._budgeted and not self.metrics and not self.progress.needs_terminal_values:
            return
        ended = done.nonzero().flatten()
        if not len(ended):
            return
        if self.metrics:
            for env_id in ended.tolist():
                self.terminal_metrics[env_id] = self.metrics.term_values(env_id, self.recording_episode_index(env_id))
            self.metrics.reset(ended)
        if self.progress.needs_terminal_values:
            for env_id in ended.tolist():
                self.terminal_progress[env_id] = self.progress.terminal_values(lab, env_id)
        if not self._budgeted:
            self._step_records = _step_limited_records(lab, ended, self.progress, self._step_limited_indices)

    def after_step(self) -> None:
        """Write each finished episode and tell the rollout which policy instances to reset."""
        ended = self.env.transition.done.torch.nonzero().flatten()
        if not len(ended):
            self.reset_env_ids = ended
            return
        if self._budgeted:
            # The final episode of a world still gets a result, but no new policy state.
            self.reset_env_ids = self._restart_mask.nonzero().flatten()
            # Lab appends one row per completed world in step order. Transfer only this step.
            rows = _rows({key: col[-len(ended) :] for key, col in self.env.episode_records().items()})
        else:
            self.reset_env_ids = ended
            rows, self._step_records = self._step_records, []
        assert len(rows) == len(ended), "Each completed environment must have one episode record"
        if self.progress.use_lab_events:
            self.progress.read_episode_events(self.env.episode_events(), rows)
        for raw in rows:
            env_id = int(raw["world"])
            episode = int(raw["episode"])
            raw.update(self.terminal_progress.pop(env_id, {}))
            row = self._report_row(raw, env_id, episode)
            if self.trajectories:
                self.trajectories.finish(env_id, episode, row["success"])
            self.log.write(json.dumps(row, allow_nan=False) + "\n")
            if not self._budgeted:
                self._step_limited_indices[env_id] += 1
        self.log.flush()
        if self.trajectories:
            self.trajectories.start(self.active_episode_mask, self.reset_env_ids)

    def _report_row(self, raw: dict, env_id: int, episode: int) -> dict:
        """Combine Lab's episode record with Arena metrics and task progress."""
        lab = self.env
        # A Lab task may terminate for several reasons. Without an explicit success term the outcome is unknown.
        success = raw.get("termination/success")
        row = dict(
            job_name=self.job,
            env_id=env_id,
            episode_in_env=episode,
            seed=lab.cfg.seed,
            success=None if success is None else bool(success),
            episode_length=int(raw["length"]),
            language_instruction=self.instruction,
            timestamp=datetime.datetime.now().isoformat(),
            terminated=bool(raw["terminated"]),
            truncated=bool(raw["truncated"]),
        )
        reasons = [
            key.removeprefix("termination/") for key, value in raw.items() if key.startswith("termination/") and value
        ]
        if self.timeout_name and raw["truncated"] and row["episode_length"] >= lab.max_episode_length:
            reasons.append(self.timeout_name)
        row["termination_reasons"] = reasons
        reserved = set(row) | {"progress"}
        for key in self.quantity_names:
            assert key not in reserved, f"Recorded quantity '{key}' would replace an Arena episode field"
            row[key] = raw[key] if math.isfinite(raw[key]) else None
        metrics = self.terminal_metrics.pop(env_id, {})
        collisions = (reserved | row.keys()) & metrics.keys()
        assert not collisions, f"Duplicate episode metrics: {collisions}"
        row.update(metrics)
        progress = self.progress.episode_result(raw, env_id, lab.step_dt)
        if progress is not None:
            row["progress"] = progress
        return row


class MDP2Evaluation(gym.Wrapper):
    """Expose Arena's episode state while delegating simulation to the wrapped Lab environment.

    The video recorder sees the final frame before Arena exports the episode.
    Only the policy sees observations with recording-only images removed.
    """

    def __init__(self, env: gym.Env, state: MDP2EpisodeState, resources: ExitStack, hide_recording_images: bool):
        from isaaclab_arena.environments.arena_world import ArenaWorld

        super().__init__(env)
        self.arena_episode_state = state
        self.arena_world = ArenaWorld(env.unwrapped.scene)
        self._resources = resources
        self._hide_recording_images = hide_recording_images

    def _policy_observations(self, observations: dict) -> dict:
        if self._hide_recording_images:
            return {key: value for key, value in observations.items() if key != "camera_obs"}
        return observations

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.arena_episode_state.reset()
        return self._policy_observations(obs), info

    def step(self, actions):
        obs, reward, terminated, truncated, info = self.env.step(actions)
        self.arena_episode_state.after_step()
        return self._policy_observations(obs), reward, terminated, truncated, info

    def close(self) -> None:
        self._resources.close()


def _step_limited_records(
    lab: MDP2RLEnv, ended: torch.Tensor, progress: MDP2EpisodeProgress, indices: list[int]
) -> list[dict]:
    """Read the same fields as episode_records() for runs without a fixed episode budget.

    Lab only allocates episode_records() when the number of episodes is known. Read the current
    step's completed environments before reset so memory stays bounded for long step-based runs.
    """
    columns = {
        "world": ended,
        "length": lab.episode_length_buf[ended],
        "terminated": lab.transition.terminated.torch[ended],
        "truncated": lab.transition.truncated.torch[ended],
    }
    for index, op in enumerate(lab.mdp.ops[mdp2.Phase.TERMINATIONS]):
        columns["termination/" + op.name.split(".", 1)[1]] = lab.transition.termination_terms.torch[ended, index]
    for op in lab.mdp.ops[mdp2.Phase.QUANTITIES]:
        if op.record:
            columns[op.name.split(".", 1)[1]] = lab.state.arrays[op.writes[0]].torch[ended]
    for path in progress.completed_paths:
        columns["progress/" + (path or "task")] = lab.state.arrays[mdp2.progress_field(path, "done_at")].torch[ended]
    if "" in progress.completed_paths:
        columns["progress/score"] = lab.state.arrays[mdp2.progress_field("", "score")].torch[ended]
    rows = _rows(columns)
    for row in rows:
        row["episode"] = indices[row["world"]]
    return rows


def _rows(columns: dict[str, torch.Tensor]) -> list[dict[str, Any]]:
    """Copy Lab's per-column tensors to one report row per completed episode."""
    return [
        dict(zip(columns, values, strict=True))
        for values in zip(*(col.tolist() for col in columns.values()), strict=True)
    ]


def _episode_metrics(builder: ArenaEnvBuilder | None, cfg: MDP2RLEnvCfg) -> object | None:
    """Configure Arena metrics that the Lab task does not already record as quantities."""
    if builder is None:
        return None
    from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderTermCfg
    from isaaclab_arena.utils.configclass import make_configclass

    task_terms = builder.arena_env.task.get_episode_recorder_terms()
    environment_terms = builder.arena_env.episode_recorder_terms
    recorded = {key for key, term in cfg.task.quantities.items() if term and term.record}
    duplicates = environment_terms.keys() & (task_terms.keys() | recorded)
    assert not duplicates, f"Duplicate episode metrics: {duplicates}"
    terms = {key: term for key, term in task_terms.items() if key not in recorded}
    terms.update(environment_terms)
    if not terms:
        return None
    fields = [(name, EpisodeRecorderTermCfg, term) for name, term in terms.items()]
    return make_configclass("EpisodeRecorderManagerCfg", fields)()


def build_evaluation_env(
    run: ArenaRunCfg,
    builder: ArenaEnvBuilder | None,
    results_path: Path,
    rebuild: int,
    video: VideoRecordingCfg,
    num_steps: int | None,
    num_episodes: int | None,
) -> MDP2Evaluation:
    """Prepare a standard MDP2 environment for Arena's shared policy rollout.

    Args:
        run: Experiment run with the environment and recording settings.
        builder: Arena builder for an Arena-authored scene, or None to load a Lab Gym registration.
        results_path: JSONL file for completed episodes. Trajectories go in the same directory.
        rebuild: Index used to distinguish datasets when the run rebuilds its scene.
        video: Camera and viewport recording options.
        num_steps: Control step limit for a step-based run, otherwise None.
        num_episodes: Total episode budget across all environments, otherwise None.

    Returns:
        The Gym wrapper to step and close. It owns the environment, recorders and results file.
    """
    from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderManager

    options = run.environment_builder
    assert not options.mimic, "Mimic data generation requires its manager-based environment."
    instruction = options.language_instruction
    if builder is None:
        gym_id, cfg = _load_lab_environment(run)
    else:
        gym_id, cfg, _ = builder.build_registered()
        assert isinstance(cfg, MDP2RLEnvCfg)
        # Recording stages and the episode budget belong to this run, not the registered Gym config.
        cfg = copy(cfg)
        if instruction is None:
            instruction = builder.arena_env.task.get_task_description()
    cfg.episode_budget = num_episodes
    hide_recording_images = video.record_camera_video and _add_recording_observations(cfg)
    # Ordinary observations can already show the next episode. Enable the extra render
    # pass for video and preserve any request for final observations from the task.
    cfg.compute_final_obs |= video.record_camera_video
    if video.record_viewport_video:
        add_viewport_visualizer(cfg)

    # Lab may exercise its step stages while verifying the CUDA graph at construction.
    # Connect the recorders only once gym.make() returns a live environment.
    stage_state = None

    def before_reset(lab):
        if stage_state is not None:
            stage_state.before_reset(lab)

    def record_pre_step(lab):
        if stage_state is not None:
            stage_state.trajectories.record_pre_step()

    def record_physics_step(lab):
        if stage_state is not None:
            stage_state.trajectories.record_post_physics_decimation_step()

    metric_cfg = _episode_metrics(builder, cfg)
    dataset = dataset_recorder_cfg(run, builder, results_path, rebuild)
    if dataset or num_episodes is None or metric_cfg or needs_progress_before_reset(cfg):
        # A step stage runs every control step, even when no environment resets.
        # Place it before RESET to read the state that ended each episode.
        cfg.step = list(cfg.step)
        cfg.step.insert(cfg.step.index(Step.RESET), Stage(before_reset, capturable=False))
    if dataset:
        cfg.env_name = run.environment.gym_id if builder is None else gym_id
        # Pair the command going into physics with the resulting scene state captured before reset.
        cfg.step.insert(cfg.step.index(Step.PHYSICS), Stage(record_pre_step, capturable=False))
        if requires_physics_step_recording(dataset):
            assert cfg.decimation == 1, (
                "MDP2 exposes physics recorder stages once per control step. This recorder requires every physics"
                " substep."
            )
            cfg.step.insert(cfg.step.index(Step.PHYSICS) + 1, Stage(record_physics_step, capturable=False))

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as resources:
        env = gym.make(gym_id, cfg=cfg)
        # Close the outermost successfully constructed wrapper, even if later setup fails.
        resources.callback(lambda: env.close())
        lab = env.unwrapped
        assert isinstance(lab, MDP2RLEnv), f"{gym_id} must instantiate a Lab MDP2RLEnv"
        log = resources.enter_context(results_path.open("w", encoding="utf-8"))
        trajectories = None
        if dataset:
            trajectories = MDP2Trajectories(dataset, lab)
            resources.callback(trajectories.close)
        metrics = EpisodeRecorderManager(metric_cfg, lab) if metric_cfg else None
        state = MDP2EpisodeState(lab, run, instruction, metrics, trajectories, log)
        # The wrapper owns the state. Stages on the Lab environment must not keep it alive after close.
        stage_state = weakref.proxy(state)
        camera_options = None
        if video.record_camera_video:
            cameras = lab.observations.get("camera_obs", {})
            assert isinstance(cameras, dict), "Camera observations must be named per camera"
            rgb = {name for name, frames in cameras.items() if frames.ndim == 4 and frames.shape[-1] == 3}
            assert rgb, "Camera video requires RGB observations in the camera_obs group"
            camera_options = dict(
                rgb_names=rgb,
                active_mask=state.active_episode_mask,
                episode_index=state.recording_episode_index,
                fps=round(1 / lab.step_dt),
            )
        env = wrap_env_for_video(env, video, num_steps, num_episodes, camera_options=camera_options)
        evaluation = MDP2Evaluation(env, state, resources.pop_all(), hide_recording_images)
        return evaluation
