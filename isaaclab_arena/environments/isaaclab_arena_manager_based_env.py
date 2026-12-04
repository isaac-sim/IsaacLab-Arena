# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLMimicEnv
from isaaclab.managers.recorder_manager import DatasetExportMode, RecorderManagerBaseCfg, RecorderTermCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab_arena.environments.arena_world import ArenaWorld
from isaaclab_arena.environments.idle_robot_hold import IdleRobotHold
from isaaclab_arena.progress_tracking.progress_tracker import ProgressTracker
from isaaclab_arena.recording.arena_recorder_manager import (
    ArenaRecorderManager,
    PostStepHookRecorderCfg,
    env_ids_to_tensor,
)
from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderManager
from isaaclab_arena.tasks.predicates.object_settling import ObjectInitialRestPoseRecorder
from isaaclab_arena.utils.physx_buffer_monitor import PhysxBufferMonitor
from isaaclab_arena.variations.variation_recorder import VariationRecorder

if TYPE_CHECKING:
    from isaaclab.envs.common import VecEnvObs, VecEnvStepReturn

    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import (
        IsaacArenaManagerBasedMimicEnvCfg,
        IsaacLabArenaManagerBasedRLEnvCfg,
    )
    from isaaclab_arena.variations.variation_replay_scheduler import VariationReplayScheduler


def _has_recorder_terms(recorder_cfg: RecorderManagerBaseCfg) -> bool:
    """Return whether a recorder configuration declares any recorder terms."""
    return any(isinstance(value, RecorderTermCfg) for value in vars(recorder_cfg).values())


class IsaacLabArenaManagerBasedRLEnv(ManagerBasedRLEnv):
    """Arena extension to ManagerBasedRLEnv that adds additional Arena-specific functionality."""

    cfg: IsaacLabArenaManagerBasedRLEnvCfg

    _idle_robot_hold: IdleRobotHold | None = None
    """Joint-level hold of idle environments' robots, installed with the action manager in load_managers."""

    _physx_buffer_monitor: PhysxBufferMonitor | None = None
    """Check of PhysX GPU buffer usage after construction and each step, or None without GPU PhysX."""

    def __init__(
        self,
        cfg: IsaacLabArenaManagerBasedRLEnvCfg,
        render_mode: str | None = None,
        variation_recorder: VariationRecorder | None = None,
        variation_replay_scheduler: VariationReplayScheduler | None = None,
        **kwargs,
    ):
        from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import apply_arena_global_settings

        apply_arena_global_settings()
        self._arena_world: ArenaWorld | None = None
        self._progress_tracker: ProgressTracker | None = None
        self._task_progress_step = -1
        self._object_initial_rest_pose_recorder = ObjectInitialRestPoseRecorder(
            num_envs=cfg.scene.num_envs, device=cfg.sim.device
        )
        self._variation_recorder = variation_recorder
        self._variation_replay_scheduler = variation_replay_scheduler
        if variation_replay_scheduler is not None:
            variation_replay_scheduler.reset()
        if variation_recorder is not None:
            # Bind so run-time variation draws can be attributed to the current episode index.
            variation_recorder.bind_env(self)
        self._episode_indices: dict[int, int] = {}
        self._episode_limit: int | None = None
        self._started_episode_count = 0
        self._completed_episode_count = 0
        self._active_episode_mask = torch.zeros(cfg.scene.num_envs, dtype=torch.bool, device=cfg.sim.device)
        self._reset_env_ids = torch.empty(0, dtype=torch.long, device=cfg.sim.device)
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)

    def _init_sim(self) -> None:
        """Complete Isaac Lab's environment initialization, then check PhysX GPU buffer usage.

        Initialization already steps the simulation, so a buffer can overflow during setup. Isaac Lab releases
        the simulation context when this method raises.
        """
        super()._init_sim()
        # PhysX has fixed-size buffers only on the GPU.
        if isinstance(self.cfg.sim.physics, PhysxCfg) and "cuda" in self.device:
            self._physx_buffer_monitor = PhysxBufferMonitor(self.cfg.sim.physics, self.cfg.sim.physics_prim_path)
            self._physx_buffer_monitor.check()

    @property
    def arena_world(self) -> ArenaWorld:
        """The environment's live Arena scene queries and cached geometry."""
        assert self._arena_world is not None, "ArenaWorld is unavailable before managers are loaded."
        return self._arena_world

    @property
    def progress_tracker(self) -> ProgressTracker | None:
        """The environment's task progress tracker, or None when no task progress is configured."""
        return self._progress_tracker

    @property
    def variation_recorder(self) -> VariationRecorder | None:
        """The recorder of variation samples, or ``None`` if the env was not built with one."""
        return self._variation_recorder

    @property
    def variation_replay_scheduler(self) -> VariationReplayScheduler | None:
        """The active variation replay scheduler, or ``None``."""
        return self._variation_replay_scheduler

    @property
    def object_initial_rest_pose_recorder(self) -> ObjectInitialRestPoseRecorder:
        """The recorder of each object's first resting position in the current episode."""
        return self._object_initial_rest_pose_recorder

    @property
    def episode_recorder(self) -> EpisodeRecorderManager:
        """The per-episode recorder."""
        return self.episode_recorder_manager

    @property
    def active_episode_mask(self) -> torch.Tensor:
        """Environments currently assigned an episode, including any replacement started this step.

        The other environments are idle: they keep stepping until the rollout ends, their actions are
        discarded and their robots are held where they were when they went idle, so a policy can skip
        inference for them.
        """
        return self._active_episode_mask

    @property
    def completed_episode_count(self) -> int:
        """Number of episodes finalized by this environment."""
        return self._completed_episode_count

    @property
    def reset_env_ids(self) -> torch.Tensor:
        """Environments that started an episode during the latest step or explicit reset."""
        return self._reset_env_ids

    def load_managers(self) -> None:
        assert self._arena_world is None, "ArenaWorld is already initialized."
        self._arena_world = ArenaWorld(self.scene)
        # Isaac Lab hardcodes RecorderManager. Defer its configuration so only the Arena
        # recorder opens a dataset. Remove this workaround when upstream provides a factory.
        recorder_cfg = self.cfg.recorders
        self.cfg.recorders = None
        try:
            super().load_managers()
        finally:
            self.cfg.recorders = recorder_cfg
        if self.cfg.task_progress is not None:
            progress_cfg = self.cfg.task_progress
            self._progress_tracker = ProgressTracker(
                progress_cfg.success_criteria,
                num_envs=self.num_envs,
                device=self.device,
                env=self,
                subtasks_are_sequential=progress_cfg.subtasks_are_sequential,
                desired_subtask_success_state=progress_cfg.desired_subtask_success_state,
                tracked_events=progress_cfg.tracked_events,
            )
            self._task_progress_step = self.common_step_counter
        self.episode_recorder_manager = EpisodeRecorderManager(self.cfg.episode_recorders, self)
        # Isaac Lab calls record_post_step only while a recorder term is active, so add a term that records
        # nothing. Class-based episode recorder terms always need it. Task progress needs it only when the success
        # term does not advance progress every step, as in Isaac Lab's replay_demos.py, which disables all
        # terminations. While this term is the only active one, Isaac Lab computes the observations a second time
        # every step.
        # TODO(cvolk, 2026-11-18): Remove this block with PostStepHookRecorder once Arena's Isaac Lab includes
        # https://github.com/isaac-sim/IsaacLab/pull/8822, which is on Isaac Lab main but not on the release/3.0.0
        # branch Arena pins. Covered by test_post_step_hook_recorder_is_still_needed in
        # test_arena_recorder_manager.py, which fails once that is the case and lists what to remove.
        if self.cfg.task_progress is not None or self.episode_recorder_manager.has_post_step_terms:
            if not recorder_cfg or isinstance(recorder_cfg, dict):
                recorder_terms = recorder_cfg or {}
                recorder_cfg = RecorderManagerBaseCfg(dataset_export_mode=DatasetExportMode.EXPORT_NONE)
                # Lab requires RecorderManagerBaseCfg whenever any recorder term is active.
                for term_name, term_cfg in recorder_terms.items():
                    setattr(recorder_cfg, term_name, term_cfg)
            elif not _has_recorder_terms(recorder_cfg):
                # PostStepHookRecorder records nothing, so on its own it must not create an empty dataset file.
                recorder_cfg.dataset_export_mode = DatasetExportMode.EXPORT_NONE
            recorder_cfg.post_step_hook = PostStepHookRecorderCfg()
            self.cfg.recorders = recorder_cfg
        self.recorder_manager = ArenaRecorderManager(recorder_cfg, self)
        # Idle environments (see active_episode_mask) are held at the joint level after every substep's
        # actions, so their discarded actions never move the robot. Lab's step loop calls apply_action on
        # the manager instance, which is the only hook between the action terms and write_data_to_sim.
        # Lab's load_managers creates the action manager; tests that stub it out have no robot to hold.
        if hasattr(self, "action_manager"):
            self._idle_robot_hold = IdleRobotHold(self.scene, self.action_manager, self.num_envs, self.device)
            apply_action = self.action_manager.apply_action

            def apply_action_and_hold_idle_robots() -> None:
                apply_action()
                self._idle_robot_hold.apply()

            self.action_manager.apply_action = apply_action_and_hold_idle_robots

    def _update_idle_robot_hold(self) -> None:
        if self._idle_robot_hold is not None:
            self._idle_robot_hold.update(self._active_episode_mask)

    def update_task_progress(self) -> None:
        """Advance task progress at most once per control step and publish it in ``extras["progress_tracking"]``."""
        if self._progress_tracker is not None and self._task_progress_step != self.common_step_counter:
            self._progress_tracker.step(self, step_index=self.episode_length_buf)
            self._task_progress_step = self.common_step_counter
            self.extras["progress_tracking"] = self._progress_tracker.get_progress_snapshot()

    def get_language_instruction(self) -> str | None:
        """Return the language instruction that is passed to the policy."""
        return self.cfg.task_description

    def get_episode_index(self, env_id: int) -> int:
        """Return the current episode index, retaining the last index when an environment becomes inactive."""
        return self._episode_indices.get(env_id, 0)

    def configure_episode_limit(self, num_episodes: int) -> None:
        """Set the total number of episodes to start and finish, before the initial reset.

        Args:
            num_episodes: Positive episode budget shared by all environments.
        """
        assert self._started_episode_count == 0, "Configure the episode limit before the initial reset."
        assert num_episodes > 0, "The episode limit must be positive."
        self._episode_limit = num_episodes

    def reset(
        self,
        env_ids: torch.Tensor | slice | None = slice(None),
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[VecEnvObs, dict]:
        """Initialize episodes, allowing subsequent explicit resets only without an episode limit."""
        assert (
            self._episode_limit is None or self._started_episode_count == 0
        ), "Episode-limited rollouts use one initial reset and automatic replacements during step()."
        self._reset_env_ids = self._reset_env_ids[:0]
        return super().reset(seed=seed, env_ids=env_ids, options=options)

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        """Step all environments and report completions only for assigned episodes."""
        active_before_step = self._active_episode_mask.clone()
        self._reset_env_ids = self._reset_env_ids[:0]
        num_rerenders_on_reset = self.cfg.num_rerenders_on_reset
        # Avoid reset renders triggered by idle environments once all episodes have been assigned.
        if self._episode_limit is not None and self._started_episode_count >= self._episode_limit:
            self.cfg.num_rerenders_on_reset = 0
        try:
            observations, rewards, terminated, truncated, extras = super().step(action)
        finally:
            self.cfg.num_rerenders_on_reset = num_rerenders_on_reset
        if self._physx_buffer_monitor is not None:
            self._physx_buffer_monitor.check()
        # Report an episode's completion even if its environment became inactive during this step.
        return observations, rewards, terminated & active_before_step, truncated & active_before_step, extras

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor | slice) -> None:
        requested_env_ids = env_ids_to_tensor(env_ids, self.num_envs, self.device)
        requested_env_ids = requested_env_ids.sort().values
        finishing_env_ids = requested_env_ids[self._active_episode_mask[requested_env_ids]]
        if len(finishing_env_ids) > 0:
            # Record the JSONL result with the finishing episode's index
            # before starting any replacements.
            self.episode_recorder_manager.record_pre_reset(finishing_env_ids)
            # Release variation samples for the finishing episode to avoid keeping them in memory until the full run completes.
            if self._variation_recorder is not None:
                for env_id in finishing_env_ids.tolist():
                    self._variation_recorder.release_episode(env_id, self.get_episode_index(env_id))
            if self._variation_replay_scheduler is not None:
                self._variation_replay_scheduler.complete_episodes(finishing_env_ids.tolist())
            self._completed_episode_count += len(finishing_env_ids)
            self._active_episode_mask[finishing_env_ids] = False

        episode_start_env_ids = requested_env_ids
        if self._episode_limit is not None:
            if self._started_episode_count > 0:
                episode_start_env_ids = finishing_env_ids
            remaining_episode_starts = self._episode_limit - self._started_episode_count
            episode_start_env_ids = episode_start_env_ids[:remaining_episode_starts]
        if len(episode_start_env_ids) == 0:
            self._update_idle_robot_hold()
            return

        # Reset-mode variation draws must refer to the episode being started.
        for env_id in episode_start_env_ids.tolist():
            self._episode_indices[env_id] = self._episode_indices.get(env_id, -1) + 1
        if self._variation_replay_scheduler is not None:
            self._variation_replay_scheduler.assign_new_episodes(episode_start_env_ids.tolist())
        self._started_episode_count += len(episode_start_env_ids)
        self._active_episode_mask[episode_start_env_ids] = True
        self._reset_env_ids = torch.cat((self._reset_env_ids, episode_start_env_ids))
        # TODO(qianl, 2026-10-20): Adapt Arena reset terms to Lab's slice-preserving reset optimization.
        # See https://github.com/isaac-sim/IsaacLab/pull/8030.
        super()._reset_idx(episode_start_env_ids)
        # Keep the global step marker: queries after a partial reset must not advance
        # the surviving episodes a second time during the same control step.
        if self._progress_tracker is not None:
            self._progress_tracker.reset(episode_start_env_ids)
        self.episode_recorder_manager.reset(episode_start_env_ids)
        self._object_initial_rest_pose_recorder.reset(episode_start_env_ids)
        self._update_idle_robot_hold()


class IsaacLabArenaManagerBasedRLMimicEnv(IsaacLabArenaManagerBasedRLEnv, ManagerBasedRLMimicEnv):
    """Arena environment with the Isaac Lab Mimic interface."""

    cfg: IsaacArenaManagerBasedMimicEnvCfg
