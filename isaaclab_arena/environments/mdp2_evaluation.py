# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Connect Lab's automatic resets to Arena's policy and optional recorders."""

from __future__ import annotations

import gymnasium as gym
import torch
import weakref
from contextlib import ExitStack
from functools import cached_property
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from isaaclab.managers import RecorderManagerBaseCfg
    from isaaclab_experimental.envs import MDP2RLEnv, MDP2RLEnvCfg


class MDP2EpisodeState:
    """Read Lab's episode counters and restart decisions through Arena's EpisodeState interface."""

    def __init__(self, env: MDP2RLEnv, instruction: str | None):
        self.env = env
        self.instruction = instruction
        self.reset_env_ids = torch.empty(0, device=env.device, dtype=torch.long)
        self.budgeted = env.cfg.episode_budget is not None
        if self.budgeted:
            # TODO(peterd, 2026-12-18): Use Lab's public episode accessors when available (IsaacLab#9821).
            self.active_episode_mask = env._active
            self._restart_mask = env._resets.torch
            self._episode_indices = env._episode_index
        else:
            # Without an episode limit, Lab resets every finished environment and keeps no episode IDs.
            self.active_episode_mask = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
            self._episode_indices = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    def finish_step(self) -> int:
        """Return the number of episodes that ended and mark which environments need a policy reset."""
        ended = self.env.transition.done.torch.nonzero().flatten()
        self.reset_env_ids = ended
        if len(ended):
            if self.budgeted:
                self.reset_env_ids = self._restart_mask.nonzero().flatten()
            else:
                self._episode_indices[ended] += 1
        return len(ended)

    @property
    def completed_episode_count(self) -> int:
        return self.env.episodes_completed if self.budgeted else int(self._episode_indices.sum())

    def configure_episode_limit(self, num_episodes: int) -> None:
        assert self.env.cfg.episode_budget == num_episodes, "The rollout must use the configured Lab episode budget"

    def get_language_instruction(self) -> str | None:
        return self.instruction

    def get_episode_index(self, env_id: int) -> int:
        return int(self._episode_indices[env_id])

    def episode_before_reset(self, env_id: int) -> int:
        """Return the outgoing episode's index. With an episode budget, Lab has already advanced it."""
        return self.get_episode_index(env_id) - int(self.budgeted)

    def recording_episode_index(self, env_id: int) -> int:
        """Identify the outgoing frame after step(), even if the episode only lasted one step."""
        return self.get_episode_index(env_id) - int(self.env.transition.done.torch[env_id])


class MDP2Evaluation(gym.Wrapper):
    """Coordinate terminal snapshots, episode results and trajectory exports around Lab's step."""

    def __init__(self, env: gym.Env, state: MDP2EpisodeState, recorder, trajectories, hide_camera_obs: bool):
        super().__init__(env)
        self.arena_episode_state = state
        self.recorder = recorder
        self.trajectories = trajectories
        self.hide_camera_obs = hide_camera_obs

    @cached_property
    def arena_world(self):
        """Create a scene view only when a policy or recorder requests one."""
        from isaaclab_arena.environments.arena_world import ArenaWorld

        return ArenaWorld(self.unwrapped.scene)

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        if self.recorder.metrics:
            self.recorder.metrics.reset()
        if self.trajectories:
            self.trajectories.start(self.arena_episode_state.active_episode_mask)
        return result

    def before_reset(self, lab: MDP2RLEnv) -> None:
        """Sample the final state before Lab overwrites it with the next episode."""
        if self.trajectories:
            self.trajectories.before_reset(lab)
        self.recorder.before_reset()

    def step(self, actions):
        result = self.env.step(actions)
        state = self.arena_episode_state
        count = state.finish_step()
        if count:
            rows = self.recorder.write_completed(count)
            if self.trajectories:
                for row in rows:
                    self.trajectories.finish(row["env_id"], row["episode_in_env"], row["success"])
                self.trajectories.start(state.active_episode_mask, state.reset_env_ids)
        return result

    def close(self) -> None:
        try:
            if self.trajectories:
                self.trajectories.close()
        finally:
            self.env.close()


def _add_recording_stages(cfg: MDP2RLEnvCfg, dataset: RecorderManagerBaseCfg | None, metrics: object | None):
    """Register only the callbacks needed by this run. Lab may test them before gym.make() returns."""
    from isaaclab_experimental.envs import Stage, Step

    from isaaclab_arena.recording.mdp2_episode_progress import needs_progress_before_reset
    from isaaclab_arena.recording.mdp2_trajectories import requires_physics_step_recording

    evaluation = None

    def bind(wrapper):
        nonlocal evaluation
        # The environment owns its stages. A strong reference back to its wrapper would keep it alive.
        evaluation = weakref.proxy(wrapper)

    def before_reset(lab):
        if evaluation is not None:
            evaluation.before_reset(lab)

    def record_pre_step(lab):
        if evaluation is not None:
            evaluation.trajectories.record_pre_step()

    def record_physics_step(lab):
        if evaluation is not None:
            evaluation.trajectories.record_post_physics_decimation_step()

    if dataset or cfg.episode_budget is None or metrics or needs_progress_before_reset(cfg):
        cfg.step = list(cfg.step)
        cfg.step.insert(cfg.step.index(Step.RESET), Stage(before_reset, capturable=False))
    if dataset:
        cfg.step.insert(cfg.step.index(Step.PHYSICS), Stage(record_pre_step, capturable=False))
        if requires_physics_step_recording(dataset):
            assert cfg.decimation == 1, "This recorder needs a callback for every physics substep."
            cfg.step.insert(cfg.step.index(Step.PHYSICS) + 1, Stage(record_physics_step, capturable=False))
    return bind


def make_mdp2_evaluation(
    gym_id: str,
    cfg: MDP2RLEnvCfg,
    *,
    job_name: str,
    instruction: str | None,
    results_path: Path,
    metric_cfg: object | None,
    dataset: RecorderManagerBaseCfg | None,
    hide_camera_obs: bool,
) -> MDP2Evaluation:
    """Wrap a Lab MDP2 environment for policy evaluation.

    Lab builds the step sequence during construction, so we add recording stages to
    ``cfg`` first and connect the recorders once Lab has allocated its buffers.

    Args:
        gym_id: Registered Gymnasium environment ID.
        cfg: Lab configuration for this run, updated in place.
        job_name: Run name stored in each episode record.
        instruction: Optional task description for the policy.
        results_path: JSONL file for completed episodes.
        metric_cfg: Optional Arena metrics to sample before reset.
        dataset: Optional HDF5 recorder configuration.
        hide_camera_obs: Keep cameras added for video recording out of the policy's observations.
    """
    from isaaclab_experimental.envs import MDP2RLEnv

    from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderManager
    from isaaclab_arena.recording.mdp2_episode_recorder import MDP2EpisodeRecorder
    from isaaclab_arena.recording.mdp2_trajectories import MDP2Trajectories

    bind = _add_recording_stages(cfg, dataset, metric_cfg)
    with ExitStack() as cleanup:
        env = gym.make(gym_id, cfg=cfg)
        cleanup.callback(env.close)
        lab = env.unwrapped
        assert isinstance(lab, MDP2RLEnv), f"{gym_id} must instantiate a Lab MDP2RLEnv"
        state = MDP2EpisodeState(lab, instruction)
        metrics = EpisodeRecorderManager(metric_cfg, lab) if metric_cfg else None
        recorder = MDP2EpisodeRecorder(lab, state, job_name, results_path, metrics)
        trajectories = MDP2Trajectories(dataset, lab) if dataset else None
        if trajectories:
            cleanup.callback(trajectories.close)
        evaluation = MDP2Evaluation(env, state, recorder, trajectories, hide_camera_obs)
        bind(evaluation)
        cleanup.pop_all()
        return evaluation
