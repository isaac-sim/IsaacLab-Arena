# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Connect Lab's automatic resets to Arena's policy and optional recorders."""

from __future__ import annotations

import gymnasium as gym
import weakref
from contextlib import ExitStack
from functools import cached_property
from typing import TYPE_CHECKING

from isaaclab_arena.evaluation.episode_state import MDP2EpisodeState

if TYPE_CHECKING:
    from pathlib import Path

    from isaaclab.managers import RecorderManagerBaseCfg
    from isaaclab_experimental.envs import MDP2RLEnv, MDP2RLEnvCfg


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
        """Build the scene view only for policies that query object or robot poses."""
        from isaaclab_arena.environments.arena_world import ArenaWorld

        return ArenaWorld(self.unwrapped.scene)

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        if self.trajectories:
            self.trajectories.start(self.arena_episode_state.active_episode_mask)
        return result

    def before_reset(self, lab: MDP2RLEnv) -> None:
        """Sample the final state before Lab overwrites it with the next episode."""
        if self.trajectories:
            self.trajectories.before_reset(lab)
        if not self.arena_episode_state.step_results:
            self.recorder.before_reset()

    def step(self, actions):
        result = self.env.step(actions)
        state = self.arena_episode_state
        count = state.finish_step()
        rows = self.recorder.finish_step(count)
        if rows and self.trajectories:
            self.trajectories.finish(rows, state.active_episode_mask, state.reset_env_ids)
        return result

    def close(self) -> None:
        try:
            if self.trajectories:
                self.trajectories.close()
        finally:
            self.env.close()


def _add_recording_stage(cfg: MDP2RLEnvCfg, dataset: RecorderManagerBaseCfg | None):
    """Register only the callbacks needed by this run. Lab may test them before gym.make() returns."""
    from isaaclab_experimental.envs import Stage, Step

    from isaaclab_arena.recording.mdp2_episode_progress import needs_progress_before_reset

    evaluation = None

    def bind(wrapper):
        nonlocal evaluation
        # The environment owns its stages. A strong reference back to its wrapper would keep it alive.
        evaluation = weakref.proxy(wrapper)

    def before_reset(lab):
        if evaluation is not None:
            evaluation.before_reset(lab)

    # TODO(peterd, 2026-12-21): Drop the fallback once Arena pins IsaacLab#9821.
    if hasattr(cfg, "record_step_results"):
        cfg.record_step_results = True
        needs_snapshot = False
    else:
        needs_snapshot = cfg.episode_budget is None or needs_progress_before_reset(cfg)
    if dataset or needs_snapshot:
        cfg.step = list(cfg.step)
        cfg.step.insert(cfg.step.index(Step.RESET), Stage(before_reset, capturable=False))
    return bind


def make_mdp2_evaluation(
    gym_id: str,
    cfg: MDP2RLEnvCfg,
    *,
    job_name: str,
    instruction: str | None,
    results_path: Path,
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
        dataset: Optional HDF5 recorder configuration.
        hide_camera_obs: Keep cameras added for video recording out of the policy's observations.
    """
    from isaaclab_experimental.envs import MDP2RLEnv

    from isaaclab_arena.recording.mdp2_episode_recorder import MDP2EpisodeRecorder
    from isaaclab_arena.recording.mdp2_trajectories import MDP2Trajectories

    bind = _add_recording_stage(cfg, dataset)
    with ExitStack() as cleanup:
        env = gym.make(gym_id, cfg=cfg)
        cleanup.callback(env.close)
        lab = env.unwrapped
        assert isinstance(lab, MDP2RLEnv), f"{gym_id} must instantiate a Lab MDP2RLEnv"
        state = MDP2EpisodeState(lab, instruction)
        recorder = MDP2EpisodeRecorder(lab, state, job_name, results_path)
        trajectories = MDP2Trajectories(dataset, lab) if dataset else None
        if trajectories:
            cleanup.callback(trajectories.close)
        evaluation = MDP2Evaluation(env, state, recorder, trajectories, hide_camera_obs)
        bind(evaluation)
        cleanup.pop_all()
        return evaluation
