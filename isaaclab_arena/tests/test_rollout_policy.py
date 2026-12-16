# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import io
import torch
from types import SimpleNamespace

import pytest

from isaaclab_arena.evaluation import rollout


class _RolloutEnvironment:
    """Return scheduled completion events without simulating episode scheduling."""

    def __init__(self, step_results):
        self.step_results = iter(step_results)
        self.configured_episode_limits = []
        self.reset_called = False
        self.steps_completed = 0
        self.completed_episode_count = 0
        self.reset_env_ids = torch.empty(0, dtype=torch.long)

    def configure_episode_limit(self, num_episodes):
        assert not self.reset_called
        self.configured_episode_limits.append(num_episodes)

    def reset(self):
        self.reset_called = True
        return {"step": 0}, {}

    def get_language_instruction(self):
        return "Complete the task."

    def step(self, actions):
        completed_count, reset_env_ids, terminated_env_ids, truncated_env_ids = next(self.step_results)
        self.steps_completed += 1
        self.completed_episode_count = completed_count
        self.reset_env_ids = torch.tensor(reset_env_ids, dtype=torch.long)
        terminated = torch.zeros(3, dtype=torch.bool)
        truncated = torch.zeros(3, dtype=torch.bool)
        terminated[terminated_env_ids] = True
        truncated[truncated_env_ids] = True
        return {"step": self.steps_completed}, None, terminated, truncated, {}


class _Policy:
    def __init__(self):
        self.reset_calls = []
        self.observed_steps = []

    def reset(self, env_ids=None):
        self.reset_calls.append(None if env_ids is None else env_ids.tolist())

    def set_task_description(self, task_description):
        self.task_description = task_description

    def get_action(self, env, observation):
        self.observed_steps.append(observation["step"])
        return torch.zeros(3, 1)


def _wrap_environment(environment, env_type):
    wrapper = SimpleNamespace(unwrapped=environment, reset=environment.reset, step=environment.step)
    if env_type == "mdp2":
        # A standard Lab environment doesn't have Arena's counters or instruction.
        wrapper.unwrapped = object()
        wrapper.arena_episode_state = environment
    return wrapper


def _capture_progress(monkeypatch, total):
    progress_bar = rollout.tqdm.tqdm(total=total, file=io.StringIO())
    monkeypatch.setattr(rollout.tqdm, "tqdm", lambda **kwargs: progress_bar)
    return progress_bar


@pytest.mark.parametrize("env_type", ["manager_based", "mdp2"])
def test_episode_rollout_waits_for_every_completion_and_resets_only_replacements(monkeypatch, env_type):
    environment = _RolloutEnvironment([
        (2, [0], [0, 1], []),
        (2, [], [], []),
        (3, [], [0], []),
        (4, [], [], [2]),
    ])
    policy = _Policy()
    progress_bar = _capture_progress(monkeypatch, total=4)

    rollout.rollout_policy(_wrap_environment(environment, env_type), policy, num_steps=None, num_episodes=4)

    assert environment.configured_episode_limits == [4]
    assert environment.steps_completed == 4
    assert policy.reset_calls == [None, [0]]
    assert policy.observed_steps == [0, 1, 2, 3]
    assert policy.task_description == "Complete the task."
    assert progress_bar.n == 4


@pytest.mark.parametrize("env_type", ["manager_based", "mdp2"])
def test_step_rollout_keeps_its_step_limit_and_resets_actual_reset_environments(monkeypatch, env_type):
    environment = _RolloutEnvironment([
        (1, [1], [1], []),
        (1, [], [], []),
    ])
    policy = _Policy()
    progress_bar = _capture_progress(monkeypatch, total=2)

    rollout.rollout_policy(_wrap_environment(environment, env_type), policy, num_steps=2, num_episodes=None)

    assert environment.configured_episode_limits == []
    assert environment.steps_completed == 2
    assert policy.reset_calls == [None, [1]]
    assert policy.observed_steps == [0, 1]
    assert progress_bar.n == 2
