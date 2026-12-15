# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Roll out a policy in an Arena environment for an evaluation run."""

from __future__ import annotations

import tqdm
from typing import TYPE_CHECKING

from isaaclab_arena.utils.timer import Timer

if TYPE_CHECKING:
    from isaaclab_arena.policy.policy_base import PolicyBase


def rollout_policy(
    env,
    policy: PolicyBase,
    num_steps: int | None,
    num_episodes: int | None,
) -> None:
    """Step the policy until the run reaches its step limit or total episode budget.

    Parallel environments finish independently. Reset the policy only for environments
    starting a new episode so the others keep their action history.
    """
    import torch

    assert num_steps is not None or num_episodes is not None, "Either num_steps or num_episodes must be provided"
    assert num_steps is None or num_episodes is None, "Only one of num_steps or num_episodes must be provided"

    # The manager-based env owns its episode state. For Lab MDP2 the evaluation wrapper owns it.
    episode_state = getattr(env, "arena_episode_state", env.unwrapped)
    pbar = None
    try:
        if num_episodes is not None:
            episode_state.configure_episode_limit(num_episodes)
        obs, _ = env.reset()
        policy.reset()
        policy.set_task_description(episode_state.get_language_instruction())

        # Setup progress bar based on num_steps or num_episodes
        if num_steps is not None:
            pbar = tqdm.tqdm(total=num_steps, desc="Steps", unit="step")
        else:
            pbar = tqdm.tqdm(total=num_episodes, desc="Episodes", unit="episode")

        num_steps_completed = 0

        while True:
            with torch.inference_mode(), Timer("step"):
                with Timer("policy_inference"):
                    actions = policy.get_action(env, obs)
                with Timer("env_step"):
                    obs, _, _, _, _ = env.step(actions)

                reset_env_ids = episode_state.reset_env_ids
                if reset_env_ids.numel() > 0:
                    print(f"Resetting policy state for env_ids: {reset_env_ids}")
                    policy.reset(env_ids=reset_env_ids)

                if num_episodes is not None:
                    completed_episode_count = episode_state.completed_episode_count
                    pbar.update(completed_episode_count - pbar.n)
                    if completed_episode_count == num_episodes:
                        break
                # Break if number of steps is reached
                num_steps_completed += 1
                if num_steps is not None:
                    pbar.update(1)
                    if num_steps_completed >= num_steps:
                        break

        pbar.close()

    except Exception as e:
        if pbar is not None:
            pbar.close()
        raise RuntimeError(f"Error rolling out policy: {e}")
