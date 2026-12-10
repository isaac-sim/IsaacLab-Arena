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
    from isaaclab_arena.evaluation.event_checkpoints import EventCheckpointHandler
    from isaaclab_arena.policy.policy_base import PolicyBase


def rollout_policy(
    env,
    policy: PolicyBase,
    num_steps: int | None,
    num_episodes: int | None,
    checkpoint_handler: EventCheckpointHandler | None = None,
) -> None:
    import torch

    assert num_steps is not None or num_episodes is not None, "Either num_steps or num_episodes must be provided"
    assert num_steps is None or num_episodes is None, "Only one of num_steps or num_episodes must be provided"

    pbar = None
    try:
        # Check if the run is resuming from a checkpoint recorded after an event occurred.
        resuming = checkpoint_handler is not None and checkpoint_handler.loaded_checkpoint is not None
        if resuming:
            assert num_episodes in (None, 1), "Continue a single source episode with num_episodes=1 or num_steps."
            env.unwrapped.configure_episode_limit(1)
        elif num_episodes is not None:
            env.unwrapped.configure_episode_limit(num_episodes)
        obs, _ = env.reset()
        # If restoring from a checkpoint, use the handler to restore the environment and Arena states.
        if checkpoint_handler is not None:
            checkpoint_handler.attach(env.unwrapped)
            if resuming:
                obs = checkpoint_handler.restore(env.unwrapped)
        policy.reset()
        policy.set_task_description(env.unwrapped.get_language_instruction())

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

                reset_env_ids = env.unwrapped.reset_env_ids
                if reset_env_ids.numel() > 0:
                    print(f"Resetting policy state for env_ids: {reset_env_ids}")
                    policy.reset(env_ids=reset_env_ids)

                if num_episodes is not None:
                    completed_episode_count = env.unwrapped.completed_episode_count
                    pbar.update(completed_episode_count - pbar.n)
                    if completed_episode_count == num_episodes:
                        break
                # Break if number of steps is reached
                num_steps_completed += 1
                if num_steps is not None:
                    pbar.update(1)
                    if num_steps_completed >= num_steps or (resuming and env.unwrapped.completed_episode_count):
                        break

        pbar.close()

    except Exception as e:
        if pbar is not None:
            pbar.close()
        raise RuntimeError(f"Error rolling out policy: {e}") from e
    finally:
        if checkpoint_handler is not None:
            checkpoint_handler.detach(env.unwrapped)
