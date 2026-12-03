# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for finding envs that finished their last episode."""

import torch
import types

from isaaclab_arena.policy.idle_envs import idle_env_ids


def test_idle_env_ids_are_the_envs_outside_the_active_episode_mask():
    env = types.SimpleNamespace(unwrapped=types.SimpleNamespace(active_episode_mask=torch.tensor([True, False, True])))
    assert idle_env_ids(env) == [1]
    env.unwrapped.active_episode_mask[:] = True
    assert idle_env_ids(env) == []
