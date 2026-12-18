# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests that the Arena env holds the robots of idle environments at the joint level."""

import torch

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

NUM_ENVS = 2
HEADLESS = True
ARM_JOINTS = slice(0, 7)


def _make_droid_env(embodiment: str):
    from isaaclab_arena.assets.registries import EnvironmentRegistry
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena_environments.pick_and_place_maple_table_environment import PickAndPlaceMapleTableEnvironmentCfg

    environment_cfg = PickAndPlaceMapleTableEnvironmentCfg(embodiment=embodiment)
    arena_environment = EnvironmentRegistry().get_factory_type_for_cfg(environment_cfg)().build(environment_cfg)
    return ArenaEnvBuilder(arena_environment, ArenaEnvBuilderCfg(num_envs=NUM_ENVS)).make_registered()


def _test_idle_env_holds_while_the_active_env_follows_the_action(simulation_app, embodiment: str):
    """With one episode for two envs, env 1 never gets one: its arm stays put while env 0 follows the action.

    The absolute terms get a zero action, the base origin for the IK term and the joint offsets for the joint
    position term, far from the arm's reset pose either way; the relative term gets a constant delta.
    """
    env = _make_droid_env(embodiment)
    try:
        env.unwrapped.configure_episode_limit(1)
        env.reset()
        assert env.unwrapped.active_episode_mask.tolist() == [True, False]
        robot = env.unwrapped.scene["robot"]
        joint_pos_before = robot.data.joint_pos.torch.clone()

        action_value = 0.1 if embodiment == "droid_rel_joint_pos" else 0.0
        action = torch.full(
            (NUM_ENVS, env.unwrapped.action_manager.total_action_dim), action_value, device=env.unwrapped.device
        )
        for _ in range(10):
            env.step(action)

        joint_pos_after = robot.data.joint_pos.torch
        torch.testing.assert_close(robot.data.joint_pos_target.torch[1], joint_pos_before[1])
        # The passive gripper linkage settles under constraint forces even when the driven joints hold still.
        driven_ids = [*range(7), robot.data.joint_names.index("finger_joint")]
        idle_drift = (joint_pos_after[1, driven_ids] - joint_pos_before[1, driven_ids]).abs().max().item()
        active_motion = (joint_pos_after[0, ARM_JOINTS] - joint_pos_before[0, ARM_JOINTS]).abs().max().item()
        assert idle_drift < 2e-2, f"the idle env's joints drifted by {idle_drift:.4f} rad"
        assert active_motion > 0.1, f"the active env's arm only moved by {active_motion:.4f} rad"
    finally:
        env.close()
    return True


@pytest.mark.parametrize("embodiment", ["droid_abs_joint_pos", "droid_abs_ik", "droid_rel_joint_pos"])
def test_idle_env_holds_while_the_active_env_follows_the_action(embodiment):
    assert run_function_with_persistent_simulation_app(
        _test_idle_env_holds_while_the_active_env_follows_the_action, headless=HEADLESS, embodiment=embodiment
    )
