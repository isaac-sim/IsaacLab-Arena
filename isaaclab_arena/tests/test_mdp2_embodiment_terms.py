# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the MDP2 terms of Arena embodiments."""

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_franka_pose_control(simulation_app) -> bool:
    """Compare pose commands across multiple physics steps and an episode reset."""
    import torch

    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena_environments.cube_goal_pose_environment import (
        CubeGoalPoseEnvironment,
        CubeGoalPoseEnvironmentCfg,
    )

    def targets(env_type):
        arena = CubeGoalPoseEnvironment().build(CubeGoalPoseEnvironmentCfg())
        arena.embodiment.event_config.randomize_franka_joint_state.params["std"] = 0.0
        cfg = ArenaEnvBuilderCfg(env_type=env_type, presets="physx", num_envs=2, seed=42)
        env = ArenaEnvBuilder(arena, cfg).make_registered()
        try:
            robot = env.unwrapped.scene["robot"]
            arm, _ = robot.find_joints("panda_joint.*")
            actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
            actions[0, 0], actions[1, 0] = 0.012, -0.012
            actions[:, 4] = 0.004
            samples = []
            for _ in range(2):
                env.reset()
                for _ in range(3):
                    env.step(actions)
                    samples.append(robot.data.joint_pos_target.torch[:, arm].clone())
                actions.neg_()
            return torch.stack(samples)
        finally:
            env.close()

    expected = targets("manager_based")
    assert not torch.allclose(expected[:, 0], expected[:, 1])
    torch.testing.assert_close(targets("mdp2"), expected, atol=1e-4, rtol=0.0)
    return True


def test_franka_pose_control():
    assert run_function_with_persistent_simulation_app(_test_franka_pose_control)


def _test_randomize_joints_by_gaussian_offset(simulation_app) -> bool:
    import torch

    from isaaclab_arena.mdp2 import embodiment_terms

    num_worlds, std = 4096, 0.02
    default_joint_pos = torch.zeros(num_worlds, 3)
    default_joint_pos[:, 2] = 0.5
    soft_joint_pos_limits = torch.tensor([-1.0, 1.0]).repeat(num_worlds, 3, 1)
    # Joint 2 starts at its upper limit, so its noise is clamped.
    soft_joint_pos_limits[:, 2, 1] = 0.5
    joint_pos = torch.full((num_worlds, 3), 9.0)
    joint_pos_target = joint_pos.clone()
    mask = torch.arange(num_worlds) % 2 == 0
    embodiment_terms._randomize_joints_by_gaussian_offset(
        mask,
        joint_pos,
        joint_pos_target,
        default_joint_pos,
        soft_joint_pos_limits,
        joint_ids=torch.tensor([0, 2]),
        rng=torch.arange(num_worlds, dtype=torch.int32),
        std=std,
    )

    assert torch.equal(joint_pos, joint_pos_target)
    assert (joint_pos[~mask] == 9.0).all(), "worlds that are not reset keep their joints"
    reset = joint_pos[mask]
    assert (reset[:, 1] == 9.0).all(), "joints that are not selected keep their positions"
    assert abs(reset[:, 0].mean().item()) < 0.002 and abs(reset[:, 0].std().item() - std) < 0.002
    assert (reset[:, 2] <= 0.5).all() and (reset[:, 2] < 0.5).any()
    return True


def test_randomize_joints_by_gaussian_offset():
    assert run_function_with_persistent_simulation_app(_test_randomize_joints_by_gaussian_offset)
