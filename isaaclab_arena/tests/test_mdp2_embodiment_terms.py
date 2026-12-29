# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the MDP2 terms of Arena embodiments."""

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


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


def _test_joint_control(simulation_app, name):
    import torch

    from isaaclab.managers import ObservationTermCfg

    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.embodiments.gr1t2.gr1t2 import ARM_JOINT_NAMES_LIST
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.recording.mdp2_trajectories import MDP2ActionRecorder, MDP2ActionRecorderCfg
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.tasks.no_task import NoTask
    from isaaclab_arena.utils.pose import Pose, PosePerEnv

    kwargs = {"concatenate_observation_terms": True} if name == "droid_rel_joint_pos" else {}
    embodiment = AssetRegistry().get_asset_by_name(name)(**kwargs)
    embodiment.set_initial_pose(PosePerEnv([Pose.identity(), Pose(position_xyz=(0.25, 0.0, 0.0))]))
    arena = IsaacLabArenaEnvironment(name, Scene(), embodiment, NoTask())
    # One physics step lets us check relative targets against the exact pre-step positions.
    cfg = ArenaEnvBuilderCfg(
        env_type="mdp2", num_envs=2, presets="physx", solve_relations=False, env_cfg_override={"decimation": 1}
    )
    env = ArenaEnvBuilder(arena, cfg).make_registered()
    try:
        lab = env.unwrapped
        robot = lab.scene["robot"]
        env.reset()
        roots = robot.data.root_link_pose_w.torch[:, :3] - lab.scene.env_origins
        torch.testing.assert_close(roots[:, 0], roots.new_tensor([0.0, 0.25]))
        start = robot.data.joint_pos.torch.clone()
        actions = torch.zeros(env.action_space.shape, device=lab.device)
        actions[0, 0], actions[1, 0] = 0.02, -0.02
        actions[1, -1] = 1.0
        obs = env.step(actions)[0]["policy"]
        targets = robot.data.joint_pos_target.torch
        if name == "gr1_joint":
            # Evaluate the manager-based terms on the same scene. Only last_action needs an action manager.
            expected_obs = {"actions": actions}
            for key, term in vars(embodiment.get_observation_cfg().policy).items():
                if isinstance(term, ObservationTermCfg) and key not in ("actions", "robot_links_state"):
                    expected_obs[key] = term.func(lab, **term.params)
            torch.testing.assert_close(obs, expected_obs)
            ids, _ = robot.find_joints(ARM_JOINT_NAMES_LIST)
            torch.testing.assert_close(targets[:, ids], actions)
        else:
            torch.testing.assert_close(obs["actions"], actions)
            torch.testing.assert_close(obs["robot_joint_pos"], robot.data.joint_pos.torch)
            assert embodiment.get_action_cfg().arm_action.scale == embodiment.arm_action_scale == 0.5
            recorder = MDP2ActionRecorder(MDP2ActionRecorderCfg(), lab)
            torch.testing.assert_close(recorder.processed_actions()[:, :7], actions[:, :7] * 0.5)
            ids, _ = robot.find_joints("panda_joint.*")
            finger, _ = robot.find_joints("finger_joint")
            expected = targets.new_tensor(embodiment.get_gripper_open_close_positions())
            torch.testing.assert_close(targets[:, finger[0]], expected)
            torch.testing.assert_close(targets[:, ids], start[:, ids] + 0.5 * actions[:, :7])
    finally:
        env.close()
    return True


@pytest.mark.parametrize("name", ["droid_rel_joint_pos", "gr1_joint"])
def test_joint_control(name):
    assert run_function_with_persistent_simulation_app(_test_joint_control, name=name)
