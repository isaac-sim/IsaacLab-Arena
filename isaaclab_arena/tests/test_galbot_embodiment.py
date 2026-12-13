# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch
import tqdm

import warp as wp

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

NUM_STEPS = 10
HEADLESS = True
INITIAL_POSITION_EPS = 1e-6


def get_galbot_test_environment(num_envs: int = 1):
    """Returns a kitchen scene with Galbot embodiment for testing."""
    from isaaclab_arena.assets.object_reference import ObjectReference
    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.cli.isaaclab_arena_cli import arena_env_builder_cfg_from_argparse, get_isaaclab_arena_cli_parser
    from isaaclab_arena.embodiments.common.arm_mode import ArmMode
    from isaaclab_arena.embodiments.galbot.galbot import GalbotEmbodiment
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.tasks.pick_and_place_task import PickAndPlaceTask
    from isaaclab_arena_relations.object_type import ObjectType
    from isaaclab_arena_relations.utils.pose import Pose

    args_parser = get_isaaclab_arena_cli_parser()
    args_cli = args_parser.parse_args(["--num_envs", str(num_envs)])

    asset_registry = AssetRegistry()

    # Setup kitchen background
    background = asset_registry.get_asset_by_name("kitchen")()

    # Setup pick up object
    pick_up_object = asset_registry.get_asset_by_name("cracker_box")()
    pick_up_object.set_initial_pose(
        Pose(
            position_xyz=(0.4, 0.0, 0.1),
            rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
        )
    )

    # Setup destination location
    destination_location = ObjectReference(
        name="destination_location",
        prim_path="{ENV_REGEX_NS}/kitchen/Cabinet_B_02",
        parent_asset=background,
        object_type=ObjectType.RIGID,
    )

    # Setup Galbot embodiment
    robot_init_position = (-0.4, 0.0, -0.5)
    embodiment = GalbotEmbodiment(arm_mode=ArmMode.LEFT)
    embodiment.set_initial_pose(Pose(position_xyz=robot_init_position, rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))

    # Create scene with kitchen, object, and destination
    scene = Scene(assets=[background, pick_up_object, destination_location])

    isaaclab_arena_environment = IsaacLabArenaEnvironment(
        name="galbot_kitchen_test",
        embodiment=embodiment,
        scene=scene,
        task=PickAndPlaceTask(pick_up_object, destination_location, background),
    )

    env_builder = ArenaEnvBuilder(isaaclab_arena_environment, arena_env_builder_cfg_from_argparse(args_cli))
    env = env_builder.make_registered()
    env.reset()

    return env, robot_init_position


def _test_galbot_initial_position(simulation_app) -> bool:
    """Test that Galbot ends up at the correct initial position."""

    env, robot_init_position = get_galbot_test_environment(num_envs=1)

    try:
        # Run some zero actions
        for _ in tqdm.tqdm(range(NUM_STEPS)):
            with torch.inference_mode():
                actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
                env.step(actions)

        # Check the robot ended up at the correct position
        robot_position = wp.to_torch(env.unwrapped.scene["robot"].data.root_link_pose_w)[0, :3].cpu().numpy()
        robot_position_error = np.linalg.norm(robot_position - np.array(robot_init_position))
        print(f"Robot position error: {robot_position_error}")
        assert robot_position_error < INITIAL_POSITION_EPS, "Galbot ended up at the wrong position."

    except Exception as e:
        print(f"Error: {e}")
        return False

    finally:
        env.close()

    return True


def _test_galbot_action_space(simulation_app) -> bool:
    """Test that Galbot's action space is correctly configured."""

    env, _ = get_galbot_test_environment(num_envs=1)

    try:
        # Verify action space is valid
        action_shape = env.action_space.shape
        print(f"Galbot action space shape: {action_shape}")
        assert action_shape is not None, "Action space should not be None"
        assert len(action_shape) > 0, "Action space should have at least one dimension"

        # Verify observation space is valid
        obs_space = env.observation_space
        print(f"Galbot observation space: {obs_space}")
        assert obs_space is not None, "Observation space should not be None"

        # Run a few steps with zero actions
        for _ in tqdm.tqdm(range(NUM_STEPS)):
            with torch.inference_mode():
                actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
                obs, reward, terminated, truncated, info = env.step(actions)

                # Verify observations are returned correctly
                assert obs is not None, "Observations should not be None"

    except Exception as e:
        print(f"Error: {e}")
        return False

    finally:
        env.close()

    return True


def _test_galbot_observation_config(simulation_app) -> bool:
    """Test that Galbot's observations are correctly configured."""

    from isaaclab_arena.tests.utils.simulation import step_zeros_and_call

    env, _ = get_galbot_test_environment(num_envs=2)

    try:
        with torch.inference_mode():
            step_zeros_and_call(env, NUM_STEPS)

            # Check robot data is accessible
            robot_data = env.unwrapped.scene["robot"].data
            assert robot_data is not None, "Robot data should be accessible"

            # Check joint positions are valid
            joint_pos = wp.to_torch(robot_data.joint_pos)
            print(f"Joint positions shape: {joint_pos.shape}")
            assert joint_pos is not None, "Joint positions should be accessible"
            assert not torch.any(torch.isnan(joint_pos)), "Joint positions should not contain NaN"

            # Check joint velocities are valid
            joint_vel = wp.to_torch(robot_data.joint_vel)
            print(f"Joint velocities shape: {joint_vel.shape}")
            assert joint_vel is not None, "Joint velocities should be accessible"
            assert not torch.any(torch.isnan(joint_vel)), "Joint velocities should not contain NaN"

    except Exception as e:
        print(f"Error: {e}")
        return False

    finally:
        env.close()

    return True


def test_galbot_initial_position():
    """Pytest entry point for Galbot initial position test."""
    result = run_function_with_persistent_simulation_app(
        _test_galbot_initial_position,
        headless=HEADLESS,
    )
    assert result, f"Test {_test_galbot_initial_position.__name__} failed"


def test_galbot_action_space():
    """Pytest entry point for Galbot action space test."""
    result = run_function_with_persistent_simulation_app(
        _test_galbot_action_space,
        headless=HEADLESS,
    )
    assert result, f"Test {_test_galbot_action_space.__name__} failed"


def test_galbot_observation_config():
    """Pytest entry point for Galbot observation configuration test."""
    result = run_function_with_persistent_simulation_app(
        _test_galbot_observation_config,
        headless=HEADLESS,
    )
    assert result, f"Test {_test_galbot_observation_config.__name__} failed"


def _test_galbot_arm_reaches_goal(simulation_app) -> bool:
    """Test that Galbot's arm can reach a target position."""

    env, _ = get_galbot_test_environment(num_envs=1)

    # Target position relative to the robot base (in reachable workspace)
    target_position = torch.tensor([0.3, 0.4, 0.3], device="cuda:0")
    position_tolerance = 0.05  # 5cm tolerance

    try:
        with torch.inference_mode():
            # Get ee_frame sensor to track end-effector position
            ee_frame = env.unwrapped.scene["ee_frame"]

            # Get initial ee position (in world frame, relative to env origin)
            initial_ee_pos = wp.to_torch(ee_frame.data.target_pos_w)[0, 0, :] - env.unwrapped.scene.env_origins[0]
            print(f"Initial EE position: {initial_ee_pos.cpu().numpy()}")
            print(f"Target position: {target_position.cpu().numpy()}")

            # Move towards target incrementally
            # RMPFlow with use_relative_mode=True expects [dx, dy, dz, dqw, dqx, dqy, dqz, gripper]
            num_reach_steps = 200
            for step in range(num_reach_steps):
                # Get current ee position
                current_ee_pos = wp.to_torch(ee_frame.data.target_pos_w)[0, 0, :] - env.unwrapped.scene.env_origins[0]
                remaining_displacement = target_position - current_ee_pos

                # Proportional control: move a fraction of the remaining distance
                # Scale down to avoid overshooting
                step_size = 0.1  # Move 10% of remaining distance per step
                delta = remaining_displacement * step_size

                # Construct action: [arm_action (7D: pos + quat), gripper_action (1D)]
                action = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
                action[0, :3] = delta  # Position delta
                # Keep orientation delta as zeros (maintain current orientation)
                # Keep gripper action as zero (no change)

                env.step(action)

            # Get final ee position
            final_ee_pos = wp.to_torch(ee_frame.data.target_pos_w)[0, 0, :] - env.unwrapped.scene.env_origins[0]
            position_error = torch.norm(final_ee_pos - target_position).item()

            print(f"Final EE position: {final_ee_pos.cpu().numpy()}")
            print(f"Position error: {position_error:.4f}m")

            assert (
                position_error < position_tolerance
            ), f"Arm didn't reach target position. Error: {position_error:.4f}m, tolerance: {position_tolerance}m"
            print("✓ Galbot arm successfully reached target position")

    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()
        return False

    finally:
        env.close()

    return True


def test_galbot_arm_reaches_goal():
    """Pytest entry point for Galbot arm reaching goal test."""
    result = run_function_with_persistent_simulation_app(
        _test_galbot_arm_reaches_goal,
        headless=HEADLESS,
    )
    assert result, f"Test {_test_galbot_arm_reaches_goal.__name__} failed"


if __name__ == "__main__":
    test_galbot_initial_position()
    test_galbot_action_space()
    test_galbot_observation_config()
    test_galbot_arm_reaches_goal()
