# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Simulation tests for DROID controls and joint resets."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

if TYPE_CHECKING:
    import torch

SETTLE_STEPS = 10
HOLD_STEPS = 30
# Equivalent to 20 control steps at the default 30 Hz; the actual step count is derived at runtime.
LIFT_COMMAND_DURATION_S = 20.0 / 30.0
HOLD_TOLERANCE_M = 0.005
MIN_LIFT_M = 0.025
# This test checks directional response, allowing transient Newton IK overshoot rather than precise pose tracking.
MAX_LIFT_M = 0.105


@contextmanager
def _newton_droid_env(env_name: str):
    """Yield a minimal Newton scene with keyboard-teleoperable DROID differential IK."""
    import gymnasium as gym

    from isaaclab_arena.assets.registries import AssetRegistry, DeviceRegistry
    from isaaclab_arena.embodiments.droid.droid import DroidDifferentialIKEmbodiment
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.utils.physics_backend import PhysicsBackend
    from isaaclab_arena.utils.pose import Pose

    asset_registry = AssetRegistry()
    device_registry = DeviceRegistry()

    background = asset_registry.get_asset_by_name("packing_table")()
    embodiment = DroidDifferentialIKEmbodiment()
    embodiment.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 1.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))

    teleop_device = device_registry.get_device_by_name("keyboard")()
    arena_env = IsaacLabArenaEnvironment(
        name=env_name,
        embodiment=embodiment,
        scene=Scene(assets=[background]),
        teleop_device=teleop_device,
    )

    if env_name in gym.registry:
        del gym.registry[env_name]

    builder_cfg = ArenaEnvBuilderCfg(num_envs=1, presets=PhysicsBackend.NEWTON)
    env = ArenaEnvBuilder(arena_env, builder_cfg).make_registered()
    try:
        env.reset()
        yield env, teleop_device.pos_sensitivity
    finally:
        env.close()
        if env_name in gym.registry:
            del gym.registry[env_name]


def _get_ee_pos_w(env) -> torch.Tensor:
    """Return the Robotiq base link position in the env-local world frame."""
    import warp as wp

    robot = env.unwrapped.scene["robot"]
    body_ids, _ = robot.find_bodies("base_link")
    return wp.to_torch(robot.data.body_pos_w)[0, body_ids[0], :] - env.unwrapped.scene.env_origins[0]


def _idle_teleop_action(env) -> torch.Tensor:
    """Return the action produced by a keyboard with no motion keys pressed."""
    import torch

    action = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
    action[:, 6] = 1.0
    return action


def _test_newton_droid_ik_holds_without_teleop_command(simulation_app) -> bool:
    """The arm should stay put when the keyboard emits no motion command."""
    import torch

    with _newton_droid_env("newton_droid_ik_hold_test") as (env, _):
        with torch.inference_mode():
            idle_action = _idle_teleop_action(env)
            for _ in range(SETTLE_STEPS):
                env.step(idle_action)

            initial_ee_pos = _get_ee_pos_w(env)

            for _ in range(HOLD_STEPS):
                env.step(idle_action)

            final_ee_pos = _get_ee_pos_w(env)
            displacement = torch.norm(final_ee_pos - initial_ee_pos).item()
            assert displacement < HOLD_TOLERANCE_M, (
                f"End effector moved {displacement:.4f} m without a teleop command; "
                f"tolerance is {HOLD_TOLERANCE_M:.4f} m."
            )

    return True


def _test_newton_droid_ik_lifts_on_teleop_command(simulation_app) -> bool:
    """A sustained keyboard lift command should produce a bounded upward response."""
    import torch

    with _newton_droid_env("newton_droid_ik_lift_test") as (env, pos_sensitivity):
        with torch.inference_mode():
            idle_action = _idle_teleop_action(env)
            for _ in range(SETTLE_STEPS):
                env.step(idle_action)

            initial_ee_pos = _get_ee_pos_w(env)
            lift_action = idle_action.clone()
            lift_action[:, 2] = pos_sensitivity
            lift_steps = max(1, int(round(LIFT_COMMAND_DURATION_S / env.unwrapped.step_dt)))
            for _ in range(lift_steps):
                env.step(lift_action)

            final_ee_pos = _get_ee_pos_w(env)
            displacement = final_ee_pos - initial_ee_pos
            lift_z = displacement[2].item()
            horizontal = torch.norm(displacement[:2]).item()

            assert lift_z > MIN_LIFT_M, f"Expected at least {MIN_LIFT_M:.3f} m upward motion, got {lift_z:.4f} m."
            assert lift_z < MAX_LIFT_M, f"Expected less than {MAX_LIFT_M:.3f} m upward motion, got {lift_z:.4f} m."
            assert (
                lift_z > horizontal
            ), f"Lift should be primarily vertical; dz={lift_z:.4f} m, horizontal={horizontal:.4f} m."

    return True


@pytest.mark.with_newton
def test_newton_droid_ik_holds_without_teleop_command():
    assert run_function_with_persistent_simulation_app(_test_newton_droid_ik_holds_without_teleop_command)


@pytest.mark.with_newton
def test_newton_droid_ik_lifts_on_teleop_command():
    assert run_function_with_persistent_simulation_app(_test_newton_droid_ik_lifts_on_teleop_command)


def _test_newton_droid_actuation_survives_episode_reset(simulation_app) -> bool:
    """The gripper and arm must remain controllable across ordinary episode resets."""
    import torch

    with _newton_droid_env("newton_droid_recording_reset_test") as (env, pos_sensitivity):
        base_env = env.unwrapped
        robot = base_env.scene["robot"]
        gripper_cfg = base_env.cfg.actions.gripper_action
        # Check the whole linkage independently of which joints receive action targets.
        mimic_signs = {
            "finger_joint": 1.0,
            "left_inner_finger_joint": -1.0,
            "left_inner_finger_knuckle_joint": -1.0,
            "right_outer_knuckle_joint": 1.0,
            "right_inner_finger_joint": 1.0,
            "right_inner_finger_knuckle_joint": -1.0,
        }
        gripper_ids, gripper_names = robot.find_joints(list(mimic_signs), preserve_order=True)
        assert len(gripper_ids) == 6
        arm_ids, _ = robot.find_joints("panda_joint.*")
        signs = torch.tensor([mimic_signs[name] for name in gripper_names], device=base_env.device)
        with torch.inference_mode():
            for _ in range(2):
                env.reset()
                # Arm noise must leave all six Robotiq joints at their defaults.
                joint_pos = robot.data.joint_pos.torch
                defaults = robot.data.default_joint_pos.torch
                torch.testing.assert_close(joint_pos[:, gripper_ids], defaults[:, gripper_ids])
                assert not torch.allclose(joint_pos[:, arm_ids], defaults[:, arm_ids])
                for command, targets in (
                    (0.0, gripper_cfg.open_command_expr),
                    (1.0, gripper_cfg.close_command_expr),
                ):
                    action = torch.zeros(env.action_space.shape, device=base_env.device)
                    action[:, -1] = command
                    settled_positions = []
                    for step in range(90):
                        env.step(action)
                        assert torch.isfinite(robot.data.joint_pos.torch).all()
                        assert torch.isfinite(robot.data.joint_vel.torch).all()
                        if step >= 60:
                            settled_positions.append(robot.data.joint_pos.torch[:, gripper_ids].clone())
                    positions = torch.stack(settled_positions)
                    jitter = positions.amax(dim=0) - positions.amin(dim=0)
                    assert jitter.max().item() < 1e-3, f"Gripper oscillated after episode reset: {jitter}"
                    expected = signs * targets["finger_joint"]
                    torch.testing.assert_close(positions[-1, 0], expected, rtol=0.0, atol=1e-3)
                    motor_positions = positions[..., :1]
                    torch.testing.assert_close(positions, motor_positions * signs, rtol=0.0, atol=1e-3)

                initial_ee_pos = _get_ee_pos_w(env).clone()
                action[:, 2] = pos_sensitivity
                lift_steps = max(1, int(round(LIFT_COMMAND_DURATION_S / base_env.step_dt)))
                for _ in range(lift_steps):
                    env.step(action)
                    assert torch.isfinite(robot.data.joint_pos.torch).all()
                assert (_get_ee_pos_w(env) - initial_ee_pos)[2].item() > MIN_LIFT_M

    return True


@pytest.mark.with_newton
def test_newton_droid_actuation_survives_episode_reset():
    assert run_function_with_persistent_simulation_app(_test_newton_droid_actuation_survives_episode_reset)


def _test_newton_droid_embodiment_config_contract(simulation_app) -> bool:
    """Pin Newton DROID gripper action, close target, and IK body."""
    from isaaclab_arena.embodiments.droid.droid import (
        BinaryJointPositionZeroToOneActionCfg,
        DroidDifferentialIKEmbodiment,
    )
    from isaaclab_arena.embodiments.droid.observations import _DROID_NEWTON_GRIPPER_CLOSE_RAD
    from isaaclab_arena.utils.physics_backend import PhysicsBackend

    embodiment = DroidDifferentialIKEmbodiment()
    assert embodiment.action_config.arm_action.body_name == "base_link"
    assert embodiment.action_config.arm_action.controller.ik_method == "dls"

    embodiment.configure_physics_backend(PhysicsBackend.NEWTON)
    assert embodiment.get_mdp2_task_cfg() is None
    gripper_action = embodiment.action_config.gripper_action
    assert isinstance(gripper_action, BinaryJointPositionZeroToOneActionCfg)
    assert embodiment.action_config.arm_action.body_name == "base_link"
    assert embodiment.action_config.arm_action.controller.ik_method == "adaptive_dls"
    assert gripper_action.close_command_expr["finger_joint"] == _DROID_NEWTON_GRIPPER_CLOSE_RAD
    assert embodiment.observation_config.policy.gripper_pos.func.__name__ == "newton_gripper_pos"

    embodiment.configure_physics_backend(PhysicsBackend.NEWTON)
    with pytest.raises(AssertionError, match="already configured for physics backend"):
        embodiment.configure_physics_backend(PhysicsBackend.PHYSX)

    physx_embodiment = DroidDifferentialIKEmbodiment()
    physx_embodiment.configure_physics_backend(PhysicsBackend.PHYSX)
    assert physx_embodiment.scene_config.robot.actuators["gripper"].joint_effort_limit is None
    physx_embodiment.configure_physics_backend(PhysicsBackend.PHYSX)
    with pytest.raises(AssertionError, match="already configured for physics backend"):
        physx_embodiment.configure_physics_backend(PhysicsBackend.NEWTON)
    return True


@pytest.mark.with_newton
def test_newton_droid_embodiment_config_contract():
    assert run_function_with_persistent_simulation_app(_test_newton_droid_embodiment_config_contract)


def _test_droid_ik_mode_survives_backend_configuration(simulation_app) -> bool:
    from isaaclab_arena.embodiments.droid.droid import (
        DroidAbsoluteDifferentialIKEmbodiment,
        DroidDifferentialIKEmbodiment,
    )
    from isaaclab_arena.utils.physics_backend import PhysicsBackend

    expected_modes = {DroidDifferentialIKEmbodiment: (True, 0.5), DroidAbsoluteDifferentialIKEmbodiment: (False, 1.0)}
    for embodiment_type, (use_relative_mode, scale) in expected_modes.items():
        for backend in PhysicsBackend:
            embodiment = embodiment_type()
            for configure in (False, True):
                if configure:
                    embodiment.configure_physics_backend(backend)
                assert embodiment.get_action_cfg() is embodiment.action_config
                assert embodiment.action_config.arm_action.controller.use_relative_mode is use_relative_mode
                assert embodiment.action_config.arm_action.scale == scale
    return True


def test_droid_ik_mode_survives_backend_configuration():
    assert run_function_with_persistent_simulation_app(_test_droid_ik_mode_survives_backend_configuration)


def _test_droid_arm_joint_reset_noise_setting(simulation_app) -> bool:
    """Both builders apply arm joint noise only at episode reset."""
    from isaaclab_experimental.mdp2.config import EventMode

    from isaaclab_arena.embodiments.droid.droid import DroidAbsoluteJointPositionEmbodiment
    from isaaclab_arena.utils.physics_backend import PhysicsBackend

    droid = DroidAbsoluteJointPositionEmbodiment()
    droid.configure_physics_backend(PhysicsBackend.NEWTON)
    droid.arm_joint_reset_noise_std = 0.037
    mdp2_reset = droid.get_mdp2_task_cfg().events["randomize_robot_joints"]
    manager_reset = droid.get_events_cfg().randomize_franka_joint_state
    assert manager_reset.mode == "reset"
    assert mdp2_reset.mode is EventMode.RESET
    assert mdp2_reset.params["std"] == manager_reset.params["std"] == 0.037

    droid.arm_joint_reset_noise_std = 0.0
    assert droid.get_events_cfg().randomize_franka_joint_state.params["std"] == 0.0
    assert "randomize_robot_joints" not in droid.get_mdp2_task_cfg().events
    return True


@pytest.mark.with_newton
def test_droid_arm_joint_reset_noise_setting():
    assert run_function_with_persistent_simulation_app(_test_droid_arm_joint_reset_noise_setting)


def _test_droid_zero_noise_reset(simulation_app) -> bool:
    """Zero arm noise still restores joint states and targets in each resetting world."""
    import torch

    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena_environments.pick_and_place_maple_table_environment import (
        PickAndPlaceMapleTableEnvironment,
        PickAndPlaceMapleTableEnvironmentCfg,
    )

    # Pick-and-place leaves the robot reset to the embodiment.
    arena = PickAndPlaceMapleTableEnvironment().build(PickAndPlaceMapleTableEnvironmentCfg(enable_cameras=False))
    arena.embodiment.arm_joint_reset_noise_std = 0.0
    cfg = ArenaEnvBuilderCfg(num_envs=2, placement_seed=42, resolve_on_reset=False)
    env = ArenaEnvBuilder(arena, cfg).make_registered()
    try:
        env.reset()
        base = env.unwrapped
        robot = base.scene["robot"]
        joint_ids, _ = robot.find_joints(["panda_joint1", "finger_joint"])
        default_pos = robot.data.default_joint_pos.torch
        default_vel = robot.data.default_joint_vel.torch
        pos, vel = default_pos.clone(), default_vel.clone()
        pos[:, joint_ids] += 0.2
        vel[:, joint_ids] += 0.1
        robot.write_joint_position_to_sim_index(position=pos)
        robot.write_joint_velocity_to_sim_index(velocity=vel)
        targets = robot.actuators.target_command
        targets.set_position_index(value=pos)
        targets.set_velocity_index(value=vel)

        def check_joints(expected_pos: torch.Tensor, expected_vel: torch.Tensor) -> None:
            torch.testing.assert_close(robot.data.joint_pos.torch, expected_pos)
            torch.testing.assert_close(robot.data.joint_vel.torch, expected_vel)
            torch.testing.assert_close(targets.position.torch, expected_pos)
            torch.testing.assert_close(targets.velocity.torch, expected_vel)

        check_joints(pos, vel)
        base.reset(env_ids=torch.tensor([0], device=base.device))
        pos[0], vel[0] = default_pos[0], default_vel[0]
        check_joints(pos, vel)
        env.reset()
        check_joints(default_pos, default_vel)
    finally:
        env.close()
    return True


def test_droid_zero_noise_reset():
    assert run_function_with_persistent_simulation_app(_test_droid_zero_noise_reset)
