# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import sys
from unittest.mock import patch

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

KNOB_JOINT_NAMES = ["knob_temp_joint", "knob_time_joint"]
SETTLE_STEPS = 5
COAST_STEPS = 30
# About the speed a passing finger gives a knob; without joint friction it coasts through every level.
KICK_SPEED_RAD_S = 2.0
MAX_COAST_ANGLE_RAD = 0.1


def _test_kicked_referenced_knobs_stop(simulation_app, env_spec: str, appliance_name: str) -> bool:
    import torch

    from isaaclab_arena_environments.cli import get_arena_builder_from_cli, get_isaaclab_arena_environments_cli_parser

    # The parser reads sys.argv while it is built, so isolate it from pytest's and earlier tests' arguments.
    argv = ["test", "--env_spec", env_spec, "--num_envs", "1"]
    with patch.object(sys, "argv", argv):
        args = get_isaaclab_arena_environments_cli_parser().parse_args(argv[1:])
    builder = get_arena_builder_from_cli(args)
    env_cfg, env_kwargs = builder.build_env_cfg()
    # A knob that coasts to the target level would end the episode and reset the knob, hiding the coast.
    env_cfg.terminations.success = None
    env = builder.make_registered(env_cfg, env_kwargs)
    try:
        env.reset()
        appliance = env.unwrapped.scene[appliance_name]
        robot = env.unwrapped.scene["robot"]
        knob_joint_ids = [appliance.data.joint_names.index(name) for name in KNOB_JOINT_NAMES]
        arm_joint_ids = [robot.data.joint_names.index(f"panda_joint{i}") for i in range(1, 8)]
        hold_arm_actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        hold_arm_actions[:, :7] = robot.data.joint_pos.torch[:, arm_joint_ids]

        for _ in range(SETTLE_STEPS):
            env.step(hold_arm_actions)
        initial_angles = appliance.data.joint_pos.torch[0, knob_joint_ids].clone()
        velocities = appliance.data.joint_vel.torch.clone()
        velocities[:, knob_joint_ids] = KICK_SPEED_RAD_S
        appliance.write_joint_velocity_to_sim_index(velocity=velocities)
        for _ in range(COAST_STEPS):
            env.step(hold_arm_actions)

        coast_angles = appliance.data.joint_pos.torch[0, knob_joint_ids] - initial_angles
        for name, coast_angle in zip(KNOB_JOINT_NAMES, coast_angles.tolist()):
            assert abs(coast_angle) < MAX_COAST_ANGLE_RAD, f"Kicked {name} coasted {coast_angle:.3f} rad"
    finally:
        env.close()
    return True


@pytest.mark.parametrize(
    "env_spec, appliance_name",
    [
        (
            (
                "isaaclab_arena_environments/kitchen_bench/"
                "kitchen_bench_lightwheel_turn_toaster_oven_timer_knob_l_shaped_scandinavian.yaml"
            ),
            "toaster_timer",
        ),
        (
            (
                "isaaclab_arena_environments/kitchen_bench/"
                "kitchen_bench_lightwheel_turn_oven_temperature_knob_g_shaped_large_scandinavian.yaml"
            ),
            "oven_temperature_knob",
        ),
    ],
)
def test_kicked_referenced_knobs_stop(env_spec: str, appliance_name: str):
    """Both knobs of an appliance referenced inside a kitchen background stop after a light kick."""
    assert run_function_with_persistent_simulation_app(
        _test_kicked_referenced_knobs_stop, env_spec=env_spec, appliance_name=appliance_name
    )
