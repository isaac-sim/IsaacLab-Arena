# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""DROID device configuration and gripper conventions at the teleop boundary."""

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_droid_teleop_device_commands(simulation_app):
    import torch
    from types import SimpleNamespace

    from isaaccapture.retargeting_engine.interface import TensorGroup
    from isaaccapture.schema import KeyAction, KeyboardOutput, KeyEvent, Point, SpaceMouseOutput
    from isaaclab_teleop.action_policy import prepare_teleop_action
    from isaaclab_teleop.device_selection import select_teleop_cfg

    from isaaclab_arena.assets.registries import DeviceRegistry

    registry = DeviceRegistry()
    for name in ("keyboard", "spacemouse"):
        device = registry.get_device_by_name(name)()
        cfg = registry.get_teleop_device_cfg(device, SimpleNamespace(registry_name="droid_differential_ik"))
        franka_cfg = registry.get_teleop_device_cfg(device, SimpleNamespace(registry_name="franka_ik"))
        assert franka_cfg.action_conditioner is None
        env_cfg = SimpleNamespace(isaac_teleop=cfg, teleop_devices=SimpleNamespace(devices={name: cfg}))
        assert select_teleop_cfg(env_cfg, name, {}, "cpu") is cfg
        graph = cfg.pipeline_builder()
        (source,) = graph.get_leaf_nodes()
        input_name, group_type = next(iter(source.input_spec().items()))
        group = TensorGroup(group_type)

        # Feed real Capture snapshots. W and SpaceMouse translation exercise the arm
        # while K or the left button toggles the gripper on successive presses.
        for pressed, closed in ((False, False), (True, True), (False, True), (True, False)):
            if name == "keyboard":
                group[0] = KeyboardOutput([17], [KeyEvent(0, 37, KeyAction.PRESS)] if pressed else [])
            else:
                group[0] = SpaceMouseOutput(Point(0.25, 1.0, -0.5), Point(0.0, 0.5, 0.0), [int(pressed), 0], True)
            outputs = graph.execute_pipeline({source.name: {input_name: group}})
            action = torch.from_numpy(outputs["action"][0])
            result, issue = prepare_teleop_action(None, action, cfg.action_conditioner, cfg.action_validator, {})
            assert issue is None
            assert action[:6].any() and torch.equal(result[:6], action[:6])
            assert action[-1].item() == (-1.0 if closed else 1.0)
            assert result[-1].item() == float(closed)
    return True


def test_droid_teleop_device_commands():
    assert run_function_with_persistent_simulation_app(_test_droid_teleop_device_commands)
