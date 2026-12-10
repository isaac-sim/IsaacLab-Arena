# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""DROID gripper commands for Isaac Capture teleoperation."""

import torch


def droid_gripper_action(env, action: torch.Tensor, state: dict) -> torch.Tensor:
    """Map Isaac Capture's signed gripper command to DROID's zero-open, one-closed command."""
    result = action.clone()
    result[..., -1] = action[..., -1] < 0
    return result
