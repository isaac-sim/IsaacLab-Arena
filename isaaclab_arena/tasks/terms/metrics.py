# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""MDP2 terms for recording object motion over an episode."""

from __future__ import annotations

import torch

from isaaclab_experimental.mdp2 import State, Term


def _peak_speed(root_com_vel_w: torch.Tensor, peak_speed: torch.Tensor) -> torch.Tensor:
    torch.maximum(peak_speed, root_com_vel_w[:, :3].norm(dim=1), out=peak_speed)
    return peak_speed.clone()


peak_speed = Term(torch=_peak_speed, state={"peak_speed": State()})
"""Highest linear speed [m/s] the object reached during the episode."""
