# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""MDP2 terms for recording object motion over an episode."""

from __future__ import annotations

import torch

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import State, Term


def _peak_speed(root_com_vel_w: torch.Tensor, peak_speed: torch.Tensor) -> torch.Tensor:
    torch.maximum(peak_speed, root_com_vel_w[:, :3].norm(dim=1), out=peak_speed)
    return peak_speed.clone()


peak_speed = Term(torch=_peak_speed, state={"peak_speed": State()})
"""Highest linear speed [m/s] the object reached during the episode."""


def object_peak_speed(asset: mdp2.Entity) -> mdp2.Quantity:
    """Record the highest linear speed of an object over the episode."""
    return mdp2.Quantity(peak_speed, inputs={"root_com_vel_w": asset.root_com_vel_w}, record=True)


def _maximum_displacement(
    root_link_pose_w: torch.Tensor, start_w: torch.Tensor, has_start: torch.Tensor, largest: torch.Tensor
) -> torch.Tensor:
    t_W_O = root_link_pose_w[:, :3]
    # Match Arena's displacement metric by taking the first reading after physics has stepped.
    first = has_start < 0.5
    start_w.copy_(torch.where(first[:, None], t_W_O, start_w))
    has_start.fill_(1.0)
    torch.maximum(largest, (t_W_O - start_w).norm(dim=-1), out=largest)
    return largest.clone()


maximum_displacement = Term(
    torch=_maximum_displacement,
    state={"start_w": State(("worlds", 3)), "has_start": State(), "largest": State()},
)
"""Maximum distance in metres from the object's position after the first step of this episode."""
