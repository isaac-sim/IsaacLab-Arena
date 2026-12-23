# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""MDP2 termination terms of Arena embodiments."""

from __future__ import annotations

import torch

from isaaclab_experimental.mdp2 import Term

from isaaclab_arena.tasks.terminations import rows_with_non_finite_values


def _articulation_state_non_finite(
    joint_pos: torch.Tensor, joint_vel: torch.Tensor, root_link_pose_w: torch.Tensor
) -> torch.Tensor:
    """Return True for each world where the articulation's joint or root state has a NaN or infinite value."""
    return rows_with_non_finite_values([joint_pos, joint_vel, root_link_pose_w])


articulation_state_non_finite = Term(torch=_articulation_state_non_finite)
