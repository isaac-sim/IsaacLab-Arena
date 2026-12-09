# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from isaaclab_arena_cosmos.policy.droid_adapter import CosmosDroidAdapter


class FluxDroidAdapter(CosmosDroidAdapter):
    """Wire format for the FLUX 3 Action DROID policy server, joint_pos action space.

    FLUX Action's RoboLab server accepts the same request as the RoboLab Cosmos client sends: a
    540x640 ``observation/image`` composite (wrist above half-size left and right exterior views),
    7 joint positions in radians, the gripper closed fraction and the prompt. It returns 32 absolute
    joint targets plus a gripper closed fraction per step. Reference:
    https://github.com/black-forest-labs/flux-action/blob/aea7863fbbbda1e282fa7bde2054e290bf09b3f8/src/flux_action/serving/robolab.py
    """
