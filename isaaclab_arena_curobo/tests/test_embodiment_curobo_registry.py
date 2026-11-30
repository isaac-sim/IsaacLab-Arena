# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Consistency tests between the registered cuRobo configs and their embodiments.

The package import pulls in cuRobo, hence the ``curobo_deps`` marker.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.curobo_deps


def test_droid_grasp_point_is_the_droid_end_effector_frame():
    """DROID's cuRobo grasp point is the frame DroidEmbodiment's ee_frame calls "end_effector"."""
    from isaaclab_arena.embodiments.droid.droid import DroidSceneCfg
    from isaaclab_arena_curobo.embodiment_curobo_registry import DROID_CUROBO_CFG

    (end_effector,) = (frame for frame in DroidSceneCfg().ee_frame.target_frames if frame.name == "end_effector")
    # Both are offsets from the Robotiq base_link along the fingers: +x in the USD, +z in cuRobo's robot config.
    assert end_effector.prim_path.endswith(f"/Robotiq_2F_85/{DROID_CUROBO_CFG.ee_link_name}")
    finger_depth_m, *off_axis_m = end_effector.offset.pos
    assert off_axis_m == [0.0, 0.0]
    assert DROID_CUROBO_CFG.t_E_G == pytest.approx((0.0, 0.0, finger_depth_m))
