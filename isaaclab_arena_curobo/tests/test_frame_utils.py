# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Pure-math tests for the grasp-pose helpers, on CPU with no GPU or cuRobo solve.

The package import pulls in cuRobo, hence the ``curobo_deps`` marker.
"""

from __future__ import annotations

import math
import torch

import pytest

pytestmark = pytest.mark.curobo_deps

# (object position in world, object yaw about Z) placements spread around a robot base at the world origin.
OBJECT_PLACEMENTS = [
    ((0.6, 0.4, 0.1), 0.7),
    ((0.85, -0.3, 0.05), -2.1),
    ((-0.2, 0.7, 0.0), 1.3),
]


def _top_down_grasp(object_pos_w: tuple[float, float, float], object_yaw_rad: float) -> torch.Tensor:
    """Top-down grasp at an object, in the frame of a robot base at the world origin."""
    from isaaclab_arena_curobo.utils.frame_utils import top_down_grasp_pose_from_world_poses

    q_W_O_xyzw = (0.0, 0.0, math.sin(object_yaw_rad / 2), math.cos(object_yaw_rad / 2))
    return top_down_grasp_pose_from_world_poses(
        object_pos_w, q_W_O_xyzw, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), device="cpu"
    )


@pytest.mark.parametrize(("object_pos_w", "object_yaw_rad"), OBJECT_PLACEMENTS)
def test_zero_tilt_keeps_the_top_down_grasp_bit_identical(object_pos_w, object_yaw_rad):
    """Tilt 0 returns the yaw-aligned top-down grasp bit for bit."""
    from isaaclab_arena_curobo.utils.frame_utils import tilt_grasp_approach_away_from_base

    T_R_G = _top_down_grasp(object_pos_w, object_yaw_rad)
    T_R_G_tilted = tilt_grasp_approach_away_from_base(T_R_G, 0.0)

    assert torch.equal(T_R_G_tilted.view(torch.int32), T_R_G.view(torch.int32))
    assert T_R_G_tilted.data_ptr() != T_R_G.data_ptr()


@pytest.mark.parametrize("tilt_deg", [10.0, 30.0, 45.0, 60.0, 90.0])
@pytest.mark.parametrize(("object_pos_w", "object_yaw_rad"), OBJECT_PLACEMENTS)
def test_tilt_leans_the_approach_away_from_the_base_about_the_grasp_point(object_pos_w, object_yaw_rad, tilt_deg):
    """At tilt theta the approach is (cos(phi) sin(theta), sin(phi) sin(theta), -cos(theta)) for bearing phi."""
    from isaaclab_arena_curobo.utils.frame_utils import tilt_grasp_approach_away_from_base

    tilt_rad = math.radians(tilt_deg)
    T_R_G = _top_down_grasp(object_pos_w, object_yaw_rad)
    T_R_G_tilted = tilt_grasp_approach_away_from_base(T_R_G, tilt_rad)

    # The grasp point stays where it was.
    assert torch.equal(T_R_G_tilted[:3, 3], T_R_G[:3, 3])
    bearing_rad = math.atan2(object_pos_w[1], object_pos_w[0])
    approach_R = T_R_G_tilted[:3, 2]
    expected_approach_R = torch.tensor([
        math.cos(bearing_rad) * math.sin(tilt_rad),
        math.sin(bearing_rad) * math.sin(tilt_rad),
        -math.cos(tilt_rad),
    ])
    assert torch.allclose(approach_R, expected_approach_R, atol=1e-6)
    # The horizontal part points away from the base, along the base-to-grasp bearing.
    assert torch.dot(approach_R[:2], T_R_G[:2, 3]).item() > 0.0
    # Still a proper rotation.
    R_R_G = T_R_G_tilted[:3, :3]
    assert torch.allclose(R_R_G.T @ R_R_G, torch.eye(3), atol=1e-6)
    assert torch.linalg.det(R_R_G).item() == pytest.approx(1.0, abs=1e-6)
    assert torch.equal(T_R_G_tilted[3], T_R_G[3])


def test_tilt_turns_the_grasp_about_the_horizontal_axis_across_the_bearing():
    """The tilt is a pure turn about the horizontal axis perpendicular to the bearing; that axis is left unchanged."""
    from isaaclab_arena_curobo.utils.frame_utils import tilt_grasp_approach_away_from_base

    object_pos_w, object_yaw_rad = OBJECT_PLACEMENTS[0]
    T_R_G = _top_down_grasp(object_pos_w, object_yaw_rad)
    T_R_G_tilted = tilt_grasp_approach_away_from_base(T_R_G, math.radians(45.0))

    bearing_rad = math.atan2(object_pos_w[1], object_pos_w[0])
    tilt_axis_R = torch.tensor([math.sin(bearing_rad), -math.cos(bearing_rad), 0.0])
    # Expressed in the grasp frame, the tilt axis is the same before and after the turn.
    assert torch.allclose(T_R_G_tilted[:3, :3].T @ tilt_axis_R, T_R_G[:3, :3].T @ tilt_axis_R, atol=1e-6)


def test_tilting_a_batch_tilts_each_grasp_as_if_alone():
    """A batch of grasps, with any leading shape, is tilted grasp by grasp."""
    from isaaclab_arena_curobo.utils.frame_utils import tilt_grasp_approach_away_from_base

    tilt_rad = math.radians(30.0)
    T_R_G = torch.stack(
        [_top_down_grasp(object_pos_w, object_yaw_rad) for object_pos_w, object_yaw_rad in OBJECT_PLACEMENTS]
    )
    expected = torch.stack([tilt_grasp_approach_away_from_base(T, tilt_rad) for T in T_R_G])

    assert torch.allclose(tilt_grasp_approach_away_from_base(T_R_G, tilt_rad), expected, atol=1e-6)
    T_R_G_grid = T_R_G.expand(2, -1, -1, -1)
    assert torch.allclose(
        tilt_grasp_approach_away_from_base(T_R_G_grid, tilt_rad), expected.expand(2, -1, -1, -1), atol=1e-6
    )


@pytest.mark.parametrize("tilt_deg", [0.0, 45.0])
def test_ee_link_pose_puts_the_grasp_point_on_the_grasp(tilt_deg):
    """The end-effector link keeps the grasp's orientation, and its grasp point lands on the grasp pose."""
    from isaaclab_arena_curobo.utils.frame_utils import ee_link_pose_for_grasp, tilt_grasp_approach_away_from_base

    t_E_G = (0.01, -0.02, 0.131)
    object_pos_w, object_yaw_rad = OBJECT_PLACEMENTS[1]
    T_R_G = tilt_grasp_approach_away_from_base(_top_down_grasp(object_pos_w, object_yaw_rad), math.radians(tilt_deg))

    T_R_E = ee_link_pose_for_grasp(T_R_G, t_E_G)

    assert torch.equal(T_R_E[:3, :3], T_R_G[:3, :3])
    t_R_G_from_E = T_R_E[:3, :3] @ torch.tensor(t_E_G) + T_R_E[:3, 3]
    assert torch.allclose(t_R_G_from_E, T_R_G[:3, 3], atol=1e-6)
    # A grasp point straight down the fingers puts the link that far back along the approach.
    T_R_E_on_axis = ee_link_pose_for_grasp(T_R_G, (0.0, 0.0, 0.131))
    assert torch.allclose(T_R_E_on_axis[:3, 3], T_R_G[:3, 3] - 0.131 * T_R_G[:3, 2], atol=1e-6)
