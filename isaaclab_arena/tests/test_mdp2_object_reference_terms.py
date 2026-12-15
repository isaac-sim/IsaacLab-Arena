# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the MDP2 world poses of Arena object references."""

import math

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_object_reference_poses(simulation_app) -> bool:
    import torch

    from isaaclab_arena.mdp2 import object_reference_terms
    from isaaclab_arena.utils.pose import Pose

    # The x, y, z, or w component of a quaternion that turns a quarter turn.
    quarter_turn_component = math.sqrt(0.5)
    # A parent frame P turned a quarter turn about z, and a frame O turned a quarter turn about x in it.
    T_W_P = Pose(
        position_xyz=(0.5, -0.2, 0.1), rotation_xyzw=(0.0, 0.0, quarter_turn_component, quarter_turn_component)
    )
    T_P_O = Pose(
        position_xyz=(0.03, 0.0, 0.01), rotation_xyzw=(quarter_turn_component, 0.0, 0.0, quarter_turn_component)
    )
    T_W_O = T_W_P.multiply(T_P_O)

    pose_w = object_reference_terms._pose_w_in_frame(
        T_W_P.to_tensor(torch.device("cpu")).repeat(2, 1), T_F_O=(*T_P_O.position_xyz, *T_P_O.rotation_xyzw)
    )
    expected = torch.tensor([[*T_W_O.position_xyz, *T_W_O.rotation_xyzw]]).repeat(2, 1)
    assert torch.allclose(pose_w, expected, atol=1e-6), (pose_w, expected)

    env_origins = torch.tensor([[0.0, 0.0, 0.0], [2.0, -1.0, 0.0]])
    pose_w = object_reference_terms._pose_w_in_env(env_origins, T_E_O=(*T_W_O.position_xyz, *T_W_O.rotation_xyzw))
    assert torch.allclose(pose_w[:, :3], env_origins + torch.tensor(T_W_O.position_xyz))
    assert torch.allclose(pose_w[:, 3:], torch.tensor(T_W_O.rotation_xyzw).repeat(2, 1))
    return True


def test_object_reference_poses():
    assert run_function_with_persistent_simulation_app(_test_object_reference_poses)
