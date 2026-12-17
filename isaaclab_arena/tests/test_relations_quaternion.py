# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import math
import torch

import pytest

from isaaclab_arena_relations.utils import quaternion
from isaaclab_arena_relations.utils.pose import Pose

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
"""Devices to compare on."""

TIE_AND_HALF_TURN_QUATERNIONS_XYZW = [
    (0.0, 0.0, 0.0, 1.0),
    (1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),
    (0.5, -0.5, 0.5, 0.5),
    (-0.5, 0.5, 0.5, 0.5),
    (math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0),
    (0.0, -math.sqrt(0.5), 0.0, math.sqrt(0.5)),
]
"""Quaternions with zero or equal-magnitude components, where quat_from_matrix must pick the same sign as Isaac Lab."""


def _random_tensor(seed: int, *shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def _unit_quaternions() -> torch.Tensor:
    random_quaternions = _random_tensor(0, 256, 4)
    random_quaternions = random_quaternions / random_quaternions.norm(dim=-1, keepdim=True)
    return torch.cat((random_quaternions, torch.tensor(TIE_AND_HALF_TURN_QUATERNIONS_XYZW, dtype=torch.float64)))


def _assert_batch_and_single_row_match(function, lab_function, *inputs: torch.Tensor):
    torch.testing.assert_close(function(*inputs), lab_function(*inputs))
    first_rows = [value[0] for value in inputs]
    torch.testing.assert_close(function(*first_rows), lab_function(*first_rows))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", DEVICES)
def test_quaternion_math_matches_isaac_lab(device, dtype):
    import isaaclab.utils.math as lab_math

    q_W_A = _unit_quaternions().to(device=device, dtype=dtype)
    q_W_B = q_W_A.roll(1, dims=0)
    count = q_W_A.shape[0]
    vectors = _random_tensor(1, count, 3).to(device=device, dtype=dtype)
    t_W_A = _random_tensor(2, count, 3).to(device=device, dtype=dtype)
    t_W_B = _random_tensor(3, count, 3).to(device=device, dtype=dtype)
    roll, pitch, yaw = (4.0 * _random_tensor(4, count, 3)).to(device=device, dtype=dtype).unbind(-1)
    scales = torch.linspace(0.5, 2.0, count, device=device, dtype=dtype).unsqueeze(-1)

    # matrix_from_quat scales a quaternion to unit norm first.
    _assert_batch_and_single_row_match(quaternion.matrix_from_quat, lab_math.matrix_from_quat, q_W_A * scales)
    rotations = lab_math.matrix_from_quat(q_W_A)
    _assert_batch_and_single_row_match(quaternion.quat_from_matrix, lab_math.quat_from_matrix, rotations)
    _assert_batch_and_single_row_match(quaternion.quat_mul, lab_math.quat_mul, q_W_A, q_W_B)
    _assert_batch_and_single_row_match(quaternion.quat_apply, lab_math.quat_apply, q_W_A, vectors)
    _assert_batch_and_single_row_match(quaternion.quat_from_euler_xyz, lab_math.quat_from_euler_xyz, roll, pitch, yaw)
    _assert_batch_and_single_row_match(
        quaternion.subtract_frame_transforms, lab_math.subtract_frame_transforms, t_W_A, q_W_A, t_W_B, q_W_B
    )


@pytest.mark.parametrize("device", DEVICES)
def test_pose_to_transform_matrix_matches_isaac_lab(device):
    import isaaclab.utils.math as lab_math

    pose = Pose(position_xyz=(0.1, -0.2, 0.3), rotation_xyzw=(-0.5, 0.5, 0.5, 0.5))
    expected = lab_math.make_pose(
        torch.tensor(pose.position_xyz, device=device),
        lab_math.matrix_from_quat(torch.tensor(pose.rotation_xyzw, device=device)),
    )
    torch.testing.assert_close(pose.to_transform_matrix(device), expected)


@pytest.mark.parametrize("device", DEVICES)
def test_quat_apply_broadcasts_one_quaternion_over_vectors(device):
    q_A_B = _unit_quaternions()[0].to(device)
    vectors_B = _random_tensor(1, 5, 3).to(device)
    expected = quaternion.quat_apply(q_A_B.expand(5, 4), vectors_B)
    torch.testing.assert_close(quaternion.quat_apply(q_A_B, vectors_B), expected)


def test_quat_from_matrix_has_finite_gradients_at_tie_and_half_turn_quaternions():
    q_A_B = torch.tensor(TIE_AND_HALF_TURN_QUATERNIONS_XYZW, dtype=torch.float64, requires_grad=True)
    quaternion.quat_from_matrix(quaternion.matrix_from_quat(q_A_B)).sum().backward()
    assert torch.isfinite(q_A_B.grad).all()


@pytest.mark.parametrize("device", DEVICES)
def test_quat_from_matrix_returns_nan_like_isaac_lab_for_non_rotations(device):
    import isaaclab.utils.math as lab_math

    R_A_B = lab_math.matrix_from_quat(_unit_quaternions().to(device))
    for not_rotations in (2.0 * R_A_B, torch.zeros_like(R_A_B)):
        q_A_B = quaternion.quat_from_matrix(not_rotations)
        assert torch.isnan(q_A_B).all()
        torch.testing.assert_close(q_A_B, lab_math.quat_from_matrix(not_rotations), equal_nan=True)


def test_quat_from_matrix_rejects_matrices_that_are_not_3x3():
    with pytest.raises(AssertionError, match="shape"):
        quaternion.quat_from_matrix(torch.eye(4))


def test_pose_to_transform_matrix_keeps_float64_position():
    t_A_B = torch.tensor((1.0000000005, 0.0, 0.0), dtype=torch.float64)
    T_A_B = Pose(position_xyz=tuple(t_A_B.numpy())).to_transform_matrix("cpu")
    torch.testing.assert_close(T_A_B[:3, 3], t_A_B, rtol=0, atol=0)


def test_pose_to_transform_matrix_keeps_rotation_for_integer_position():
    pose = Pose(position_xyz=(1, 2, 3), rotation_xyzw=(0.0, 0.0, math.sin(math.pi / 8), math.cos(math.pi / 8)))
    T_A_B = pose.to_transform_matrix("cpu")
    assert T_A_B.dtype == torch.get_default_dtype()
    torch.testing.assert_close(T_A_B[:3, :3], quaternion.matrix_from_quat(torch.tensor(pose.rotation_xyzw)))
    torch.testing.assert_close(T_A_B[:3, 3], torch.tensor((1.0, 2.0, 3.0)))
