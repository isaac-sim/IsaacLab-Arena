# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Quaternion and frame-transform math on batched tensors, with quaternions in (x, y, z, w) order.

The functions copy those of the same names in isaaclab.utils.math and return the same results. Unlike Isaac Lab's,
quat_mul broadcasts leading dimensions where Isaac Lab requires equal shapes, and parameters are named after their
frames, so keyword calls written for Isaac Lab's parameter names fail.
"""

from __future__ import annotations

import torch


def matrix_from_quat(q_A_B: torch.Tensor) -> torch.Tensor:
    """Return the rotation matrices R_A_B, shape (..., 3, 3), of quaternions q_A_B, shape (..., 4).

    A quaternion need not have unit norm: the result is the rotation of the quaternion scaled to unit norm.
    """
    x, y, z, w = q_A_B.unbind(-1)
    scale = 2.0 / (q_A_B * q_A_B).sum(-1)
    R_A_B = torch.stack(
        (
            1.0 - scale * (y * y + z * z),
            scale * (x * y - z * w),
            scale * (x * z + y * w),
            scale * (x * y + z * w),
            1.0 - scale * (x * x + z * z),
            scale * (y * z - x * w),
            scale * (x * z - y * w),
            scale * (y * z + x * w),
            1.0 - scale * (x * x + y * y),
        ),
        dim=-1,
    )
    return R_A_B.reshape(q_A_B.shape[:-1] + (3, 3))


def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
    """Return sqrt(max(x, 0)), with a zero gradient where x is not positive."""
    result = torch.zeros_like(x)
    positive = x > 0
    result[positive] = x[positive].sqrt()
    return result


def quat_from_matrix(R_A_B: torch.Tensor) -> torch.Tensor:
    """Return the unit quaternions q_A_B, shape (..., 4), of rotation matrices R_A_B, shape (..., 3, 3).

    Of the two quaternions of a rotation, it returns the one whose largest-magnitude component is positive. Rows
    that do not give a unit quaternion, such as those of scaled or singular matrices, are NaN.
    """
    assert R_A_B.shape[-2:] == (3, 3), f"Expected rotation matrices of shape (..., 3, 3), got {tuple(R_A_B.shape)}."
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = R_A_B.reshape(R_A_B.shape[:-2] + (9,)).unbind(-1)
    # Twice the magnitudes of w, x, y and z, from the diagonal.
    twice_magnitudes = _sqrt_positive_part(
        torch.stack(
            (1.0 + m00 + m11 + m22, 1.0 + m00 - m11 - m22, 1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22), dim=-1
        )
    )
    four_squares = twice_magnitudes * twice_magnitudes
    # Row c holds 4 * c * (x, y, z, w) for component c = w, x, y, z.
    scaled_candidates = torch.stack(
        (
            torch.stack((m21 - m12, m02 - m20, m10 - m01, four_squares[..., 0]), dim=-1),
            torch.stack((four_squares[..., 1], m10 + m01, m02 + m20, m21 - m12), dim=-1),
            torch.stack((m10 + m01, four_squares[..., 2], m12 + m21, m02 - m20), dim=-1),
            torch.stack((m20 + m02, m21 + m12, four_squares[..., 3], m10 - m01), dim=-1),
        ),
        dim=-2,
    )
    # Divide row c by 4 * |c|. The floor only keeps rows of small components finite; they are not selected.
    candidates = scaled_candidates / (2.0 * twice_magnitudes.clamp_min(0.1)).unsqueeze(-1)
    # The row of the largest component is the best conditioned.
    largest = twice_magnitudes.argmax(dim=-1)
    q_A_B = torch.take_along_dim(candidates, largest[..., None, None], dim=-2).squeeze(-2)
    # A rotation gives a unit quaternion. The tolerance is twice the float32 error accumulated above, as in Isaac Lab.
    is_not_rotation = (q_A_B.norm(dim=-1, keepdim=True) - 1.0).abs() > 2e-5
    return torch.where(is_not_rotation, torch.full_like(q_A_B, float("nan")), q_A_B)


def quat_mul(q_A_B: torch.Tensor, q_B_C: torch.Tensor) -> torch.Tensor:
    """Return the Hamilton products q_A_C = q_A_B * q_B_C, shape (..., 4), broadcasting leading dimensions."""
    x1, y1, z1, w1 = q_A_B.unbind(-1)
    x2, y2, z2, w2 = q_B_C.unbind(-1)
    return torch.stack(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ),
        dim=-1,
    )


def quat_apply(q_A_B: torch.Tensor, v_B: torch.Tensor) -> torch.Tensor:
    """Return v_B rotated into frame A by unit quaternions q_A_B, shape (..., 3), broadcasting leading dimensions."""
    xyz, v_B = torch.broadcast_tensors(q_A_B[..., :3], v_B)
    w = q_A_B[..., 3:]
    twice_cross = 2.0 * torch.linalg.cross(xyz, v_B, dim=-1)
    return v_B + w * twice_cross + torch.linalg.cross(xyz, twice_cross, dim=-1)


def quat_from_euler_xyz(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Return quaternions, shape (..., 4), that rotate by roll about x, then pitch about y, then yaw about z.

    All three rotations are about fixed axes, and the angles are in radians.
    """
    cr, sr = torch.cos(roll * 0.5), torch.sin(roll * 0.5)
    cp, sp = torch.cos(pitch * 0.5), torch.sin(pitch * 0.5)
    cy, sy = torch.cos(yaw * 0.5), torch.sin(yaw * 0.5)
    return torch.stack(
        (
            cy * sr * cp - sy * cr * sp,
            cy * cr * sp + sy * sr * cp,
            sy * cr * cp - cy * sr * sp,
            cy * cr * cp + sy * sr * sp,
        ),
        dim=-1,
    )


def subtract_frame_transforms(
    t_W_A: torch.Tensor, q_W_A: torch.Tensor, t_W_B: torch.Tensor, q_W_B: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the pose of frame B in frame A, T_A_B = T_W_A^-1 * T_W_B, from both poses in frame W.

    Args:
        t_W_A: Position of A's origin in W, shape (..., 3).
        q_W_A: Rotation mapping A into W, shape (..., 4).
        t_W_B: Position of B's origin in W, shape (..., 3).
        q_W_B: Rotation mapping B into W, shape (..., 4).

    Returns:
        The position t_A_B, shape (..., 3), and rotation q_A_B, shape (..., 4).
    """
    norm_squared = (q_W_A * q_W_A).sum(-1, keepdim=True).clamp_min(1e-9)
    q_A_W = torch.cat((-q_W_A[..., :3], q_W_A[..., 3:]), dim=-1) / norm_squared
    return quat_apply(q_A_W, t_W_B - t_W_A), quat_mul(q_A_W, q_W_B)
