# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Import-light cuRobo frame and grasp-pose helpers shared across the env-coupled and sim-free paths."""

from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils

from isaaclab_arena.utils.device import resolve_cuda_device
from isaaclab_arena.utils.pose import Pose

# Top-down grasp orientation (gripper approach axis pointing -Z) in the robot base frame, (x, y, z, w).
DOWN_FACING_QUAT_XYZW = (0.0, 1.0, 0.0, 0.0)


def world_pose_to_robot_frame(
    pos_w: torch.Tensor,
    quat_w_xyzw: torch.Tensor,
    robot_base_pos_w: torch.Tensor,
    robot_base_quat_w_xyzw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Re-express a world-frame pose in the robot base frame.

    Frames: W = world, R = robot base, O = object. Returns ``(t_R_O, q_R_O_xyzw)``. All inputs are
    tensors; the robot-base inputs are the base pose in world frame.
    """
    R_R_W = math_utils.matrix_from_quat(robot_base_quat_w_xyzw.unsqueeze(0))[0].T
    q_R_W_xyzw = math_utils.quat_inv(robot_base_quat_w_xyzw.unsqueeze(0))[0]
    t_R_O = (R_R_W @ (pos_w - robot_base_pos_w).unsqueeze(-1)).squeeze(-1)
    q_R_O_xyzw = math_utils.quat_mul(q_R_W_xyzw.unsqueeze(0), quat_w_xyzw.unsqueeze(0))[0]
    return t_R_O, q_R_O_xyzw


def top_down_grasp_matrix(
    t_R_O: torch.Tensor,
    q_R_O_xyzw: torch.Tensor,
    grasp_z_offset: float = 0.02,
    align_yaw_to_object: bool = True,
) -> torch.Tensor:
    """Top-down grasp pose at an object, in the robot base frame, as a 4x4 transform.

    Takes the object's pose(in the robot base frame), lifts the target by ``grasp_z_offset``, and
    faces the gripper down; when ``align_yaw_to_object`` it also spins the grasp about the vertical axis to
    match the object's yaw, folded into [-pi/2, pi/2] to stay within the wrist joint limits. Device/dtype follow ``t_R_O``.
    """
    device = t_R_O.device
    t_R_O = t_R_O.clone()
    # uplift by z offset
    t_R_O[2] += grasp_z_offset

    R_down = math_utils.matrix_from_quat(
        torch.tensor(DOWN_FACING_QUAT_XYZW, dtype=torch.float32, device=device).unsqueeze(0)
    )[0]
    # Useful for asymmetric objects to align the grasp with the object's yaw
    if align_yaw_to_object:
        R_R_O = math_utils.matrix_from_quat(q_R_O_xyzw.unsqueeze(0))[0]
        yaw = torch.atan2(R_R_O[1, 0], R_R_O[0, 0])
        yaw = torch.remainder(yaw + torch.pi / 2, torch.pi) - torch.pi / 2
        cos_y, sin_y = torch.cos(yaw), torch.sin(yaw)
        R_yaw = torch.eye(3, device=device, dtype=t_R_O.dtype)
        R_yaw[0, 0], R_yaw[0, 1] = cos_y, -sin_y
        R_yaw[1, 0], R_yaw[1, 1] = sin_y, cos_y
        R_grasp = R_yaw @ R_down
    else:
        R_grasp = R_down

    q_grasp_xyzw = math_utils.quat_from_matrix(R_grasp.unsqueeze(0))[0]
    pose = Pose(position_xyz=tuple(t_R_O.tolist()), rotation_xyzw=tuple(q_grasp_xyzw.tolist()))
    return pose.to_transform_matrix(device)


def top_down_grasp_pose_from_world_poses(
    object_pos_w: tuple[float, float, float],
    object_quat_w_xyzw: tuple[float, float, float, float],
    robot_base_pos_w: tuple[float, float, float],
    robot_base_quat_w_xyzw: tuple[float, float, float, float],
    grasp_z_offset: float = 0.02,
    align_yaw_to_object: bool = True,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Top-down grasp pose at an object's center, in the robot base frame, as a 4x4 transform."""
    dev = resolve_cuda_device(device)
    # Pure-math computation of the object pose in the robot base frame
    t_W_O = torch.tensor(object_pos_w, dtype=torch.float32, device=dev)
    q_W_O_xyzw = torch.tensor(object_quat_w_xyzw, dtype=torch.float32, device=dev)
    t_W_R = torch.tensor(robot_base_pos_w, dtype=torch.float32, device=dev)
    q_W_R_xyzw = torch.tensor(robot_base_quat_w_xyzw, dtype=torch.float32, device=dev)

    t_R_O, q_R_O_xyzw = world_pose_to_robot_frame(t_W_O, q_W_O_xyzw, t_W_R, q_W_R_xyzw)
    return top_down_grasp_matrix(t_R_O, q_R_O_xyzw, grasp_z_offset, align_yaw_to_object)


def tilt_grasp_approach_away_from_base(T_R_G: torch.Tensor, tilt_rad: float) -> torch.Tensor:
    """Lean each grasp's approach ``tilt_rad`` away from the robot base, keeping its grasp point.

    The approach stays in the vertical plane through the base and the grasp point, so a top-down grasp ends up
    with the hand above the object and pulled back toward the robot. A tilt of 0 returns the grasps unchanged.

    Args:
        T_R_G: ``(..., 4, 4)`` grasp transforms in the robot base frame R; their +z axis is the approach direction.
        tilt_rad: Angle (rad) to lean each approach away from the base.

    Returns:
        ``(..., 4, 4)`` tilted grasp transforms in R, with the grasp points of ``T_R_G``.
    """
    if tilt_rad == 0.0:
        return T_R_G.clone()
    t_R_G = T_R_G[..., :3, 3]
    # Bearing phi of the grasp point seen from above the base. u = (cos phi, sin phi, 0) is the horizontal unit
    # vector pointing from the base toward the grasp point, i.e. away from the base.
    bearing_rad = torch.atan2(t_R_G[..., 1], t_R_G[..., 0])
    # Tilt axis a = u x z = (sin phi, -cos phi, 0): horizontal and perpendicular to u. Rodrigues' formula turns a
    # vector v by theta about a into v cos(theta) + (a x v) sin(theta) + a (a . v)(1 - cos(theta)). For the
    # downward approach v = -z, a . v = 0 and a x v = u, so it becomes -z cos(theta) + u sin(theta): still in
    # the vertical plane through the base and the grasp point, theta off vertical, leaning away from the base.
    tilt_axis_R = torch.stack([torch.sin(bearing_rad), -torch.cos(bearing_rad), torch.zeros_like(bearing_rad)], dim=-1)
    tilt_angle_rad = torch.full_like(bearing_rad, tilt_rad)
    q_tilt_xyzw = math_utils.quat_from_angle_axis(tilt_angle_rad.reshape(-1), tilt_axis_R.reshape(-1, 3))
    R_tilt = math_utils.matrix_from_quat(q_tilt_xyzw).reshape(*bearing_rad.shape, 3, 3)
    # Left-multiplying turns all the grasp's axes about a, which is fixed in R. The translation is unchanged, so the
    # grasp point stays put and the hand, which sits behind it along -approach, moves up and back toward the base.
    T_R_G_tilted = T_R_G.clone()
    T_R_G_tilted[..., :3, :3] = R_tilt @ T_R_G[..., :3, :3]
    return T_R_G_tilted


def ee_link_pose_for_grasp(T_R_G: torch.Tensor, t_E_G: tuple[float, float, float]) -> torch.Tensor:
    """Return the end-effector link poses that put the grasp point on each grasp pose, keeping its orientation.

    Args:
        T_R_G: ``(..., 4, 4)`` grasp transforms in the robot base frame R.
        t_E_G: Grasp point G relative to the end-effector link E, in E (m); G shares E's axes.

    Returns:
        ``(..., 4, 4)`` end-effector link transforms ``T_R_E`` in R.
    """
    t_E_G_tensor = torch.tensor(t_E_G, dtype=T_R_G.dtype, device=T_R_G.device)
    T_R_E = T_R_G.clone()
    # T_R_E = T_R_G * T_G_E, where T_G_E only translates by -t_E_G since E and G share their axes.
    T_R_E[..., :3, 3] = T_R_G[..., :3, 3] - T_R_G[..., :3, :3] @ t_E_G_tensor
    return T_R_E
