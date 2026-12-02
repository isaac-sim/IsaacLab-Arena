# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Inputs and frame conversions for sampled pick-and-place endpoint checks."""

from __future__ import annotations

import json
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from scipy.spatial.transform import Rotation


def pose_to_matrix(pose: list[float]) -> np.ndarray:
    """Convert an xyz/xyzw pose to an active target-source transform."""
    values = np.asarray(pose, dtype=float)
    assert values.shape == (7,) and np.isfinite(values).all(), "Pose must contain seven finite values."
    assert np.isclose(np.linalg.norm(values[3:]), 1.0, atol=1e-4), "Pose quaternion must be normalized."
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(values[3:]).as_matrix()
    transform[:3, 3] = values[:3]
    return transform


def matrix_to_pose(transform: np.ndarray) -> list[float]:
    """Convert an active rigid transform to xyz/xyzw."""
    return transform[:3, 3].tolist() + Rotation.from_matrix(transform[:3, :3]).as_quat().tolist()


@dataclass
class GraspCandidate:
    """Object-relative tool pose and the gripper configuration used at both endpoints."""

    name: str
    pose_O_tool: list[float]
    """Tool frame S in object frame O, as xyz/xyzw."""
    joint_positions: dict[str, float]
    """Locked gripper joints, in radians or metres as appropriate for each joint."""


@dataclass
class EndpointValidationCfg:
    """Finite search inputs; destination poses are explicit, not inferred from task success predicates."""

    object_name: str
    tool_body: str
    finger_pad_patterns: list[str]
    """Regexes matching each required finger pad's collision prim path; every pattern must match."""
    grasps: list[GraspCandidate]
    goal_poses_W: list[list[float]]
    """Object destination poses in simulation world W, as xyz/xyzw."""
    robot_name: str = "robot"
    settle_time_s: float = 2.0
    linear_speed_limit: float = 0.1
    angular_speed_limit: float = 0.1
    position_tolerance_m: float = 0.002
    rotation_tolerance_rad: float = 0.03
    pad_distance_tolerance_m: float = 0.0001
    pad_penetration_tolerance_m: float = 0.001
    world_penetration_tolerance_m: float = 0.0001
    num_seeds: int = 32
    return_seeds: int = 4
    camera_views: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    """Optional start/end camera eye_W and target_W overrides."""


def load_endpoint_config(path: Path) -> EndpointValidationCfg:
    """Load and validate a JSON search request."""
    data = json.loads(path.read_text())
    data["grasps"] = [GraspCandidate(**entry) for entry in data["grasps"]]
    cfg = EndpointValidationCfg(**data)
    assert cfg.grasps and cfg.goal_poses_W, "Supply at least one grasp and one destination pose."
    assert len(cfg.finger_pad_patterns) >= 2, "Specify at least two required finger pads."
    assert len({g.name for g in cfg.grasps}) == len(cfg.grasps), "Grasp names must be unique."
    for grasp in cfg.grasps:
        pose_to_matrix(grasp.pose_O_tool)
        assert grasp.joint_positions and np.isfinite(list(grasp.joint_positions.values())).all()
    for pose in cfg.goal_poses_W:
        pose_to_matrix(pose)
    assert 0 < cfg.return_seeds <= cfg.num_seeds
    assert np.isfinite(cfg.settle_time_s) and cfg.settle_time_s > 0
    for name in (
        "linear_speed_limit",
        "angular_speed_limit",
        "position_tolerance_m",
        "rotation_tolerance_rad",
        "pad_distance_tolerance_m",
        "pad_penetration_tolerance_m",
        "world_penetration_tolerance_m",
    ):
        assert np.isfinite(getattr(cfg, name)) and getattr(cfg, name) >= 0, name
    return cfg
