# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Checks for endpoint evidence that must not accept invalid poses or incomplete contact checks."""

import json
import numpy as np
import trimesh
from types import SimpleNamespace

import pytest

from isaaclab_arena_curobo.endpoint_validation.config import load_endpoint_config, matrix_to_pose, pose_to_matrix
from isaaclab_arena_curobo.endpoint_validation.geometry import belongs_to, rigid_part
from isaaclab_arena_curobo.endpoint_validation.report import write_report


def test_pose_transform_preserves_offset_under_rotation():
    T_W_O = pose_to_matrix([1, 2, 3, 0, 0, 2**-0.5, 2**-0.5])
    T_O_S = pose_to_matrix([0.1, 0, 0, 0, 0, 0, 1])
    np.testing.assert_allclose((T_W_O @ T_O_S)[:3, 3], [1, 2.1, 3])
    np.testing.assert_allclose(pose_to_matrix(matrix_to_pose(T_W_O)), T_W_O, atol=1e-12)


@pytest.mark.parametrize("pose", [[0] * 7, [0, 0, 0, 0, 0, 0, 2], [float("nan"), 0, 0, 0, 0, 0, 1]])
def test_invalid_pose_is_rejected(pose):
    with pytest.raises(AssertionError):
        pose_to_matrix(pose)


def test_live_geometry_keeps_authored_scale_when_body_moves():
    T_W_B = pose_to_matrix([1, 2, 3, 0, 0, 2**-0.5, 2**-0.5])
    authored = T_W_B @ np.diag([2, 3, 4, 1])
    live_T_W_B = pose_to_matrix([4, 5, 6, 0, 0, 0, 1])
    T_B_P = np.linalg.inv(rigid_part(authored)) @ authored
    point_W = live_T_W_B @ T_B_P @ [1, 1, 1, 1]
    np.testing.assert_allclose(point_W, [6, 8, 10, 1])
    assert belongs_to("/World/cup/mesh", "/World/cup")
    assert not belongs_to("/World/cupboard/mesh", "/World/cup")


def test_endpoint_requires_both_pads_and_rejects_world_penetration():
    pytest.importorskip("fcl")
    from isaaclab_arena_curobo.endpoint_validation.collision import check_mesh_endpoint, collision_manager

    cfg = SimpleNamespace(
        finger_pad_patterns=["left", "right"],
        world_penetration_tolerance_m=0.0001,
        pad_penetration_tolerance_m=0.001,
        pad_distance_tolerance_m=0.0001,
    )
    target = trimesh.creation.box(extents=[0.02, 0.02, 0.02])
    pad = trimesh.creation.box(extents=[0.01, 0.01, 0.01])
    T_W_left = np.eye(4)
    T_W_left[0, 3] = -0.0149
    T_W_right = np.eye(4)
    T_W_right[0, 3] = 0.0149
    robot = [("left", pad, T_W_left), ("right", pad, T_W_right)]
    obstacle = trimesh.creation.box(extents=[0.02, 0.02, 0.02])
    obstacle.apply_translation([1, 0, 0])
    world = collision_manager([("fixture", obstacle)])
    assert check_mesh_endpoint(robot, target, np.eye(4), world, cfg)["passed"]
    assert not check_mesh_endpoint(robot[:1], target, np.eye(4), world, cfg)["passed"]
    assert not check_mesh_endpoint(robot + [("palm", pad, T_W_left)], target, np.eye(4), world, cfg)["passed"]
    obstacle.apply_translation([-0.98, 0, 0])
    world = collision_manager([("fixture", obstacle)])
    assert not check_mesh_endpoint(robot, target, np.eye(4), world, cfg)["passed"]
    cfg.finger_pad_patterns = ["left", "left|right"]
    with pytest.raises(AssertionError, match="overlap"):
        check_mesh_endpoint(robot, target, np.eye(4), world, cfg)


def test_disabled_body_uses_static_geometry_but_unmanaged_dynamic_body_is_rejected():
    from pxr import Usd, UsdGeom, UsdPhysics

    from isaaclab_arena_curobo.endpoint_validation.geometry import extract_live_collision_pieces

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/envs/env_0")
    body = UsdGeom.Xform.Define(stage, "/World/envs/env_0/fixture")
    body.AddTranslateOp().Set((1, 2, 3))
    UsdPhysics.CollisionAPI.Apply(body.GetPrim())
    rigid = UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    rigid.CreateRigidBodyEnabledAttr(False)
    cube = UsdGeom.Cube.Define(stage, "/World/envs/env_0/fixture/cube")
    cube.CreateSizeAttr(0.1)
    env = SimpleNamespace(sim=SimpleNamespace(stage=stage), scene=SimpleNamespace(articulations={}, rigid_objects={}))
    pieces = extract_live_collision_pieces(env)
    assert len(pieces) == 1 and pieces[0].body_path is None
    np.testing.assert_allclose(pieces[0].mesh_world().centroid, [1, 2, 3])
    rigid.GetRigidBodyEnabledAttr().Set(True)
    with pytest.raises(AssertionError, match="No live pose"):
        extract_live_collision_pieces(env)


def test_request_load_and_report_escape(tmp_path):
    request = {
        "object_name": "cup",
        "tool_body": "base_link",
        "finger_pad_patterns": ["left", "right"],
        "grasps": [{"name": "handle", "pose_O_tool": [0, 0, 0, 0, 0, 0, 1], "joint_positions": {"finger": 0.2}}],
        "goal_poses_W": [[1, 2, 3, 0, 0, 0, 1]],
    }
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request))
    assert load_endpoint_config(path).grasps[0].name == "handle"
    result = {"status": "not_found", "accepted": False, "error": "<script>alert(1)</script>"}
    write_report(tmp_path, result)
    assert json.loads((tmp_path / "result.json").read_text()) == result
    assert "<script>" not in (tmp_path / "index.html").read_text()
    request["grasps"] = []
    path.write_text(json.dumps(request))
    with pytest.raises(AssertionError, match="at least one grasp"):
        load_endpoint_config(path)
