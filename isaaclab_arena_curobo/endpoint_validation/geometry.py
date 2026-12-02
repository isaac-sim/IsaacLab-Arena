# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Collision geometry in live rigid-body frames, including Fabric-only articulation poses."""

from __future__ import annotations

import numpy as np
import trimesh
from dataclasses import dataclass

from isaaclab_arena_curobo.endpoint_validation.config import pose_to_matrix


def as_numpy(value) -> np.ndarray:
    """Copy an Isaac Lab or torch array to a NumPy array."""
    value = getattr(value, "torch", value)
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().copy()
    if hasattr(value, "numpy"):
        return value.numpy().copy()
    return np.asarray(value).copy()


def rigid_part(transform: np.ndarray) -> np.ndarray:
    """Strip positive scale from an authored body transform without scaling its translation."""
    u, _, vt = np.linalg.svd(transform[:3, :3])
    rotation = u @ vt
    assert np.linalg.det(rotation) > 0, "Reflected rigid bodies are unsupported."
    result = transform.copy()
    result[:3, :3] = rotation
    return result


def belongs_to(path: str, root: str) -> bool:
    """Test prim ancestry with path-component boundaries."""
    return path == root or path.startswith(root + "/")


@dataclass
class CollisionPiece:
    path: str
    mesh_B: trimesh.Trimesh
    """Mesh in live body frame B, with authored geometry scale baked into its vertices."""
    T_W_B: np.ndarray
    body_path: str | None
    approximation: str

    def mesh_world(self) -> trimesh.Trimesh:
        """Return this collision piece in simulation world coordinates."""
        mesh_W = self.mesh_B.copy()
        mesh_W.apply_transform(self.T_W_B)
        return mesh_W


def live_body_transforms(env) -> dict[str, np.ndarray]:
    """Read every managed rigid body's current pose rather than stale USD transforms."""
    from pxr import Usd, UsdPhysics

    result = {}
    for asset in env.scene.articulations.values():
        root = env.sim.stage.GetPrimAtPath(asset.root_physx_view.prim_paths[0])
        bodies = [p for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        for name, pose in zip(asset.body_names, as_numpy(asset.data.body_pose_w)[0], strict=True):
            matches = [p for p in bodies if p.GetName() == name]
            assert len(matches) == 1, f"Ambiguous or missing live body {name} under {root.GetPath()}"
            result[str(matches[0].GetPath())] = pose_to_matrix(pose.tolist())
    for asset in env.scene.rigid_objects.values():
        result[asset.root_physx_view.prim_paths[0]] = pose_to_matrix(as_numpy(asset.data.root_pose_w)[0].tolist())
    return result


def extract_live_collision_pieces(env) -> list[CollisionPiece]:
    """Extract enabled colliders in env_0; unsupported analytic shapes use declared conservative boxes."""
    from pxr import Usd, UsdGeom, UsdPhysics

    from isaaclab_arena.utils.usd.helpers import extract_trimesh_from_prim

    stage = env.sim.stage
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    live = live_body_transforms(env)
    pieces = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0"), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Boundable):
            continue
        # Some assets author collision on a grouping Xform (including the DROID finger pads).
        # Include its descendant shapes conservatively, with a child's explicit setting taking precedence.
        collision_prim = prim
        while collision_prim and not collision_prim.HasAPI(UsdPhysics.CollisionAPI):
            collision_prim = collision_prim.GetParent()
        if not collision_prim:
            continue
        if UsdPhysics.CollisionAPI(collision_prim).GetCollisionEnabledAttr().Get() is False:
            continue
        path = str(prim.GetPath())
        approximation = "authored_mesh"
        if prim.IsA(UsdGeom.Mesh):
            mesh_P = extract_trimesh_from_prim(stage, path)
        elif prim.IsA(UsdGeom.Cube):
            mesh_P = trimesh.creation.box(extents=[UsdGeom.Cube(prim).GetSizeAttr().Get()] * 3)
            approximation = "analytic_cube"
        else:
            boundable = UsdGeom.Boundable(prim)
            assert boundable, f"Unsupported collision prim: {path}"
            extent = UsdGeom.Boundable.ComputeExtentFromPlugins(boundable, Usd.TimeCode.Default())
            assert extent is not None, f"Cannot bound collision prim: {path}"
            bounds_P = np.asarray(extent)
            mesh_P = trimesh.creation.box(extents=bounds_P[1] - bounds_P[0])
            mesh_P.apply_translation(bounds_P.mean(axis=0))
            approximation = "conservative_analytic_box"
        T_W_P = np.asarray(cache.GetLocalToWorldTransform(prim)).T
        body = prim
        while body:
            if (
                body.HasAPI(UsdPhysics.RigidBodyAPI)
                and UsdPhysics.RigidBodyAPI(body).GetRigidBodyEnabledAttr().Get() is not False
            ):
                break
            body = body.GetParent()
        body_path = str(body.GetPath()) if body else None
        T_W_B = np.eye(4)
        T_B_P = T_W_P
        if body_path:
            if body_path not in live and hasattr(env.sim, "physics_manager"):
                # Background rigid bodies may have reset views without scene.rigid_objects entries.
                view = env.sim.physics_manager.get_physics_sim_view().create_rigid_body_view(body_path)
                assert view.count == 1, f"No unique live physics body for {body_path}"
                live[body_path] = pose_to_matrix(as_numpy(view.get_transforms())[0].tolist())
            assert body_path in live, f"No live pose for collision body {body_path}; refusing stale USD geometry."
            authored_T_W_B = rigid_part(np.asarray(cache.GetLocalToWorldTransform(body)).T)
            T_B_P = np.linalg.inv(authored_T_W_B) @ T_W_P
            T_W_B = live[body_path]
        mesh_P.apply_transform(T_B_P)
        assert len(mesh_P.faces) and np.isfinite(mesh_P.vertices).all(), f"Invalid collision mesh: {path}"
        pieces.append(CollisionPiece(path, mesh_P, T_W_B, body_path, approximation))
    assert pieces, "No enabled collision geometry found."
    return pieces
