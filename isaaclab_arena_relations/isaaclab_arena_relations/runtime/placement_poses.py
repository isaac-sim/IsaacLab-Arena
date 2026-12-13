# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Pose conversion shared by live and recorded relation placement."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab_arena_relations.relations import RotateAroundSolution, get_anchor_objects, get_relation
from isaaclab_arena_relations.utils.pose import Pose
from isaaclab_arena_relations.utils.yaw import rotate_quat_by_yaw, yaw_from_quat_xyzw

if TYPE_CHECKING:
    from isaaclab.assets import BaseArticulation, BaseRigidObject
    from isaaclab.envs import ManagerBasedEnv

    from isaaclab_arena_relations.placement_asset import PlaceableAsset
    from isaaclab_arena_relations.placement_result import PlacementResult


IDENTITY_ROTATION_XYZW = (0.0, 0.0, 0.0, 1.0)


def get_base_rotation_xyzw(asset: PlaceableAsset) -> tuple[float, float, float, float]:
    """Return an asset's RotateAroundSolution rotation, or identity."""
    rotate_marker = get_relation(asset, RotateAroundSolution)
    return rotate_marker.get_rotation_xyzw() if rotate_marker else IDENTITY_ROTATION_XYZW


def get_pose_from_layout(asset: PlaceableAsset, layout: PlacementResult) -> Pose:
    """Return an asset pose from a solved layout."""
    assert asset in layout.positions, f"Placement layout is missing non-anchor asset '{asset.name}'"
    base_rotation = get_base_rotation_xyzw(asset)
    marker_yaw = yaw_from_quat_xyzw(base_rotation)
    total_yaw = layout.orientations.get(asset, marker_yaw)
    rotation = rotate_quat_by_yaw(base_rotation, total_yaw - marker_yaw)
    return Pose(position_xyz=layout.positions[asset], rotation_xyzw=rotation)


def get_scene_root_poses_from_layout(
    assets: list[PlaceableAsset],
    result: PlacementResult,
    anchor_assets: set[PlaceableAsset] | None = None,
) -> dict[PlaceableAsset, dict[str, Pose]]:
    """Expand one solved layout into environment-local scene-root poses grouped by asset."""
    anchor_assets = set(get_anchor_objects(assets)) if anchor_assets is None else anchor_assets
    poses_by_asset: dict[PlaceableAsset, dict[str, Pose]] = {}
    scene_keys: set[str] = set()
    for asset in assets:
        if asset in anchor_assets:
            continue
        root_poses = dict(asset.layout_pose_to_scene_writes(get_pose_from_layout(asset, result)))
        assert set(root_poses) == set(
            asset.get_scene_root_keys()
        ), f"Asset '{asset.name}' must provide every owned scene root"
        duplicate_keys = scene_keys.intersection(root_poses)
        assert not duplicate_keys, f"Duplicate relation-placement scene roots: {sorted(duplicate_keys)}"
        scene_keys.update(root_poses)
        poses_by_asset[asset] = root_poses
    return poses_by_asset


def write_scene_poses_to_sim(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    poses: dict[str, torch.Tensor],
) -> None:
    """Apply environment-local root poses and zero velocities where the rigid-body mode permits."""
    for name, pose in poses.items():
        assert pose.shape == (len(env_ids), 7), f"Root poses for '{name}' must have shape (N, 7)"
    env_origins = env.scene.env_origins[env_ids]
    zero_velocity = torch.zeros((len(env_ids), 6), device=env.device)
    for name, T_E_O in poses.items():
        T_W_O = T_E_O.clone()
        T_W_O[:, :3] += env_origins
        scene_asset = env.scene[name]
        scene_asset.write_root_pose_to_sim(T_W_O, env_ids=env_ids)
        if name in env.scene.rigid_objects:
            write_root_velocity_to_sim(env, scene_asset, zero_velocity, env_ids)
        else:
            scene_asset.write_root_velocity_to_sim(zero_velocity, env_ids=env_ids)


def write_root_velocity_to_sim(
    env: ManagerBasedEnv,
    asset: BaseRigidObject | BaseArticulation,
    velocity: torch.Tensor,
    env_ids: torch.Tensor,
) -> None:
    """Write root velocities for articulations and enabled dynamic rigid instances.

    Args:
        env: Environment owning the live scene and composed USD stage.
        asset: Scene rigid object or articulation to update.
        velocity: World-frame velocities with shape ``(len(env_ids), 6)``.
        env_ids: Environment indices corresponding to the velocity rows.
    """
    # Import after SimulationApp starts: the USD helpers load pxr, which must not load before Kit.
    import warp as wp
    from isaaclab.assets import BaseRigidObject

    from isaaclab_arena_relations.utils.usd.helpers import is_enabled_dynamic_rigid_body, is_rigid_body

    if isinstance(asset, BaseRigidObject):
        # Resolve the same instances and ordering as the velocity write, independent of config regex spelling.
        view = asset.root_view
        if asset.__backend_name__ == "physx":
            view_paths = view.prim_paths
            prim_paths = [view_paths[env_id] for env_id in env_ids.tolist()]
        else:
            assert asset.__backend_name__ == "newton", f"Unsupported rigid backend: {asset.__backend_name__}"
            articulation_ids = wp.to_torch(view.articulation_ids).flatten()[env_ids].tolist()
            prim_paths = [view.model.articulation_label[index] for index in articulation_ids]
        dynamic_rows = []
        for row, prim_path in enumerate(prim_paths):
            rigid_prim = env.scene.stage.GetPrimAtPath(prim_path)
            assert rigid_prim.IsValid() and is_rigid_body(rigid_prim), f"Missing rigid body at '{prim_path}'"
            if is_enabled_dynamic_rigid_body(rigid_prim):
                dynamic_rows.append(row)
        if not dynamic_rows:
            return
        velocity = velocity[dynamic_rows]
        env_ids = env_ids[dynamic_rows]
    asset.write_root_velocity_to_sim(velocity, env_ids=env_ids)
