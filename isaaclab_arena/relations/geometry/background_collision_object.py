# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Builds the fixed collision obstacle that stands for an Arena scene's background geometry."""

from __future__ import annotations

import trimesh
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING

from isaaclab_arena_relations.collision_mode import CollisionMode
from isaaclab_arena_relations.geometry.fixed_collision_object import FixedCollisionObject
from isaaclab_arena_relations.utils.pose import Pose
from isaaclab_arena_relations.utils.trimesh import mesh_in_world_frame

if TYPE_CHECKING:
    from isaaclab_arena_relations.geometry.collision_object import CollisionObject


def make_fixed_collision_objects(
    objects: Sequence[CollisionObject],
    excluded_prim_paths_by_object: Mapping[CollisionObject, Collection[str]] | None = None,
) -> list[CollisionObject]:
    """Combine the objects' collision meshes into one FixedCollisionObject.

    Objects in BBOX mode or without an extractable mesh are returned unchanged.
    Background mesh extraction failures are errors.

    Args:
        objects: Fixed collision objects to aggregate.
        excluded_prim_paths_by_object: USD prim subtrees omitted from individual objects'
            extracted meshes, keyed by source object.
    """
    from isaaclab_arena.assets.background import Background

    mesh, skipped_objects = _combine_fixed_meshes(objects, excluded_prim_paths_by_object)
    collision_objects: list[CollisionObject] = []
    if mesh is not None:
        collision_objects.append(FixedCollisionObject(mesh))
    if skipped_objects:
        aabb_fallback_objects = [obj for obj in skipped_objects if not isinstance(obj, Background)]
        bbox_backgrounds = [
            obj for obj in skipped_objects if isinstance(obj, Background) and obj.collision_mode == CollisionMode.BBOX
        ]
        skipped_backgrounds = [
            obj for obj in skipped_objects if isinstance(obj, Background) and obj.collision_mode != CollisionMode.BBOX
        ]
        assert not bbox_backgrounds, (
            "Whole-scene Background assets cannot use explicit BBOX collision because their AABBs span the full scene: "
            f"{[obj.name for obj in bbox_backgrounds]}."
        )
        assert not skipped_backgrounds, (
            "Cannot build background collision mesh; mesh extraction failed for whole-scene Background assets "
            f"{[obj.name for obj in skipped_backgrounds]}."
        )
        if aabb_fallback_objects:
            print(
                "Fixed collision mesh extraction failed for "
                f"{[obj.name for obj in aabb_fallback_objects]}; keeping them as individual AABB collision obstacles."
            )
            collision_objects.extend(aabb_fallback_objects)
    return collision_objects


def _combine_fixed_meshes(
    objects: Sequence[CollisionObject],
    excluded_prim_paths_by_object: Mapping[CollisionObject, Collection[str]] | None = None,
) -> tuple[trimesh.Trimesh | None, list[CollisionObject]]:
    from isaaclab_arena.assets.background import Background
    from isaaclab_arena_relations.geometry.warp_mesh_manager import WarpMeshAndSphereCache

    manager = WarpMeshAndSphereCache(device="cpu")
    excluded_prim_paths_by_object = excluded_prim_paths_by_object or {}
    meshes = []
    skipped_objects = []
    for obj in objects:
        if obj.collision_mode == CollisionMode.BBOX:
            skipped_objects.append(obj)
            continue
        excluded_prim_paths = excluded_prim_paths_by_object.get(obj, ())
        if isinstance(obj, Background):
            try:
                mesh = manager.get_collision_mesh_or_raise(obj, excluded_prim_paths=excluded_prim_paths)
            except (OSError, ValueError):
                skipped_objects.append(obj)
                continue
            if mesh is None:
                continue
        else:
            mesh = manager.get_collision_mesh(obj, excluded_prim_paths=excluded_prim_paths)
        if mesh is None:
            skipped_objects.append(obj)
            continue
        pose = obj.get_initial_pose()
        if pose is None and isinstance(obj, Background):
            pose = Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0))
        assert isinstance(pose, Pose), f"Fixed collision object '{obj.name}' must have a fixed Pose."
        meshes.append(mesh_in_world_frame(mesh, pose))
    if not meshes:
        return None, skipped_objects
    return trimesh.util.concatenate(meshes), skipped_objects
