# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Protocol for objects with queryable collision geometry."""

from __future__ import annotations

import trimesh
from collections.abc import Hashable, Sequence
from typing import Protocol

from isaaclab_arena_relations.collision_mode import CollisionMode
from isaaclab_arena_relations.utils.bounding_box import AxisAlignedBoundingBox
from isaaclab_arena_relations.utils.pose import Pose, PosePerEnv, PoseRange


class CollisionMeshSource(Hashable, Protocol):
    """Collision geometry that several objects can share, such as one USD file at one scale.

    Sources that compare equal load the same mesh, so the solver loads and caches each one once. Loading raises
    ValueError for geometry that cannot be used, which the solver remembers, and OSError for a failed read, which a
    later load retries.
    """

    def load_mesh(self, excluded_prim_paths: Sequence[str]) -> trimesh.Trimesh | None:
        """Load the mesh without the given prim subtrees.

        Args:
            excluded_prim_paths: Paths of the subtrees the mesh leaves out, in the source's own terms.
        """
        raise NotImplementedError


class CollisionObject(Protocol):
    """Object the collision solver can query for pose, bounds, and mesh."""

    name: str
    collision_mode: CollisionMode | None
    repair_collision_mesh_non_watertight: bool

    @property
    def is_anchor(self) -> bool:
        raise NotImplementedError

    def get_initial_pose(self) -> Pose | PoseRange | PosePerEnv | None:
        raise NotImplementedError

    def get_bounding_box(self) -> AxisAlignedBoundingBox:
        raise NotImplementedError

    def get_world_bounding_box(self) -> AxisAlignedBoundingBox:
        raise NotImplementedError

    def get_collision_mesh(self) -> trimesh.Trimesh | None:
        raise NotImplementedError

    def get_collision_mesh_source(self) -> CollisionMeshSource | None:
        raise NotImplementedError
