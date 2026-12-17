# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Collision-only obstacle for fixed scene geometry, given as one world-frame mesh."""

from __future__ import annotations

import trimesh
from typing import TYPE_CHECKING

from isaaclab_arena_relations.collision_mode import CollisionMode
from isaaclab_arena_relations.utils.bounding_box import AxisAlignedBoundingBox
from isaaclab_arena_relations.utils.pose import Pose
from isaaclab_arena_relations.utils.trimesh import bounding_box_from_mesh

if TYPE_CHECKING:
    from isaaclab_arena_relations.relations import RelationBase


class FixedCollisionObject:
    """Collision-only obstacle wrapping a single world-frame mesh with an identity pose."""

    def __init__(
        self,
        mesh: trimesh.Trimesh,
        name: str = "fixed_collision_mesh",
    ) -> None:
        self.name = name
        self.collision_mode = CollisionMode.MESH
        # Whole-scene fixed meshes should use raw geometry rather than convex-hull repair.
        self.repair_collision_mesh_non_watertight = False
        self._pose = Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0))
        self._mesh = mesh
        self._bounding_box = bounding_box_from_mesh(self._mesh)

    @property
    def is_anchor(self) -> bool:
        """Return False; this collision-only object is not a relation anchor."""
        return False

    def get_relations(self) -> list[RelationBase]:
        """Return no relations; this object is collision-only."""
        return []

    def get_spatial_relations(self) -> list[RelationBase]:
        """Return no spatial relations; the object is collision-only."""
        return []

    def get_initial_pose(self) -> Pose:
        """Return identity pose because the mesh is already baked into world coordinates."""
        return self._pose

    def get_bounding_box(self) -> AxisAlignedBoundingBox:
        """Return the mesh bounds; identical to the world bounds since the mesh is in world frame."""
        return self._bounding_box

    def get_world_bounding_box(self) -> AxisAlignedBoundingBox:
        """Return the mesh bounds in world frame."""
        return self._bounding_box

    def get_collision_mesh(self) -> trimesh.Trimesh:
        """Return the mesh in world coordinates."""
        return self._mesh

    def get_collision_mesh_source(self) -> None:
        """Return None; the mesh is held directly rather than loaded from a shared source."""
