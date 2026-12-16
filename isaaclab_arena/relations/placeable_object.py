# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Base class for objects whose root poses the relation solver places."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from isaaclab_arena.relations.collision_mode import CollisionMode
from isaaclab_arena.relations.relations import IsAnchor, Relation, RelationBase, RequiresReachability, UnaryRelation
from isaaclab_arena.utils.bounding_box import AxisAlignedBoundingBox, quaternion_to_90_deg_z_quarters
from isaaclab_arena.utils.pose import Pose, PosePerEnv, PoseRange

if TYPE_CHECKING:
    import trimesh

    from isaaclab_arena.relations.geometry.collision_object import CollisionMeshSource


class PlaceableObject(ABC):
    """Object whose root pose the relation solver places, constrained by the relations attached to it.

    A subclass sets ``name`` and implements get_bounding_box().
    """

    name: str
    """Unique name of the object."""

    has_variants: bool = False
    """Whether the object picks one of several geometries for each environment, as an object set picks a member.

    An object with variants overrides assign_variants() and get_bounding_box_per_env().
    """

    def __init__(
        self,
        collision_mode: CollisionMode | str | None = None,
        repair_collision_mesh_non_watertight: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.initial_pose: Pose | PoseRange | PosePerEnv | None = None
        self.relations: list[RelationBase] = []
        # None delegates collision-mode selection to the solver.
        if collision_mode is not None:
            collision_mode = CollisionMode(collision_mode)
        self.collision_mode = collision_mode
        # Whether to replace a non-watertight collision mesh with its convex hull.
        self.repair_collision_mesh_non_watertight = repair_collision_mesh_non_watertight

    def add_relation(self, relation: RelationBase) -> None:
        """Attach a relation to the object."""
        self.relations.append(relation)

    def get_relations(self) -> list[RelationBase]:
        """Return all relations attached to the object."""
        return self.relations

    def get_spatial_relations(self) -> list[RelationBase]:
        """Return spatial constraints, excluding placement markers."""
        return [relation for relation in self.relations if isinstance(relation, (Relation, UnaryRelation))]

    def has_relation(self, relation_type: type[RelationBase]) -> bool:
        """Return whether the object carries a relation of the given type."""
        return any(isinstance(relation, relation_type) for relation in self.relations)

    @property
    def is_anchor(self) -> bool:
        """Return whether the object is fixed during relation solving."""
        return any(isinstance(relation, IsAnchor) for relation in self.relations)

    @property
    def requires_reachability(self) -> bool:
        """Return whether the object carries a RequiresReachability relation."""
        return any(isinstance(relation, RequiresReachability) for relation in self.relations)

    def get_initial_pose(self) -> Pose | PoseRange | PosePerEnv | None:
        """Return the configured root pose."""
        return self.initial_pose

    def set_initial_pose(self, pose: Pose | PoseRange | PosePerEnv) -> None:
        """Set the root pose: a fixed ``Pose``, a ``PoseRange`` randomized on reset, or one pose per environment.

        Args:
            pose: The root pose(s) to store.
        """
        self.initial_pose = pose

    @staticmethod
    def _collapse_pose_to_single(pose: Pose | PoseRange | PosePerEnv | None) -> Pose | None:
        """Collapse a configured pose to a single ``Pose`` for construction and bounds.

        ``PosePerEnv`` collapses to env 0, ``PoseRange`` to its midpoint, and ``None`` stays ``None``.
        """
        if pose is None:
            return None
        if isinstance(pose, PosePerEnv):
            return pose.poses[0]
        if isinstance(pose, PoseRange):
            return pose.get_midpoint()
        return pose

    def _get_initial_pose_as_pose(self) -> Pose | None:
        """Return the resolved root pose (relation- or reference-derived) as a single ``Pose``."""
        return self._collapse_pose_to_single(self.get_initial_pose())

    @abstractmethod
    def get_bounding_box(self) -> AxisAlignedBoundingBox:
        """Return root-relative axis-aligned bounds."""

    def assign_variants(self, num_envs: int, variant_seed: int | None = None) -> None:
        """Assign one geometry to each environment; an object without variants has none to assign.

        The placer calls this before every solve, and a placement pool passes a new seed for each refill. A later
        call with the same num_envs must keep the first assignment, because the pool keeps layouts solved for it.

        Args:
            num_envs: Number of environments.
            variant_seed: Seed for a random assignment, or None for an unseeded one.
        """

    def get_bounding_box_per_env(self, num_envs: int) -> AxisAlignedBoundingBox:
        """Return root-relative bounds with one row per environment, of shape (num_envs, 3).

        An object without variants repeats its bounds in every row. One with variants needs
        assign_variants(num_envs) first.

        Args:
            num_envs: Number of environments.
        """
        bounding_box = self.get_bounding_box()
        return AxisAlignedBoundingBox(
            min_point=bounding_box.min_point.expand(num_envs, 3),
            max_point=bounding_box.max_point.expand(num_envs, 3),
        )

    def get_bounding_box_rotation(self) -> tuple[float, float, float, float]:
        """Return the XYZW rotation from bounding-box axes to environment axes.

        Unset, ranged and per-environment poses use identity.
        """
        pose = self.get_initial_pose()
        return pose.rotation_xyzw if isinstance(pose, Pose) else (0.0, 0.0, 0.0, 1.0)

    def get_world_bounding_box(self) -> AxisAlignedBoundingBox:
        """Return environment-aligned bounds at the fixed root position.

        The bounding-box rotation must be a quarter-turn about Z.
        Unset, ranged, and per-environment poses leave the root-relative bounds unchanged.
        """
        bounding_box = self.get_bounding_box()
        initial_pose = self.get_initial_pose()
        if not isinstance(initial_pose, Pose):
            return bounding_box
        quarters = quaternion_to_90_deg_z_quarters(self.get_bounding_box_rotation())
        return bounding_box.rotated_90_around_z(quarters).translated(initial_pose.position_xyz)

    def get_collision_mesh(self) -> trimesh.Trimesh | None:
        """Return this object's collision mesh, or ``None`` to fall back to the axis-aligned bounds.

        Concrete (not abstract) so objects without a mesh simply keep the ``None`` default.
        """

    def get_collision_mesh_source(self) -> CollisionMeshSource | None:
        """Return the shared source this object's collision mesh loads from, or None to use get_collision_mesh()."""
