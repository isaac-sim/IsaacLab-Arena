# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared model for assets whose poses are relation-solved."""

from __future__ import annotations

import torch
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from isaaclab_arena_relations.collision_mode import CollisionMode
from isaaclab_arena_relations.relations import IsAnchor, Relation, RelationBase, RequiresReachability, UnaryRelation
from isaaclab_arena_relations.runtime.placement_poses import write_scene_poses_to_sim
from isaaclab_arena_relations.utils.bounding_box import AxisAlignedBoundingBox, quaternion_to_90_deg_z_quarters
from isaaclab_arena_relations.utils.pose import Pose, PosePerEnv, PoseRange

if TYPE_CHECKING:
    import trimesh

    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import EventTermCfg
    from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg

    from isaaclab_arena_relations.utils.velocity import Velocity


class PlaceableAsset(ABC):
    """Asset whose root pose can be constrained by spatial relations.

    A mixin of the relation solver's input. Placement reads assets through the methods here, so the solver does not
    depend on any particular asset classes.
    """

    name: str
    """Name of the asset, which is also its scene key unless :meth:`get_scene_key` says otherwise."""

    is_background: bool = False
    """Whether the asset is a whole-scene background, whose mesh spans the scene."""

    has_per_env_variants: bool = False
    """Whether each environment can spawn a different variant of the asset, with its own bounds."""

    reset_pose: bool = True
    """Whether environment resets restore the asset's root pose."""

    initial_velocity: Velocity | None = None
    """Root velocity that resets restore, or None for zero."""

    def __init__(
        self,
        name: str | None = None,
        tags: list[str] | None = None,
        collision_mode: CollisionMode | str | None = None,
        repair_collision_mesh_non_watertight: bool = True,
        **kwargs,
    ) -> None:
        """Initialize the placement state of the asset.

        Args:
            name: The asset's name, or None when a class earlier in the method resolution order sets it, as
                Arena's ``Asset`` does.
            tags: The asset's tags, or None to keep those that an earlier class set.
            collision_mode: How placement checks the asset's collisions, or None for the solver's default.
            repair_collision_mesh_non_watertight: Whether to replace a non-watertight collision mesh with its convex
                hull.
        """
        if name is not None:
            self.name = name
        if tags is not None:
            self.tags = tags
        super().__init__(**kwargs)
        self.initial_pose: Pose | PoseRange | PosePerEnv | None = None
        self._pose_event_cfg: EventTermCfg | None = None
        """Reset event restoring this asset's root pose; ``None`` until a pose with a reset event is set."""
        self.relations: list[RelationBase] = []
        # None delegates collision-mode selection to the solver.
        if collision_mode is not None:
            collision_mode = CollisionMode(collision_mode)
        self.collision_mode = collision_mode
        # Whether to replace a non-watertight collision mesh with its convex hull.
        self.repair_collision_mesh_non_watertight = repair_collision_mesh_non_watertight

    def get_scene_key(self) -> str:
        """Return the scene key of the asset's root."""
        return self.name

    def add_relation(self, relation: RelationBase) -> None:
        """Attach a relation to the asset."""
        self.relations.append(relation)

    def get_relations(self) -> list[RelationBase]:
        """Return all relations attached to the asset."""
        return self.relations

    def get_spatial_relations(self) -> list[RelationBase]:
        """Return spatial constraints, excluding placement markers."""
        return [relation for relation in self.relations if isinstance(relation, (Relation, UnaryRelation))]

    def has_placement_relations(self) -> bool:
        """Return whether the asset has relations that the solver places it by: its spatial relations."""
        return bool(self.get_spatial_relations())

    def has_relation(self, relation_type: type[RelationBase]) -> bool:
        """Return whether the asset carries a relation of the given type."""
        return any(isinstance(relation, relation_type) for relation in self.relations)

    @property
    def is_anchor(self) -> bool:
        """Return whether the asset is fixed during relation solving."""
        return any(isinstance(relation, IsAnchor) for relation in self.relations)

    @property
    def requires_reachability(self) -> bool:
        """Return whether the asset carries a RequiresReachability relation."""
        return any(isinstance(relation, RequiresReachability) for relation in self.relations)

    def get_initial_pose(self) -> Pose | PoseRange | PosePerEnv | None:
        """Return the configured root pose."""
        return self.initial_pose

    def set_initial_pose(self, pose: Pose | PoseRange | PosePerEnv, create_reset_event: bool = True) -> None:
        """Set the configured root pose and, unless disabled, (re)build its reset event.

        Accepts a fixed ``Pose``, a ``PoseRange`` (randomized on reset), or a ``PosePerEnv``
        (a distinct pose per environment); the interpretation is subclass-specific.

        Args:
            pose: The root pose(s) to store.
            create_reset_event: When True (default), rebuild the reset event that restores this
                pose on every environment reset. Pass False to set only the scene-construction
                pose (e.g. when relation solving seeds a fixed per-environment layout).
        """
        self._set_initial_pose(pose)
        if create_reset_event:
            self._pose_event_cfg = self._build_reset_event()

    def _set_initial_pose(self, pose: Pose | PoseRange | PosePerEnv) -> None:
        """Store the configured pose; subclasses also update any derived construction config."""
        self.initial_pose = pose

    def _build_reset_event(self) -> EventTermCfg | None:
        """Build the reset event that restores this asset's pose (and velocity, where applicable).

        The base asset owns no reset event; subclasses that reset their root on every environment
        reset override this to return the concrete ``EventTermCfg``.
        """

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

    def get_scene_root_keys(self) -> tuple[str, ...]:
        """Return the scene root names owned by this asset."""
        return (self.get_scene_key(),)

    def set_initial_scene_root_poses(self, poses: dict[str, PosePerEnv]) -> None:
        """Seed measured root poses without creating a separate reset writer.

        Args:
            poses: All owned scene roots mapped to their environment-local initial poses.
        """
        assert set(poses) == {self.get_scene_key()}, "Compound assets must initialize each owned scene root"
        self.set_initial_pose(poses[self.get_scene_key()], create_reset_event=False)

    def layout_pose_to_scene_writes(self, layout_pose: Pose) -> list[tuple[str, Pose]]:
        """Return the ``(scene entity name, env-local pose)`` writes that realize a solved layout pose.

        A simple asset places only its own root. Compound assets that still spawn auxiliary prims
        outside that root override this to emit additional writes.
        """
        return [(self.get_scene_key(), layout_pose)]

    def write_scene_root_poses_to_sim(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        poses: dict[str, torch.Tensor],
    ) -> None:
        """Write batched environment-local poses for this asset's scene roots."""
        assert set(poses) == set(self.get_scene_root_keys()), "Every owned scene root requires a pose"
        write_scene_poses_to_sim(env, env_ids, poses)

    def has_pose_reset_event(self) -> bool:
        """Return whether the asset owns a root-pose reset event."""
        return self._pose_event_cfg is not None

    def get_pose_reset_event_cfg(self) -> EventTermCfg | None:
        """Return the asset-owned root-pose reset event, or None if the asset has none."""
        return self._pose_event_cfg

    def clear_pose_reset_event(self) -> None:
        """Remove the asset-owned root-pose reset event."""
        self._pose_event_cfg = None

    @abstractmethod
    def get_bounding_box(self) -> AxisAlignedBoundingBox:
        """Return root-relative axis-aligned bounds."""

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
        """Return this asset's collision mesh, or ``None`` to fall back to the axis-aligned bounds.

        Concrete (not abstract) so assets without a mesh simply keep the ``None`` default.
        """

    def get_bounding_box_per_env(self, num_envs: int) -> AxisAlignedBoundingBox:
        """Return root-relative bounds per environment, with shape ``(num_envs, 3)``.

        Assets with :attr:`has_per_env_variants` return the bounds of each environment's variant.
        """
        bounding_box = self.get_bounding_box()
        return AxisAlignedBoundingBox(
            min_point=bounding_box.min_point.expand(num_envs, 3),
            max_point=bounding_box.max_point.expand(num_envs, 3),
        )

    def get_spawn_cfg(self) -> SpawnerCfg | None:
        """Return the spawner config the asset is spawned from, whose USD file placement reads meshes from, or None."""

    def get_root_asset(self) -> PlaceableAsset | None:
        """Return the asset whose USD contains this asset, for a reference to part of another asset, or None."""

    def can_be_obstacle(self) -> bool:
        """Return whether the asset has geometry that placement avoids when the asset does not move."""
        return False


def get_scene_root_owners(assets: list[PlaceableAsset]) -> dict[str, PlaceableAsset]:
    """Map every declared scene root to its unique owning asset."""
    owners: dict[str, PlaceableAsset] = {}
    for asset in assets:
        for key in asset.get_scene_root_keys():
            assert key not in owners, f"Scene root '{key}' has multiple asset owners"
            owners[key] = asset
    return owners
