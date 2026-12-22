# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch
import trimesh
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.sensors.contact_sensor.contact_sensor_cfg import ContactSensorCfg
from isaaclab.sim.spawners.from_files import spawn_from_usd
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
from isaaclab.sim.utils import clone
from pxr import Usd

from isaaclab_arena.assets.object_base import ObjectBase, RootedObjectBase
from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.assets.object_utils import detect_object_type
from isaaclab_arena.assets.physics_spawner import deactivate_physics_scenes, make_usd_spawn_cfg_with_addons
from isaaclab_arena.assets.sources.base import UsdSource
from isaaclab_arena.assets.spawn_cfg_geometry import SpawnCfgGeometry, get_geometry_key
from isaaclab_arena.relations.relations import RelationBase
from isaaclab_arena.utils.bounding_box import AxisAlignedBoundingBox
from isaaclab_arena.utils.pose import Pose
from isaaclab_arena.utils.usd.helpers import extract_trimesh_from_usd, has_light, open_stage
from isaaclab_arena.utils.usd.rigid_bodies import read_asset_rigid_body_paths
from isaaclab_arena.variations.rigid_asset_selection_variation import RigidAssetSelectionVariation


@dataclass(frozen=True)
class UsdCollisionMeshSource:
    """Collision mesh made of every UsdGeom.Mesh prim in one USD file at one scale."""

    usd_path: str
    """Path of the USD file."""

    scale: tuple[float, float, float]
    """Scale the mesh is extracted at."""

    def load_mesh(self, excluded_prim_paths: Sequence[str]) -> trimesh.Trimesh | None:
        """Load the mesh without the given prim subtrees.

        Args:
            excluded_prim_paths: USD prim paths whose subtrees the mesh leaves out.
        """
        return extract_trimesh_from_usd(self.usd_path, self.scale, excluded_prim_paths=excluded_prim_paths)


class Object(RootedObjectBase):
    """Scene object spawned from a USD file or a spawn configuration, as a rigid, articulated or static (``BASE``) asset."""

    def __init__(
        self,
        name: str,
        prim_path: str | None = None,
        object_type: ObjectType | None = None,
        usd_path: str | None = None,
        usd_source: UsdSource | None = None,
        scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
        initial_pose: Pose | None = None,
        relations: list[RelationBase] = [],
        spawner_cfg: SpawnerCfg | None = None,
        **kwargs,
    ):
        # Pull out addons (and remove them from kwargs before passing to super)
        # Keep nested addon settings independent when multiple objects reuse the same input mapping.
        spawn_cfg_addon: dict[str, Any] = deepcopy(kwargs.pop("spawn_cfg_addon", {}) or {})
        asset_cfg_addon: dict[str, Any] = kwargs.pop("asset_cfg_addon", {}) or {}
        asset_inputs = (usd_path, usd_source, spawner_cfg)
        assert (
            sum(value is not None for value in asset_inputs) == 1
        ), "Exactly one of usd_path, usd_source, or spawner_cfg must be provided"
        if usd_source is not None:
            usd_path = usd_source.to_local_usd_path()
        if usd_path is not None:
            assert usd_path, "usd_path must be a non-empty string"
        if spawner_cfg is not None:
            assert object_type is not None, "object_type must be provided if spawner_cfg is provided"
        # Detect object type if not provided
        if object_type is None:
            assert usd_path is not None, (
                "object_type is None (indicating auto-detect) but usd_path is also None. usd_path is required to detect"
                " object type"
            )
            object_type = detect_object_type(usd_path=usd_path, variants=spawn_cfg_addon.get("variants"))
        super().__init__(name=name, prim_path=prim_path, object_type=object_type, **kwargs)
        self.usd_path = usd_path
        self.usd_source = usd_source
        self.spawner_cfg = spawner_cfg
        self.scale = scale
        self.initial_pose = initial_pose
        self.relations = list(relations)
        self.reset_pose = True
        self.spawn_cfg_addon = spawn_cfg_addon
        self.asset_cfg_addon = asset_cfg_addon
        self.bounding_box: AxisAlignedBoundingBox | None = None
        """Explicit local bounds. None derives bounds from object_cfg.spawn."""
        self._selected_asset: Object | None = None
        """Asset that an asset selection spawns instead of the declared asset. None spawns the declared asset."""
        # TODO(cvolk, 2026.10.13): Replace this per-object cache with one cache in spawn_cfg_geometry.py
        # shared across objects, keyed by get_geometry_key(), so objects and asset-selection candidates that
        # use the same asset compute its geometry once.
        self._spawn_cfg_geometry_by_key: dict[tuple, SpawnCfgGeometry] = {}
        """Geometry per spawn configuration, keyed by get_geometry_key(). Editing a geometric setting of
        object_cfg.spawn, or replacing it, gives a new key and new geometry. Physics or appearance edits
        keep the cached entry."""
        self.object_cfg = self._init_object_cfg()
        self._pose_event_cfg = self._build_reset_event()
        if self.object_type == ObjectType.RIGID:
            self.add_variation(RigidAssetSelectionVariation(self))

    def set_spawned_asset(self, registry_name: str, selected_asset: Object) -> None:
        """Spawn ``selected_asset``, registered under ``registry_name``, instead of the declared asset.

        The object takes the spawn configuration and the simulation check of ``selected_asset``. It keeps its name,
        so its scene key, root prim path and variation keys stay the same.

        Args:
            registry_name: Key of the asset class in the asset registry. Passed separately because an asset built by
                a registered factory does not carry it.
            selected_asset: Asset built from that registry entry.
        """
        self.registry_name = registry_name
        self.object_cfg.spawn = deepcopy(selected_asset.object_cfg.spawn)
        self._selected_asset = selected_asset

    def get_spawned_asset(self) -> Object:
        """Return the asset whose spawn configuration and simulation check this object uses."""
        return self._selected_asset if self._selected_asset is not None else self

    def open_spawned_usd_stage(self) -> Usd.Stage:
        """Open this object's USD spawn configuration for inspection.

        The new in-memory stage references the USD file at /Asset with the spawn configuration's variants selected, so
        it shows the geometry and physics schemas Isaac Lab spawns. The source file is never edited.
        """
        return self._get_spawn_cfg_geometry(self.object_cfg.spawn).open_usd_stage()

    def get_bounding_box(self) -> AxisAlignedBoundingBox:
        """Get local bounding box (relative to object origin).

        Returns bounding_box when it is set, otherwise bounds derived from object_cfg.spawn.
        """
        if self.bounding_box is not None:
            return self.bounding_box
        return self._get_spawn_cfg_geometry(self.object_cfg.spawn).get_bounding_box()

    def get_collision_mesh_source(self) -> UsdCollisionMeshSource | None:
        """Return the USD file and scale of an object spawned from one USD file, else None.

        A None spawn scale keeps the authored root scale, which mesh extraction keeps for an identity scale.
        """
        from isaaclab.sim import MultiUsdFileCfg

        spawn_cfg = self.object_cfg.spawn
        if not isinstance(spawn_cfg, UsdFileCfg) or isinstance(spawn_cfg, MultiUsdFileCfg):
            return None
        # TODO(cvolk, 2026.10.12): For a tuple scale, Isaac Lab replaces the USD's authored root scale,
        # but extract_trimesh_from_usd() multiplies the scale onto it. For assets with an authored root
        # scale, the mesh therefore differs in size from the spawned object and from its bounds. This
        # predates spawn-based meshes. None and (1, 1, 1) also share one cache key here, although they
        # spawn different sizes for such assets. Fix by extracting meshes in SpawnCfgGeometry with
        # Isaac Lab's spawn scale rule and keeping None separate in the mesh and Warp cache keys.
        scale = tuple(spawn_cfg.scale) if spawn_cfg.scale is not None else (1.0, 1.0, 1.0)
        return UsdCollisionMeshSource(usd_path=spawn_cfg.usd_path, scale=scale)

    def get_corners(self, pos: torch.Tensor) -> torch.Tensor:
        return self.get_bounding_box().get_corners_at(pos)

    def is_initial_pose_set(self) -> bool:
        return self.initial_pose is not None

    def disable_reset_pose(self) -> None:
        self.reset_pose = False
        self._pose_event_cfg = self._build_reset_event()

    def enable_reset_pose(self) -> None:
        self.reset_pose = True
        self._pose_event_cfg = self._build_reset_event()

    def get_contact_sensor_prim_path(self) -> str:
        """Return the scene prim path where this object's contact sensor is attached."""
        assert self.object_type == ObjectType.RIGID, "Contact sensor is only supported for rigid objects"
        return self.prim_path + self._get_spawn_cfg_geometry(self.object_cfg.spawn).get_contact_body_path()

    def get_contact_sensor_cfg(self, contact_against_object: ObjectBase | None = None) -> ContactSensorCfg:
        # We override this function from the parent class because some assets do not have their rigid body
        # at the root of the USD file. To be robust to this, we find the shallowest rigid body and add the
        # contact sensor to it.
        if contact_against_object is not None:
            assert isinstance(
                contact_against_object, RootedObjectBase
            ), "Contact sensors against deformable objects and other non-rooted objects are not supported"
        contact_sensor_prim_path = self.get_contact_sensor_prim_path()
        if isinstance(contact_against_object, Object) and contact_against_object.object_type == ObjectType.BASE:
            # PhysX needs a separate filter expression for each nested target body.
            body_paths = read_asset_rigid_body_paths(
                contact_against_object.usd_path,
                variants=(contact_against_object.spawn_cfg_addon or {}).get("variants"),
            )
            assert body_paths, "Contact targets must contain rigid bodies."
            filter_prim_paths = []
            for path in body_paths:
                relative_path = path.removeprefix("/Asset")
                filter_prim_paths.append(contact_against_object.get_prim_path() + relative_path)
        elif isinstance(contact_against_object, Object):
            # This branch supports rigid targets only. For ObjectInTask in kitchen scenes,
            # supply receptacles such as the microwave as Background objects so the branch
            # above filters contacts against their nested rigid bodies.
            filter_prim_paths = [contact_against_object.get_contact_sensor_prim_path()]
        elif isinstance(contact_against_object, ObjectBase):
            # Handles ObjectReference.
            # NOTE(alexmillane, 2026.04.10): ObjectReference is assumed to have its rigid body at its scene prim path.
            filter_prim_paths = [contact_against_object.get_prim_path()]
        elif contact_against_object is None:
            filter_prim_paths = []
        return ContactSensorCfg(
            prim_path=contact_sensor_prim_path,
            filter_prim_paths_expr=filter_prim_paths,
        )

    def _get_spawn_cfg_geometry(self, spawn_cfg: SpawnerCfg) -> SpawnCfgGeometry:
        """Return cached geometry for a spawn configuration, recomputed when its geometric settings change."""
        key = get_geometry_key(spawn_cfg)
        if key not in self._spawn_cfg_geometry_by_key:
            self._spawn_cfg_geometry_by_key[key] = SpawnCfgGeometry(spawn_cfg)
        return self._spawn_cfg_geometry_by_key[key]

    def _get_spawn_cfg(self, activate_contact_sensors: bool = False) -> SpawnerCfg:
        """Return the custom spawn config if set, otherwise a USD spawn config with addons."""
        if self.spawner_cfg is not None:
            assert not self.spawn_cfg_addon, (
                "spawn_cfg_addon cannot be combined with spawner_cfg. "
                "Configure spawn options and physics on the custom spawner instead."
            )
            # OVPhysX requires the contact report API on sensed bodies. Keep a multi-asset
            # spawner's None setting, which preserves the member settings.
            if activate_contact_sensors and self.spawner_cfg.activate_contact_sensors is False:
                return self.spawner_cfg.replace(activate_contact_sensors=True)
            return self.spawner_cfg
        spawn_cfg = UsdFileCfg(
            func=_spawn_object_from_usd,
            usd_path=self.usd_path,
            scale=self.scale,
            activate_contact_sensors=activate_contact_sensors,
        )
        return make_usd_spawn_cfg_with_addons(spawn_cfg, self.spawn_cfg_addon)

    def _generate_rigid_cfg(self) -> RigidObjectCfg:
        assert self.object_type == ObjectType.RIGID
        object_cfg = RigidObjectCfg(
            prim_path=self.prim_path,
            spawn=self._get_spawn_cfg(activate_contact_sensors=True),
            **self.asset_cfg_addon,
        )
        return self._add_initial_pose_to_cfg(object_cfg)

    def _generate_articulation_cfg(self) -> ArticulationCfg:
        assert self.object_type == ObjectType.ARTICULATION
        object_cfg = ArticulationCfg(
            prim_path=self.prim_path,
            spawn=self._get_spawn_cfg(activate_contact_sensors=True),
            **{"actuators": {}, **deepcopy(self.asset_cfg_addon)},
        )
        return self._add_initial_pose_to_cfg(object_cfg)

    def _generate_base_cfg(self) -> AssetBaseCfg:
        assert self.object_type == ObjectType.BASE
        if self.spawner_cfg is None:
            with open_stage(self.usd_path) as stage:
                self._warn_about_lights(stage)
        object_cfg = AssetBaseCfg(
            prim_path=self.prim_path,
            spawn=self._get_spawn_cfg(),
            **self.asset_cfg_addon,
        )
        return self._add_initial_pose_to_cfg(object_cfg)

    def _warn_about_lights(self, stage: Usd.Stage) -> None:
        """Print a warning if the USD has lights, which are copied into every environment."""
        if has_light(stage):
            print("WARNING: Base object has lights, this may cause issues when using with multiple environments.")

    def _add_initial_pose_to_cfg(
        self, object_cfg: RigidObjectCfg | ArticulationCfg | AssetBaseCfg
    ) -> RigidObjectCfg | ArticulationCfg | AssetBaseCfg:
        # Optionally specify initial pose
        initial_pose = self._get_initial_pose_as_pose()
        if initial_pose is not None:
            object_cfg.init_state.pos = initial_pose.position_xyz
            object_cfg.init_state.rot = initial_pose.rotation_xyzw
        return object_cfg

    def _requires_reset_pose_event(self) -> bool:
        return super()._requires_reset_pose_event() and self.reset_pose


@clone
def _spawn_object_from_usd(
    prim_path: str,
    cfg: UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn an object USD with Arena's spawn-time edits, then clone it."""
    # Undecorated, so the outer @clone applies visibility, labels, and contact sensors once.
    prim = spawn_from_usd.__wrapped__(prim_path, cfg, translation, orientation, **kwargs)
    # A physics scene authored in the USD would add one PhysX scene per environment, and with many environments
    # the first simulation step never returns. The simulation's own physics scene is unaffected.
    deactivated_paths = deactivate_physics_scenes(prim)
    if deactivated_paths:
        print(f"WARNING: Deactivated physics scenes authored in {cfg.usd_path}: {deactivated_paths}")
    return prim
