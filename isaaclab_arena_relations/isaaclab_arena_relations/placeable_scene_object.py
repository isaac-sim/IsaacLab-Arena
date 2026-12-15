# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""An Isaac Lab scene entity that relation placement can place."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab_experimental import mdp2

from isaaclab_arena_relations.collision_mode import CollisionMode
from isaaclab_arena_relations.placement_asset import PlaceableAsset

if TYPE_CHECKING:
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg

    from isaaclab_arena_relations.utils.bounding_box import AxisAlignedBoundingBox


class PlaceableSceneObject(PlaceableAsset, mdp2.SceneObject):
    """An MDP2 scene object made from an Isaac Lab asset config, which relations place.

    It brings its scene entity to ``mdp2.compose`` and no uses: relation placement writes its pose at reset. Its bounds
    come from its spawn config, a USD file or a primitive shape, unless given::

        table = PlaceableSceneObject("table", AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Table", spawn=CuboidCfg(...)))
        table.set_initial_pose(Pose(position_xyz=(0.5, 0.0, 0.0)), create_reset_event=False)
        table.add_relation(IsAnchor())
        cube = PlaceableSceneObject("cube", RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Cube", spawn=CuboidCfg(...)))
        cube.add_relation(On(table))
    """

    def __init__(
        self,
        name: str,
        asset_cfg: AssetBaseCfg,
        bounding_box: AxisAlignedBoundingBox | None = None,
        collision_mode: CollisionMode | str | None = None,
    ) -> None:
        """Wrap an asset config as a placeable scene object.

        Args:
            name: The scene entity's name.
            asset_cfg: The scene entity's config. Its initial state is replaced by the object's initial pose, when set.
            bounding_box: Root-relative bounds, or None to compute them from the spawn config.
            collision_mode: How placement checks the object's collisions, or None for the solver's default.
        """
        super().__init__(name=name, collision_mode=collision_mode)
        self.asset_cfg = asset_cfg
        self._bounding_box = bounding_box

    @classmethod
    def from_scene_object(cls, scene_object: mdp2.SceneObject) -> PlaceableSceneObject:
        """Return a placeable object with the name and asset config of an MDP2 scene object, such as an
        ``mdp2.Object``, without its relations or initial pose."""
        return cls(scene_object.name, scene_object.get_asset_cfg())

    def set_initial_pose_from_asset_cfg(self) -> None:
        """Set the initial pose, without a reset event, to the position and rotation of the asset config's initial
        state, as for an anchor whose pose its config gives."""
        from isaaclab_arena_relations.utils.pose import Pose

        init_state = self.asset_cfg.init_state
        pose = Pose(position_xyz=tuple(init_state.pos), rotation_xyzw=tuple(init_state.rot))
        self.set_initial_pose(pose, create_reset_event=False)

    def get_asset_cfg(self) -> AssetBaseCfg:
        """Return the scene entity's config, which spawns at the initial pose when one is set."""
        pose = self._get_initial_pose_as_pose()
        if pose is None:
            return self.asset_cfg
        init_state = self.asset_cfg.init_state.replace(pos=pose.position_xyz, rot=pose.rotation_xyzw)
        return self.asset_cfg.replace(init_state=init_state)

    def get_bounding_box(self) -> AxisAlignedBoundingBox:
        """Return root-relative bounds: the given ones, or the spawn config's."""
        if self._bounding_box is None:
            from isaaclab_arena_relations.geometry.spawn_cfg_geometry import SpawnCfgGeometry

            self._bounding_box = SpawnCfgGeometry(self.asset_cfg.spawn).get_bounding_box()
        return self._bounding_box

    def get_spawn_cfg(self) -> SpawnerCfg | None:
        """Return the spawner config of the scene entity."""
        return self.asset_cfg.spawn

    def can_be_obstacle(self) -> bool:
        """Return whether the object spawns geometry."""
        return self.asset_cfg.spawn is not None
