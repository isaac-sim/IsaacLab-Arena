# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Arena assets whose root poses the relation solver places."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab_arena.assets.asset import Asset
from isaaclab_arena.relations.runtime.placement_poses import write_scene_poses_to_sim
from isaaclab_arena_relations.collision_mode import CollisionMode
from isaaclab_arena_relations.placeable_object import PlaceableObject
from isaaclab_arena_relations.utils.pose import Pose, PosePerEnv, PoseRange

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import EventTermCfg


class PlaceableAsset(Asset, PlaceableObject):
    """Arena asset whose root pose the relation solver places, with the scene roots and reset event it owns."""

    def __init__(
        self,
        name: str,
        tags: list[str] | None = None,
        collision_mode: CollisionMode | str | None = None,
        repair_collision_mesh_non_watertight: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(
            name=name,
            tags=tags,
            collision_mode=collision_mode,
            repair_collision_mesh_non_watertight=repair_collision_mesh_non_watertight,
            **kwargs,
        )
        self._pose_event_cfg: EventTermCfg | None = None
        """Reset event restoring this asset's root pose; ``None`` until a pose with a reset event is set."""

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
        super().set_initial_pose(pose)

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


def get_scene_root_owners(assets: list[PlaceableAsset]) -> dict[str, PlaceableAsset]:
    """Map every declared scene root to its unique owning asset."""
    owners: dict[str, PlaceableAsset] = {}
    for asset in assets:
        for key in asset.get_scene_root_keys():
            assert key not in owners, f"Scene root '{key}' has multiple asset owners"
            owners[key] = asset
    return owners
