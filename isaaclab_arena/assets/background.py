# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.assets import AssetBaseCfg
from isaaclab.envs.common import ViewerCfg
from isaaclab.managers import EventTermCfg
from isaaclab.sim import GroundPlaneCfg
from isaaclab.sim.spawners.from_files import spawn_from_usd
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.sim.utils import clone

from isaaclab_arena.assets.object import Object
from isaaclab_arena.assets.physics_spawner import deactivate_physics_scenes
from isaaclab_arena.assets.sources.base import UsdSource
from isaaclab_arena.terms.events import deactivate_lights_outside_first_env
from isaaclab_arena.utils.usd.prim_tree import load_usd_physics_roots
from isaaclab_arena_relations.object_type import ObjectType
from isaaclab_arena_relations.utils.pose import Pose
from isaaclab_arena_relations.utils.usd.helpers import get_stage_wide_light_paths_relative_to_default_prim

if TYPE_CHECKING:
    from pxr import Usd


class Background(Object):
    """
    Encapsulates the background scene for a environment.
    """

    is_background = True

    def __init__(
        self,
        name: str,
        object_min_z: float,
        usd_path: str | None = None,
        usd_source: UsdSource | None = None,
        prim_path: str | None = None,
        initial_pose: Pose | None = None,
        reset_nested_physics: bool = True,
        ground_plane_z: float | None = None,
        shared_light_prim_paths: list[str] | None = None,
        **kwargs,
    ):
        # Whether to de-instance and reset physics nested in the USD.
        self.reset_nested_physics = reset_nested_physics
        # Whole-stage lights, such as dome and distant lights, relative to the background root; only env 0 keeps them.
        self.shared_light_prim_paths = list(shared_light_prim_paths or [])
        # Height, in the background root's frame, of a ground plane spawned once for all environments, or None.
        self.ground_plane_z = ground_plane_z
        super().__init__(
            name=name,
            usd_path=usd_path,
            usd_source=usd_source,
            initial_pose=initial_pose,
            prim_path=prim_path,
            # The background root is non-physical, though nested prims may have physics.
            object_type=ObjectType.BASE,
            **kwargs,
        )
        # We use this to define reset terms for when objects are dropped.
        # NOTE(alexmillane, 2025.09.19): This is a global z height. If you shift the
        # background, by using initial_pose, this height doesn't shift with it.
        # TODO(alexmillane, 2025.09.19): Make this value relative to the background
        # prim origin.
        self.object_min_z = object_min_z

    def _get_spawn_cfg(self, activate_contact_sensors: bool = False):
        """Return the USD spawner for this background.

        The spawner deactivates the physics scenes authored in the USD. With reset_nested_physics, it also
        de-instances nested physics, so physics scenes inside those subtrees are deactivated too.
        """
        cfg = super()._get_spawn_cfg(activate_contact_sensors)
        if self.reset_nested_physics:
            assert isinstance(cfg, UsdFileCfg), "Nested background physics requires a USD file spawner"
            cfg = cfg.copy()
            cfg.func = _spawn_background_from_usd
        return cfg

    def get_event_cfgs(self) -> list[tuple[str, EventTermCfg]]:
        """Return this background's events."""
        event_cfgs = super().get_event_cfgs()
        # A background spawned once for all environments has a single copy of each light.
        if self.shared_light_prim_paths and "{ENV_REGEX_NS}" in self.prim_path:
            event_cfgs.append((
                f"{self.name}_shared_lights",
                _get_shared_lights_event_cfg(self.prim_path, self.shared_light_prim_paths),
            ))
        return event_cfgs

    def _warn_about_lights(self, stage: Usd.Stage) -> None:
        """Print a warning listing the dome and distant lights in the USD that are not in shared_light_prim_paths."""
        unlisted_paths = []
        for path in get_stage_wide_light_paths_relative_to_default_prim(stage):
            if path not in self.shared_light_prim_paths:
                unlisted_paths.append(path)
        if unlisted_paths:
            print(
                f"WARNING: Background '{self.name}' has dome or distant lights that are not in"
                f" shared_light_prim_paths: {unlisted_paths}. Each environment renders its own copy, so the scene gets"
                " brighter with more environments."
            )

    def get_nested_physics_prim_paths(
        self,
        referenced_prim_paths: dict[str, ObjectType] | None = None,
    ) -> dict[str, ObjectType]:
        """Return nested physics root paths not owned by object references.

        Args:
            referenced_prim_paths: Runtime paths represented by explicit object references.

        Returns:
            Runtime path templates mapped to their physics object types.
        """
        if not self.reset_nested_physics:
            return {}

        referenced_relative_paths: dict[str, ObjectType] = {}
        prim_path_prefix = f"{self.prim_path}/"
        for prim_path, object_type in (referenced_prim_paths or {}).items():
            assert prim_path.startswith(
                prim_path_prefix
            ), f"Referenced prim '{prim_path}' is outside background '{self.prim_path}'"
            referenced_relative_paths[prim_path.removeprefix(prim_path_prefix)] = object_type

        physics_roots = load_usd_physics_roots(
            self.usd_path,
            referenced_prim_paths=referenced_relative_paths,
        )
        return {
            f"{self.prim_path}/{relative_path}": object_type for relative_path, object_type in physics_roots.items()
        }

    def get_scene_entities(self) -> dict[str, AssetBaseCfg]:
        """Return the background's scene entity and, with a ``ground_plane_z``, the ground plane that it shares with
        every environment, named ``<name>_ground_plane``."""
        entities = super().get_scene_entities()
        if self.ground_plane_z is not None:
            ground_plane_name = f"{self.name}_ground_plane"
            entities[ground_plane_name] = _get_shared_ground_plane_cfg(ground_plane_name, self)
        return entities

    def get_viewer_cfg(self) -> ViewerCfg | None:
        """Return a custom viewer camera framing for this background, or None to auto-frame."""


def _get_shared_lights_event_cfg(background_prim_path: str, shared_light_prim_paths: list[str]) -> EventTermCfg:
    """Return a prestartup event that deactivates a background's shared lights outside environment 0.

    Args:
        background_prim_path: Background prim path containing ``{ENV_REGEX_NS}``.
        shared_light_prim_paths: Light paths relative to the background root.

    Returns:
        The event config.
    """
    light_prim_paths = [f"{background_prim_path}/{path}" for path in shared_light_prim_paths]
    return EventTermCfg(
        func=deactivate_lights_outside_first_env,
        mode="prestartup",
        params={"light_prim_paths": light_prim_paths},
    )


def _deinstance_nested_physics(prim: Usd.Prim) -> None:
    """De-instance subtrees that contribute dynamic physics prims."""
    from pxr import Usd, UsdPhysics

    instance_roots: dict[str, Usd.Prim] = {}
    root_path = prim.GetPath()
    for candidate in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not (candidate.HasAPI(UsdPhysics.RigidBodyAPI) or candidate.HasAPI(UsdPhysics.ArticulationRootAPI)):
            continue
        ancestor = candidate
        while ancestor.IsValid() and ancestor.GetPath().HasPrefix(root_path):
            if ancestor.IsInstance():
                instance_roots[str(ancestor.GetPath())] = ancestor
                break
            if ancestor == prim:
                break
            ancestor = ancestor.GetParent()

    for path, instance_root in sorted(instance_roots.items()):
        deinstanced = instance_root.SetInstanceable(False)
        assert deinstanced, f"Failed to de-instance nested physics subtree '{path}'"


@clone
def _spawn_background_from_usd(
    prim_path: str,
    cfg: UsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn a background USD, de-instance its nested physics, and deactivate its own physics scenes.

    Reset views need the nested rigid bodies and articulations outside instances. A physics scene authored
    in the USD would add one PhysX scene per environment, and with many environments the first simulation
    step never returns.
    """
    prim = spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    # PhysX tensor views cannot bind dynamic instance proxies. Materialize only
    # instanceable subtrees containing physics so reset views can control them.
    _deinstance_nested_physics(prim)
    # After de-instancing, so scenes inside those subtrees are editable too.
    deactivate_physics_scenes(prim)
    return prim


def _get_shared_ground_plane_cfg(ground_plane_name: str, background: Background) -> AssetBaseCfg:
    """Return an invisible ground plane spawned once for all environments at the background's ground_plane_z.

    One shared plane keeps PhysX's broad-phase pair count linear in the number of environments; an infinite
    plane in every environment would pair with the bodies of every other environment.

    Args:
        ground_plane_name: Name of the plane prim under /World.
        background: Background whose initial pose, scale and ground_plane_z set the plane height.
    """
    background_pose = background.get_initial_pose()
    assert background_pose is None or isinstance(
        background_pose, Pose
    ), f"Background '{background.name}' needs one initial pose for all environments to share a ground plane."
    background_z = background_pose.position_xyz[2] if background_pose is not None else 0.0
    # The height is in the background root's frame, so it scales with the background.
    ground_plane_z = background_z + background.scale[2] * background.ground_plane_z
    return AssetBaseCfg(
        prim_path=f"/World/{ground_plane_name}",
        spawn=GroundPlaneCfg(visible=False),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, ground_plane_z)),
        # Collide with every environment despite Isaac Lab's per-environment collision groups.
        collision_group=-1,
    )
