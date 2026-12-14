# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields
from typing import TYPE_CHECKING

from isaaclab.envs.common import ViewerCfg
from isaaclab.sim.spawners.from_files import spawn_from_usd
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass

from isaaclab_arena.assets.object import Object
from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.assets.physics_spawner import deactivate_physics_scenes
from isaaclab_arena.assets.sources.base import UsdSource
from isaaclab_arena.utils.pose import Pose
from isaaclab_arena.utils.usd.prim_tree import load_usd_physics_roots

if TYPE_CHECKING:
    from pxr import Usd


class Background(Object):
    """
    Encapsulates the background scene for a environment.
    """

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
        self.reset_nested_physics = reset_nested_physics
        """Whether to de-instance and reset physics nested in the USD."""
        self.shared_light_prim_paths = list(shared_light_prim_paths or [])
        """Paths of lights in the USD, relative to the background root, that light the whole stage, such as dome lights.

        Each listed light is moved out of the environments and created once, instead of once per environment.
        """
        self.ground_plane_z = ground_plane_z
        """Height of a ground plane collider that the scene spawns once for all environments, or None for none.

        The height is in the background root's frame.
        """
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

        The spawner deactivates the physics scenes authored in the USD and moves the shared lights out of the
        environments. With reset_nested_physics, it also de-instances nested physics, so physics scenes inside
        those subtrees are deactivated too.
        """
        cfg = super()._get_spawn_cfg(activate_contact_sensors)
        if not (self.reset_nested_physics or self.shared_light_prim_paths):
            return cfg
        assert type(cfg) is UsdFileCfg, "Nested background physics and shared lights require a plain USD file spawner"
        values = {field.name: getattr(cfg, field.name) for field in fields(cfg) if field.init}
        values.update(
            func=_spawn_background_from_usd,
            reset_nested_physics=self.reset_nested_physics,
            shared_light_prim_paths=self.shared_light_prim_paths,
            shared_lights_root_path=f"/World/{self.name}_shared_lights",
        )
        return BackgroundUsdFileCfg(**values)

    def _warn_about_lights(self, stage: Usd.Stage) -> None:
        """Print a warning listing the dome lights in the USD that are not in shared_light_prim_paths."""
        from pxr import Usd, UsdLux

        root = stage.GetDefaultPrim()
        shared_paths = {root.GetPath().AppendPath(path) for path in self.shared_light_prim_paths}
        unlisted_paths = []
        for prim in Usd.PrimRange(root):
            if prim.IsA(UsdLux.DomeLight) and prim.GetPath() not in shared_paths:
                unlisted_paths.append(str(prim.GetPath()))
        if unlisted_paths:
            print(
                f"WARNING: Background '{self.name}' has dome lights that are not in shared_light_prim_paths:"
                f" {unlisted_paths}. Each environment renders its own copy, so the scene gets brighter with more"
                " environments."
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

    def get_viewer_cfg(self) -> ViewerCfg | None:
        """Return a custom viewer camera framing for this background, or None to auto-frame."""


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


def _move_shared_lights_out_of_env(prim: Usd.Prim, light_prim_paths: list[str], root_path: str) -> None:
    """Deactivate the given lights in a spawned background and create one copy of each under root_path.

    Each copy keeps the light's authored attributes and its transform relative to the background's parent, so
    the environment origin is dropped. This keeps the direction of dome and distant lights.

    Args:
        prim: Spawned background root.
        light_prim_paths: Light paths relative to the background root.
        root_path: Prim outside the environments under which the copies are created.
    """
    from pxr import Sdf, Usd, UsdGeom, UsdLux

    stage = prim.GetStage()
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    T_W_P = xform_cache.GetLocalToWorldTransform(prim.GetParent())
    stage.DefinePrim(root_path, "Xform")
    for relative_path in light_prim_paths:
        light = stage.GetPrimAtPath(prim.GetPath().AppendPath(relative_path))
        assert light.IsValid() and light.HasAPI(UsdLux.LightAPI), f"Shared light '{relative_path}' is not a light"
        shared_light_path = f"{root_path}/{light.GetName()}"
        assert not stage.GetPrimAtPath(shared_light_path).IsValid(), f"Shared light '{shared_light_path}' exists"
        shared_light = stage.DefinePrim(shared_light_path, light.GetTypeName())
        for schema in light.GetAppliedSchemas():
            shared_light.AddAppliedSchema(schema)
        for attribute in light.GetAttributes():
            name = attribute.GetName()
            if not attribute.HasAuthoredValue() or name.startswith("xformOp"):
                continue
            value = attribute.Get()
            # The copy is authored in a different layer, so relative asset paths must be made absolute.
            if isinstance(value, Sdf.AssetPath) and value.path:
                authoring_layer = attribute.GetPropertyStack(Usd.TimeCode.Default())[0].layer
                value = Sdf.AssetPath(authoring_layer.ComputeAbsolutePath(value.path))
            shared_light.CreateAttribute(name, attribute.GetTypeName(), attribute.IsCustom()).Set(value)
        # Gf matrices act on row vectors, so T_P_L = inverse(T_W_P) * T_W_L is written in reverse order.
        T_P_L = xform_cache.GetLocalToWorldTransform(light) * T_W_P.GetInverse()
        UsdGeom.Xformable(shared_light).AddTransformOp().Set(T_P_L)
        light.SetActive(False)
    print(f"[INFO] Moved shared lights {light_prim_paths} of {prim.GetPath()} to {root_path}.")


@clone
def _spawn_background_from_usd(
    prim_path: str,
    cfg: BackgroundUsdFileCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn a background USD with the edits it needs before it is cloned into every environment.

    The spawner deactivates the USD's own physics scenes, moves the shared lights out of the environments, and,
    with cfg.reset_nested_physics, de-instances nested physics. Reset views need the nested rigid bodies and
    articulations outside instances. A physics scene authored in the USD would add one PhysX scene per
    environment, and with many environments the first simulation step never returns. A shared light, such as a
    dome light, lights the whole stage, so a copy per environment would make the scene brighter with every
    environment.
    """
    prim = spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    if cfg.reset_nested_physics:
        # PhysX tensor views cannot bind dynamic instance proxies. Materialize only
        # instanceable subtrees containing physics so reset views can control them.
        _deinstance_nested_physics(prim)
    # After de-instancing, so scenes inside those subtrees are editable too.
    deactivate_physics_scenes(prim)
    if cfg.shared_light_prim_paths:
        _move_shared_lights_out_of_env(prim, cfg.shared_light_prim_paths, cfg.shared_lights_root_path)
    return prim


@configclass
class BackgroundUsdFileCfg(UsdFileCfg):
    """USD spawn config for a background, with the settings of its spawn-time edits."""

    func: Callable = _spawn_background_from_usd

    reset_nested_physics: bool = True
    """Whether to de-instance subtrees that contain nested physics."""

    shared_light_prim_paths: list[str] = []
    """Paths of lights, relative to the background root, to move out of the environments."""

    shared_lights_root_path: str = "/World/shared_lights"
    """Prim outside the environments under which the shared lights are created."""
