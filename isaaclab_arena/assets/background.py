# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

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


@configclass
class BackgroundLightScaleCfg(UsdFileCfg):
    """USD background spawn configuration with an authored-light intensity multiplier."""

    light_intensity_scale: float = 1.0
    """Multiplier applied to lights in this background before cloning."""

    reset_nested_physics: bool = True
    """Whether to prepare nested physics for Arena reset views."""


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
        light_intensity_scale: float = 1.0,
        fixture_translation_offsets: dict[str, tuple[float, float, float]] | None = None,
        **kwargs,
    ):
        assert light_intensity_scale >= 0.0, "Background light intensity scale must be nonnegative."
        self.light_intensity_scale = light_intensity_scale
        """Multiplier for lights authored inside this background; leaves source USD files unchanged."""
        self.reset_nested_physics = reset_nested_physics
        """Whether to de-instance and reset physics nested in the USD."""
        if fixture_translation_offsets:
            from isaaclab_arena.assets.sources.translated_prims import create_usd_with_prim_translations

            assert (usd_path is None) != (usd_source is None), "Provide exactly one background USD source."
            source_path = usd_source.to_local_usd_path() if usd_source is not None else usd_path
            usd_path = create_usd_with_prim_translations(source_path, fixture_translation_offsets)
            usd_source = None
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
        """Return the USD spawner with this background's physics and lighting settings.

        The spawner deactivates the physics scenes authored in the USD. With reset_nested_physics, it also
        de-instances nested physics, so physics scenes inside those subtrees are deactivated too.
        """
        cfg = super()._get_spawn_cfg(activate_contact_sensors)
        if self.light_intensity_scale != 1.0:
            assert type(cfg) is UsdFileCfg, "Light scaling requires a standard background USD spawn config."
            values = {field.name: getattr(cfg, field.name) for field in fields(cfg) if field.init}
            values.update(
                func=_spawn_background_from_usd,
                light_intensity_scale=self.light_intensity_scale,
                reset_nested_physics=self.reset_nested_physics,
            )
            return BackgroundLightScaleCfg(**values)
        if self.reset_nested_physics:
            assert isinstance(cfg, UsdFileCfg), "Nested background physics requires a USD file spawner"
            cfg = cfg.copy()
            cfg.func = _spawn_background_from_usd
        return cfg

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
    if getattr(cfg, "reset_nested_physics", True):
        _deinstance_nested_physics(prim)
        # After de-instancing, so scenes inside those subtrees are editable too.
    deactivate_physics_scenes(prim)
    light_scale = getattr(cfg, "light_intensity_scale", 1.0)
    if light_scale != 1.0:
        from pxr import Usd, UsdLux

        for candidate in Usd.PrimRange(prim):
            if candidate.HasAPI(UsdLux.LightAPI):
                intensity = UsdLux.LightAPI(candidate).GetIntensityAttr()
                intensity.Set(intensity.Get() * light_scale)
    return prim
