# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


import copy
import pathlib
from abc import ABC
from typing import TYPE_CHECKING, Any

import isaaclab.sim as sim_utils

if TYPE_CHECKING:
    from isaaclab_arena.assets.hdr_image import HDRImage

from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR

from isaaclab_arena.affordances.openable import Openable
from isaaclab_arena.affordances.placeable import Placeable
from isaaclab_arena.affordances.pressable import Pressable
from isaaclab_arena.affordances.turnable import Turnable
from isaaclab_arena.assets.object import Object
from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.assets.object_utils import (
    EMPTY_ARTICULATION_INIT_STATE_CFG,
    RIGID_BODY_PROPS_HIGH_PRECISION,
    RIGID_BODY_PROPS_MEDIUM_PRECISION,
    get_fixture_joint_actuators,
    get_joint_drive_props,
    get_passive_joint_actuators,
)
from isaaclab_arena.assets.physics_config import ColliderDisabledCfg
from isaaclab_arena.assets.register import register_asset
from isaaclab_arena.assets.simready_constants import SIMREADY_CENTRAL_PHYSICS_VARIANTS, SIMREADY_PHYSICS_VARIANTS
from isaaclab_arena.assets.sources.base import UsdSource
from isaaclab_arena.assets.sources.lightwheel import LightwheelObjectUsdSource
from isaaclab_arena.assets.sources.simready_central import SimReadyCentralUsdSource
from isaaclab_arena.utils.pose import Pose


class LibraryObject(Object):
    """
    Base class for objects in the library which are defined in this file.
    These objects have class attributes (rather than instance attributes).
    """

    registry_name: str
    """Key of this asset class in the asset registry. An asset selection may set it on the object."""

    tags: list[str]
    usd_path: str | None = None
    usd_source: UsdSource | None = None
    object_type: ObjectType = ObjectType.RIGID
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    spawn_cfg_addon: dict[str, Any] = {}
    asset_cfg_addon: dict[str, Any] = {}

    def __init__(
        self,
        name: str | None = None,
        prim_path: str | None = None,
        initial_pose: Pose | None = None,
        scale: tuple[float, float, float] | None = None,
        **kwargs,
    ):
        """Create an object of this asset class.

        Args:
            name: Name of the object in the scene. Defaults to the registry name.
            prim_path: Prim path of the object. Defaults to ``{ENV_REGEX_NS}/<name>``.
            initial_pose: Initial pose of the object.
            scale: Scale of the object. Defaults to the asset's scale.
            **kwargs: Extra arguments passed to ``Object``.
        """
        assert "instance_name" not in kwargs, "instance_name was renamed to name; pass name= instead."
        name = name if name is not None else self.registry_name
        scale = scale if scale is not None else self.scale
        super().__init__(
            name=name,
            prim_path=prim_path,
            tags=list(self.tags),
            usd_path=self.usd_path,
            usd_source=self.usd_source,
            object_type=self.object_type,
            scale=scale,
            initial_pose=initial_pose,
            spawn_cfg_addon=self.spawn_cfg_addon,
            asset_cfg_addon=self.asset_cfg_addon,
            **kwargs,
        )


@register_asset
class CrackerBox(LibraryObject):
    """
    Encapsulates the pick-up object config for a pick-and-place environment.
    """

    registry_name = "cracker_box"
    tags = ["object"]
    usd_path = f"{ISAAC_NUCLEUS_DIR}/Props/YCB/Axis_Aligned_Physics/003_cracker_box.usd"


@register_asset
class MustardBottle(LibraryObject):
    """
    Encapsulates the pick-up object config for a pick-and-place environment.
    """

    registry_name = "mustard_bottle"
    tags = ["object"]
    usd_path = f"{ISAAC_NUCLEUS_DIR}/Props/YCB/Axis_Aligned_Physics/006_mustard_bottle.usd"


@register_asset
class SugarBox(LibraryObject):
    """
    Encapsulates the pick-up object config for a pick-and-place environment.
    """

    registry_name = "sugar_box"
    tags = ["object"]
    usd_path = f"{ISAAC_NUCLEUS_DIR}/Props/YCB/Axis_Aligned_Physics/004_sugar_box.usd"


@register_asset
class TomatoSoupCan(LibraryObject):
    """
    Encapsulates the pick-up object config for a pick-and-place environment.
    """

    registry_name = "tomato_soup_can"
    tags = ["object"]
    usd_path = f"{ISAAC_NUCLEUS_DIR}/Props/YCB/Axis_Aligned_Physics/005_tomato_soup_can.usd"


@register_asset
class PowerDrill(LibraryObject):
    """
    Encapsulates the pick-up object config for a pick-and-place environment.
    """

    registry_name = "power_drill"
    tags = ["object"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/power_drill_physics/power_drill_physics.usd"


@register_asset
class Microwave(LibraryObject, Openable):
    """A microwave oven."""

    registry_name = "microwave"
    tags = ["object", "openable"]
    usd_source = LightwheelObjectUsdSource(registry_type="fixtures", file_name="Microwave039", file_type="USD")
    object_type = ObjectType.ARTICULATION

    # Openable affordance parameters
    openable_joint_name = "microjoint"
    # TODO(qianl, 2026-12-15): Remove this calibration when Microwave039 authors viscous friction in USD.
    asset_cfg_addon = {"actuators": get_fixture_joint_actuators({openable_joint_name: 0.0})}
    openable_threshold = 0.5  # Bistate threshold (open > threshold, closed <= threshold)

    def __init__(self, name: str | None = None, prim_path: str | None = None, initial_pose: Pose | None = None):
        super().__init__(
            name=name,
            prim_path=prim_path,
            initial_pose=initial_pose,
            openable_joint_name=self.openable_joint_name,
            openable_threshold=self.openable_threshold,
        )


@register_asset
class Turntable(LibraryObject):
    """A fixed-base turntable whose disc spins about the vertical axis at a constant speed.

    The disc's USD drive sets the speed, so the asset has no Isaac Lab actuator: one would overwrite the drive's
    target velocity with zero on every step. Objects resting on the disc keep moving, so they never pass Arena's
    settle checks, such as placement pool validation and the ``objects_settled`` predicate.
    """

    registry_name = "turntable"
    tags = ["object"]
    # TODO(cvolk, 2026-11-26): Upload the USD to the Arena assets on S3 and load it from ARENA_NUCLEUS_DIR like the
    # other library objects. Until then it is read from this local path.
    usd_path = str(pathlib.Path.home() / ".cache/isaaclab_arena/local_assets/object_library/turntable/turntable.usda")
    object_type = ObjectType.ARTICULATION
    spawn_cfg_addon = {"fix_root_link": True}


@register_asset
class CoffeeMachine(LibraryObject, Pressable):
    """A Lightwheel coffee machine pressed at the right round button above its dispenser."""

    registry_name = "coffee_machine"
    tags = ["object", "pressable", "kitchen"]
    usd_source = LightwheelObjectUsdSource(registry_type="fixtures", file_name="CoffeeMachine108", file_type="USD")
    object_type = ObjectType.ARTICULATION
    pressable_joint_name = "CoffeeMachine108_Button001_joint"
    spawn_cfg_addon = {"fix_root_link": True}


@register_asset
class StandMixer(LibraryObject, Turnable):
    """
    Stand mixer with a knob that can be turned to different levels.
    """

    registry_name = "stand_mixer"
    tags = ["object", "turnable"]

    # TODO(xinjieyao, 2026.01.07): Trigger sync to production bucket for release.
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/lightwheel_StandMixer013/StandMixer013.usd"
    object_type = ObjectType.ARTICULATION

    # knob turnable affordance parameters
    turnable_joint_name = "knob_speed_joint"
    min_level_angle_deg = 40.0
    max_level_angle_deg = 280.0
    num_levels = 7


@register_asset
class OfficeTable(LibraryObject):
    """
    A basic office table.
    """

    registry_name = "office_table"
    tags = ["object"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Mimic/nut_pour_task/nut_pour_assets/table.usd"
    scale = (1.0, 1.0, 0.7)


@register_asset
class BlueSortingBin(LibraryObject):
    """
    A blue plastic sorting bin.
    """

    registry_name = "blue_sorting_bin"
    tags = ["object"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Mimic/exhaust_pipe_task/exhaust_pipe_assets/blue_sorting_bin.usd"
    scale = (4.0, 2.0, 1.0)


@register_asset
class BlueExhaustPipe(LibraryObject):
    """
    A blue exhaust pipe.
    """

    registry_name = "blue_exhaust_pipe"
    tags = ["object"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Mimic/exhaust_pipe_task/exhaust_pipe_assets/blue_exhaust_pipe.usd"
    scale = (0.55, 0.55, 1.4)


@register_asset
class BrownBox(LibraryObject):
    """
    A brown box.
    """

    registry_name = "brown_box"
    tags = ["object"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/brown_box/brown_box.usd"
    scale = (1.0, 1.0, 1.0)


@register_asset
class Mug(LibraryObject, Placeable):
    """
    A mug.
    """

    registry_name = "mug"
    tags = ["object"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Objects/Mug/mug.usd"
    scale = (1.0, 1.0, 1.0)

    # Placeable affordance parameters
    upright_axis_name = "z"
    orientation_threshold = 0.5

    def __init__(
        self,
        name: str | None = None,
        prim_path: str | None = None,
        initial_pose: Pose | None = None,
        scale: tuple[float, float, float] | None = None,
    ):
        super().__init__(
            name=name,
            prim_path=prim_path,
            initial_pose=initial_pose,
            scale=scale,
            upright_axis_name=self.upright_axis_name,
            orientation_threshold=self.orientation_threshold,
        )
        RIGID_BODY_PROPS = sim_utils.RigidBodyPropertiesCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            max_angular_velocity=1000.0,
            max_linear_velocity=1000.0,
            max_depenetration_velocity=5.0,
            disable_gravity=False,
        )
        self.object_cfg.spawn.rigid_props = RIGID_BODY_PROPS
        self.object_cfg.spawn.mass_props = sim_utils.MassPropertiesCfg(mass=0.25)


@register_asset
class GroundPlane(LibraryObject):
    """
    A ground plane.
    """

    registry_name = "ground_plane"
    tags = ["ground_plane"]
    # Setting a global prim path for the ground plane. Will not get repeated for each environment.
    default_prim_path = "/World/GroundPlane"
    object_type = ObjectType.BASE
    default_spawner_cfg = GroundPlaneCfg()

    def __init__(
        self,
        name: str | None = None,
        prim_path: str | None = default_prim_path,
        initial_pose: Pose | None = None,
        spawner_cfg: sim_utils.GroundPlaneCfg = default_spawner_cfg,
    ):
        super().__init__(name=name, prim_path=prim_path, initial_pose=initial_pose, spawner_cfg=spawner_cfg)


@register_asset
class Sphere(LibraryObject):
    """
    A sphere with rigid body physics (dynamic by default).
    """

    registry_name = "sphere"
    tags = ["object"]
    scale = (1.0, 1.0, 1.0)
    default_spawner_cfg = sim_utils.SphereCfg(
        radius=0.1,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.2)),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            max_angular_velocity=1000.0,
            max_linear_velocity=1000.0,
            max_depenetration_velocity=5.0,
            disable_gravity=False,
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.25),
    )

    def __init__(
        self,
        name: str | None = None,
        prim_path: str | None = None,
        initial_pose: Pose | None = None,
        scale: tuple[float, float, float] | None = None,
        spawner_cfg: sim_utils.SphereCfg = default_spawner_cfg,
    ):
        super().__init__(
            name=name,
            prim_path=prim_path,
            initial_pose=initial_pose,
            scale=scale,
            spawner_cfg=spawner_cfg,
        )


class LightBase(LibraryObject, ABC):
    """Abstract base for spawnable lights.

    Concrete subclasses set default_spawner_cfg to an Isaac Lab light cfg.
    """

    object_type = ObjectType.BASE
    tags = ["light"]

    default_intensity: float
    """Intensity the light is lit at by default, and the intensity ``on()`` restores."""

    def __init__(self, *args, spawner_cfg: sim_utils.LightCfg, **kwargs):
        # Deep-copy here to avoid altering the shared class default.
        super().__init__(*args, spawner_cfg=copy.deepcopy(spawner_cfg), **kwargs)

    def on(self, intensity: float | None = None) -> None:
        """Turn the light on, at ``intensity`` if given, else at the class default intensity."""
        self.set_intensity(intensity if intensity is not None else self.default_intensity)

    def off(self) -> None:
        """Turn the light off (intensity 0)."""
        self.set_intensity(0.0)

    def set_intensity(self, intensity: float) -> None:
        """Set the light's intensity."""
        assert intensity >= 0.0, f"Light intensity must be non-negative, got {intensity}."
        self.spawner_cfg.intensity = intensity
        self.object_cfg = self._init_object_cfg()

    def set_color(self, color: tuple[float, float, float]) -> None:
        """Set the light's RGB color, with each channel in [0, 1]."""
        assert len(color) == 3, f"Light color must be an (r, g, b) triple, got {color}."
        assert all(0.0 <= c <= 1.0 for c in color), f"Light color channels must be in [0, 1], got {color}."
        self.spawner_cfg.color = tuple(color)
        self.object_cfg = self._init_object_cfg()

    def set_color_temperature(self, color_temperature: float) -> None:
        """Enable and set the light's white-point color temperature in Kelvin.

        The range is limited to [1000, 10000] K, the valid range documented by Isaac Lab's light cfg.
        """
        assert (
            1000.0 <= color_temperature <= 10000.0
        ), f"Light color temperature must be in [1000, 10000] K, got {color_temperature}."
        self.spawner_cfg.enable_color_temperature = True
        self.spawner_cfg.color_temperature = color_temperature
        self.object_cfg = self._init_object_cfg()


@register_asset
class DomeLight(LightBase):
    """A dome light, optionally textured with an HDR image environment map.

    The light can be used plain (uniform color) or combined with an HDR image
    texture via :meth:`add_hdr`::

        hdr = hdr_registry.get_hdr_by_name("home_office_robolab")()
        dome_light = asset_registry.get_asset_by_name("light")()
        dome_light.add_hdr(hdr)

    You can also pass the HDRImage instance directly to the constructor::

        hdr = hdr_registry.get_hdr_by_name("home_office_robolab")()
        dome_light = asset_registry.get_asset_by_name("light")(hdr=hdr)
    """

    registry_name = "light"
    # Setting a global prim path for the dome light. Will not get repeated for each environment.
    default_prim_path = "/World/Light"
    default_intensity = 1500.0
    default_spawner_cfg = sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=default_intensity)

    spawner_cfg: sim_utils.DomeLightCfg
    """Narrows the base-class spawner cfg type to ``DomeLightCfg`` for this asset."""

    def __init__(
        self,
        name: str | None = None,
        prim_path: str | None = default_prim_path,
        initial_pose: Pose | None = None,
        spawner_cfg: sim_utils.DomeLightCfg = default_spawner_cfg,
        hdr: "HDRImage | str | None" = None,  # noqa: F821
        intensity: float | None = None,
        color: tuple[float, float, float] | None = None,
    ):
        """Create a dome light.

        Args:
            name: Name of this light instance.
            prim_path: USD prim path of the light.
            initial_pose: Pose of the light.
            spawner_cfg: Isaac Lab light config the light starts from.
            hdr: An HDRImage instance, or the registered name of one, to use as the environment map.
            intensity: Overrides the intensity of ``spawner_cfg`` if given.
            color: Overrides the RGB color of ``spawner_cfg`` if given.
        """
        from isaaclab_arena.assets.registries import HDRImageRegistry
        from isaaclab_arena.variations.hdr_image_variation import HDRImageVariation
        from isaaclab_arena.variations.light_color_temperature_variation import LightColorTemperatureVariation
        from isaaclab_arena.variations.light_color_variation import LightColorVariation
        from isaaclab_arena.variations.light_intensity_variation import LightIntensityVariation

        super().__init__(name=name, prim_path=prim_path, initial_pose=initial_pose, spawner_cfg=spawner_cfg)
        if isinstance(hdr, str):
            hdr = HDRImageRegistry().get_hdr_by_name(hdr)()
        if hdr is not None:
            self.add_hdr(hdr)
        if intensity is not None:
            self.set_intensity(intensity)
        if color is not None:
            self.set_color(tuple(color))
        self.add_variation(HDRImageVariation(self))
        self.add_variation(LightIntensityVariation(self))
        self.add_variation(LightColorVariation(self))
        self.add_variation(LightColorTemperatureVariation(self))

    def add_hdr(self, hdr: "HDRImage") -> None:  # noqa: F821
        """Attach an HDR environment map texture to this dome light.

        Args:
            hdr: An :class:`HDRImage` instance.
        """
        from isaaclab_arena.assets.hdr_image import HDRImage

        assert isinstance(hdr, HDRImage), f"Expected an HDRImage instance, got {type(hdr)}"
        # Apply the HDR texture in place, preserving user-specified intensity, color, etc.
        self.spawner_cfg.texture_file = hdr.texture_file
        self.spawner_cfg.texture_format = hdr.texture_format  # type: ignore[assignment]
        self.spawner_cfg.visible_in_primary_ray = True
        self.object_cfg = self._init_object_cfg()


@register_asset
class DirectionalLight(LightBase):
    """A distant (directional) light, emulating a far-away source such as the sun.

    The light emits parallel rays along its local -Z axis.
    """

    registry_name = "directional_light"
    default_prim_path = "/World/DirectionalLight"
    default_intensity = 1000.0
    default_spawner_cfg = sim_utils.DistantLightCfg(intensity=default_intensity)
    default_initial_pose = Pose(position_xyz=(0.0, 0.0, 5.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0))

    spawner_cfg: sim_utils.DistantLightCfg

    def __init__(
        self,
        name: str | None = None,
        prim_path: str | None = default_prim_path,
        initial_pose: Pose | None = None,
        spawner_cfg: sim_utils.DistantLightCfg = default_spawner_cfg,
    ):
        from isaaclab_arena.variations.light_color_temperature_variation import LightColorTemperatureVariation
        from isaaclab_arena.variations.light_color_variation import LightColorVariation
        from isaaclab_arena.variations.light_direction_variation import LightDirectionVariation
        from isaaclab_arena.variations.light_intensity_variation import LightIntensityVariation

        super().__init__(
            name=name,
            prim_path=prim_path,
            initial_pose=initial_pose if initial_pose is not None else self.default_initial_pose,
            spawner_cfg=spawner_cfg,
        )
        self.add_variation(LightDirectionVariation(self))
        self.add_variation(LightIntensityVariation(self))
        self.add_variation(LightColorVariation(self))
        self.add_variation(LightColorTemperatureVariation(self))

    def set_orientation(self, rotation_xyzw: tuple[float, float, float, float]) -> None:
        """Set the light's orientation."""
        position_xyz = self.initial_pose.position_xyz if self.initial_pose is not None else (0.0, 0.0, 0.0)
        self.initial_pose = Pose(position_xyz=position_xyz, rotation_xyzw=tuple(rotation_xyzw))
        self.object_cfg = self._init_object_cfg()

    def set_dome_light(self, dome_light: LightBase) -> None:
        """Register a dome light for the direction variation to dim when it activates."""
        self.get_variation("direction").set_dome_light(dome_light)


@register_asset
class SphereLight(LightBase):
    """A sphere light with intensity and color variations."""

    registry_name = "sphere_light"
    default_prim_path = "{ENV_REGEX_NS}/sphere_light"
    default_intensity = 5000.0
    default_spawner_cfg = sim_utils.SphereLightCfg(intensity=default_intensity, radius=0.5)
    default_initial_pose = Pose(position_xyz=(0.0, -0.6, 0.7), rotation_xyzw=(0.0, 0.0, 0.0, 1.0))

    spawner_cfg: sim_utils.SphereLightCfg

    def __init__(
        self,
        name: str | None = None,
        prim_path: str | None = default_prim_path,
        initial_pose: Pose | None = None,
        spawner_cfg: sim_utils.SphereLightCfg = default_spawner_cfg,
        intensity: float | None = None,
        radius: float | None = None,
        color: tuple[float, float, float] | None = None,
    ):
        """Create a sphere light.

        Args:
            name: Name of this light instance.
            prim_path: USD prim path of the light.
            initial_pose: Pose of the light. Defaults to ``default_initial_pose``.
            spawner_cfg: Isaac Lab light config the light starts from.
            intensity: Overrides the intensity of ``spawner_cfg`` if given.
            radius: Overrides the sphere radius of ``spawner_cfg`` if given.
            color: Overrides the RGB color of ``spawner_cfg`` if given.
        """
        from isaaclab_arena.variations.light_color_variation import LightColorVariation
        from isaaclab_arena.variations.light_intensity_variation import LightIntensityVariation

        super().__init__(
            name=name,
            prim_path=prim_path,
            initial_pose=initial_pose if initial_pose is not None else self.default_initial_pose,
            spawner_cfg=spawner_cfg,
        )
        if intensity is not None:
            self.set_intensity(intensity)
        if radius is not None:
            self.set_radius(radius)
        if color is not None:
            self.set_color(tuple(color))
        self.add_variation(LightIntensityVariation(self))
        self.add_variation(LightColorVariation(self))

    def set_radius(self, radius: float) -> None:
        """Set the radius of the light sphere."""
        assert radius > 0.0, f"Sphere light radius must be positive, got {radius}."
        self.spawner_cfg.radius = radius
        self.object_cfg = self._init_object_cfg()


@register_asset
class DexCube(LibraryObject):
    """
    A cube.
    """

    registry_name = "dex_cube"
    tags = ["object"]
    usd_path = f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd"
    scale = (0.8, 0.8, 0.8)


@register_asset
class Peg(LibraryObject):
    """
    A peg.
    """

    registry_name = "peg"
    tags = ["object"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Factory/factory_peg_8mm.usd"
    object_type = ObjectType.ARTICULATION
    scale = (3.0, 3.0, 3.0)
    spawn_cfg_addon = {
        "rigid_props": RIGID_BODY_PROPS_HIGH_PRECISION,
        "mass_props": sim_utils.MassPropertiesCfg(mass=0.019),
        "collision_props": sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
    }
    asset_cfg_addon = {
        "init_state": EMPTY_ARTICULATION_INIT_STATE_CFG,
    }


@register_asset
class Hole(LibraryObject):
    """
    A hole.
    """

    registry_name = "hole"
    tags = ["object"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Factory/factory_hole_8mm.usd"
    object_type = ObjectType.ARTICULATION
    scale = (3.0, 3.0, 3.0)
    spawn_cfg_addon = {
        "rigid_props": RIGID_BODY_PROPS_HIGH_PRECISION,
        "mass_props": sim_utils.MassPropertiesCfg(mass=0.05),
        "collision_props": sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
    }
    asset_cfg_addon = {
        "init_state": EMPTY_ARTICULATION_INIT_STATE_CFG,
    }


@register_asset
class SmallGear(LibraryObject):
    """
    A small gear.
    """

    registry_name = "small_gear"
    tags = ["object"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Factory/factory_gear_small.usd"
    object_type = ObjectType.ARTICULATION
    scale = (2.0, 2.0, 2.0)
    spawn_cfg_addon = {
        "rigid_props": RIGID_BODY_PROPS_MEDIUM_PRECISION,
        "mass_props": sim_utils.MassPropertiesCfg(mass=0.019),
        "collision_props": sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
    }
    asset_cfg_addon = {
        "init_state": EMPTY_ARTICULATION_INIT_STATE_CFG,
    }


@register_asset
class LargeGear(LibraryObject):
    """
    A large gear.
    """

    registry_name = "large_gear"
    tags = ["object"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Factory/factory_gear_large.usd"
    object_type = ObjectType.ARTICULATION
    scale = (2.0, 2.0, 2.0)
    spawn_cfg_addon = {
        "rigid_props": RIGID_BODY_PROPS_MEDIUM_PRECISION,
        "mass_props": sim_utils.MassPropertiesCfg(mass=0.019),
        "collision_props": sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
    }
    asset_cfg_addon = {
        "init_state": EMPTY_ARTICULATION_INIT_STATE_CFG,
    }


@register_asset
class GearBase(LibraryObject):
    """
    Gear base.
    """

    registry_name = "gear_base"
    tags = ["object"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Factory/factory_gear_base.usd"
    object_type = ObjectType.ARTICULATION
    scale = (2.0, 2.0, 2.0)
    spawn_cfg_addon = {
        "rigid_props": RIGID_BODY_PROPS_MEDIUM_PRECISION,
        "mass_props": sim_utils.MassPropertiesCfg(mass=0.05),
        "collision_props": sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
    }
    asset_cfg_addon = {
        "init_state": EMPTY_ARTICULATION_INIT_STATE_CFG,
    }


@register_asset
class MediumGear(LibraryObject):
    """
    A medium gear.
    """

    registry_name = "medium_gear"
    tags = ["object"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Factory/factory_gear_medium.usd"
    object_type = ObjectType.ARTICULATION
    scale = (2.0, 2.0, 2.0)
    spawn_cfg_addon = {
        "rigid_props": RIGID_BODY_PROPS_MEDIUM_PRECISION,
        "mass_props": sim_utils.MassPropertiesCfg(mass=0.019),
        "collision_props": sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
    }
    asset_cfg_addon = {
        "init_state": EMPTY_ARTICULATION_INIT_STATE_CFG,
    }


@register_asset
class Broccoli(LibraryObject):
    """
    Brocolli
    """

    registry_name = "broccoli"
    tags = ["object", "vegetable", "graspable"]
    usd_source = LightwheelObjectUsdSource(registry_type="objects", file_name="Broccoli015", file_type="USD")


@register_asset
class SweetPotato(LibraryObject):
    """
    SweetPotato
    """

    registry_name = "sweet_potato"
    tags = ["object", "vegetable", "graspable"]
    usd_source = LightwheelObjectUsdSource(registry_type="objects", file_name="SweetPotato005", file_type="USD")
    scale = (1.5, 1.5, 1.5)


@register_asset
class GreenApple(LibraryObject):
    """
    Green apple
    """

    registry_name = "green_apple"
    tags = ["object", "fruit", "graspable"]
    usd_source = LightwheelObjectUsdSource(
        registry_type="objects", registry_name=["apple"], file_name="Apple029", file_type="USD"
    )


@register_asset
class Sponge(LibraryObject):
    """
    Kitchen sponge with a scouring pad
    """

    registry_name = "sponge"
    tags = ["object", "graspable"]
    usd_source = LightwheelObjectUsdSource(
        registry_type="objects", registry_name=["sponge"], file_name="Sponge012", file_type="USD"
    )


@register_asset
class FryingPan(LibraryObject, Placeable):
    """Silver frying pan with a handle extending from the bowl toward negative local Y."""

    registry_name = "frying_pan"
    tags = ["object", "graspable"]
    usd_source = LightwheelObjectUsdSource(registry_type="objects", file_name="Pan002", file_type="USD")
    spawn_cfg_addon = {
        "mass_props": sim_utils.MassPropertiesCfg(mass=0.7),
    }


@register_asset
class Jug(LibraryObject):
    """
    Jug
    """

    registry_name = "jug"
    tags = ["object", "graspable"]
    usd_source = LightwheelObjectUsdSource(registry_type="objects", file_name="Jug005", file_type="USD")
    scale = (2.0, 2.0, 2.0)


@register_asset
class BeerBottle(LibraryObject):
    """
    Beer Bottle
    """

    registry_name = "beer_bottle"
    tags = ["object", "graspable"]
    usd_source = LightwheelObjectUsdSource(registry_type="objects", file_name="beer016", file_type="USD")
    scale = (1.2, 1.2, 1.2)


@register_asset
class RedCube(LibraryObject):
    """
    A red cube.
    """

    registry_name = "red_cube"
    tags = ["object"]

    usd_path = f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/red_block.usd"

    scale = (0.02, 0.02, 0.02)


@register_asset
class GreenCube(LibraryObject):
    """
    A green cube.
    """

    registry_name = "green_cube"
    tags = ["object"]

    usd_path = f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/green_block.usd"
    scale = (0.02, 0.02, 0.02)


@register_asset
class RedContainer(LibraryObject):
    """
    A red container.
    """

    registry_name = "red_container"
    tags = ["object"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/isaac_container/container_h20_red_box_colliders.usd"
    scale = (0.5, 0.5, 0.5)


@register_asset
class GreenContainer(LibraryObject):
    """
    A green container.
    """

    registry_name = "green_container"
    tags = ["object"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/isaac_container/container_h20_green_box_colliders.usd"
    )
    scale = (0.5, 0.5, 0.5)


@register_asset
class PurpleCrate(LibraryObject):
    """A purple KLT container."""

    registry_name = "purple_crate"
    tags = ["object", "container"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/KLT_Bin/small_KLT.usd"


@register_asset
class BlueBlockBasicRobolab(LibraryObject):
    # TODO(cvolk): pick_and_place success termination does not consistently trigger
    # with this asset even when the block is placed in the destination.
    registry_name = "blue_block_basic_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/basic/blue_block.usd"


@register_asset
class GreenBlockBasicRobolab(LibraryObject):
    registry_name = "green_block_basic_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/basic/green_block.usd"


@register_asset
class RedBlockBasicRobolab(LibraryObject):
    registry_name = "red_block_basic_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/basic/red_block.usd"


@register_asset
class YellowBlockBasicRobolab(LibraryObject):
    registry_name = "yellow_block_basic_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/basic/yellow_block.usd"


@register_asset
class Avocado01FruitsVeggiesRobolab(LibraryObject):
    registry_name = "avocado01_fruits_veggies_robolab"
    tags = ["object", "graspable", "food", "fruit", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/fruits_veggies/avocado01.usd"
    )


@register_asset
class Lemon01FruitsVeggiesRobolab(LibraryObject):
    registry_name = "lemon_01_fruits_veggies_robolab"
    tags = ["object", "graspable", "food", "fruit", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/fruits_veggies/lemon_01.usd"
    )


@register_asset
class Lemon02FruitsVeggiesRobolab(LibraryObject):
    registry_name = "lemon_02_fruits_veggies_robolab"
    tags = ["object", "graspable", "food", "fruit", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/fruits_veggies/lemon_02.usd"
    )


@register_asset
class Lime01FruitsVeggiesRobolab(LibraryObject):
    registry_name = "lime01_fruits_veggies_robolab"
    tags = ["object", "graspable", "food", "fruit", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/fruits_veggies/lime01.usd"
    )


@register_asset
class Lychee01FruitsVeggiesRobolab(LibraryObject):
    registry_name = "lychee01_fruits_veggies_robolab"
    tags = ["object", "graspable", "food", "fruit", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/fruits_veggies/lychee01.usd"
    )


@register_asset
class Orange01FruitsVeggiesRobolab(LibraryObject):
    registry_name = "orange_01_fruits_veggies_robolab"
    tags = ["object", "graspable", "food", "fruit", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/fruits_veggies/orange_01.usd"
    )
    # The stem collider occasionally produces unrealistically high velocities during grasping.
    spawn_cfg_addon = {"prim_physics": {"orange_01_inst/Orange_01/OrangeStem": ColliderDisabledCfg()}}


@register_asset
class Orange02FruitsVeggiesRobolab(LibraryObject):
    registry_name = "orange_02_fruits_veggies_robolab"
    tags = ["object", "graspable", "food", "fruit", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/fruits_veggies/orange_02.usd"
    )


@register_asset
class Pomegranate01FruitsVeggiesRobolab(LibraryObject):
    registry_name = "pomegranate01_fruits_veggies_robolab"
    tags = ["object", "graspable", "food", "fruit", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/fruits_veggies/pomegranate01.usd"


@register_asset
class RedOnionFruitsVeggiesRobolab(LibraryObject):
    registry_name = "red_onion_fruits_veggies_robolab"
    tags = ["object", "graspable", "food", "fruit", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/fruits_veggies/red_onion.usd"
    )


@register_asset
class HammerHandalRobolab(LibraryObject):
    registry_name = "hammer_handal_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/hammer.usd"


@register_asset
class BlackHammerRobolab(LibraryObject):
    registry_name = "black_hammer_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/hammer_1.usd"


@register_asset
class WoodHammerRobolab(LibraryObject):
    registry_name = "wood_hammer_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/hammer_2.usd"


@register_asset
class RedHammerRobolab(LibraryObject):
    registry_name = "red_hammer_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/hammer_3.usd"


@register_asset
class Hammer4HandalRobolab(LibraryObject):
    registry_name = "hammer_4_handal_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/hammer_4.usd"


@register_asset
class Hammer5HandalRobolab(LibraryObject):
    registry_name = "hammer_5_handal_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/hammer_5.usd"


@register_asset
class BlueHammerRobolab(LibraryObject):
    registry_name = "blue_hammer_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/hammer_6.usd"


@register_asset
class Hammer7HandalRobolab(LibraryObject):
    registry_name = "hammer_7_handal_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/hammer_7.usd"


@register_asset
class Hammer8HandalRobolab(LibraryObject):
    registry_name = "hammer_8_handal_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/hammer_8.usd"


@register_asset
class LadleHandalRobolab(LibraryObject):
    registry_name = "ladle_handal_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/ladle.usd"


@register_asset
class MeasuringCupsHandalRobolab(LibraryObject):
    registry_name = "measuring_cups_handal_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/measuring_cups.usd"
    )


@register_asset
class MeasuringCups1HandalRobolab(LibraryObject):
    registry_name = "measuring_cups_1_handal_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/measuring_cups_1.usd"
    )


@register_asset
class MeasuringSpoonHandalRobolab(LibraryObject):
    registry_name = "measuring_spoon_handal_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/measuring_spoon.usd"
    )


@register_asset
class SaladTongsHandalRobolab(LibraryObject):
    registry_name = "salad_tongs_handal_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/salad_tongs.usd"


@register_asset
class ServingSpoonHandalRobolab(LibraryObject):
    registry_name = "serving_spoon_handal_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/serving_spoon.usd"


@register_asset
class ServingSpoonsHandalRobolab(LibraryObject):
    registry_name = "serving_spoons_handal_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/serving_spoons.usd"
    )


@register_asset
class SpoonHandalRobolab(LibraryObject):
    registry_name = "spoon_handal_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/spoon.usd"


@register_asset
class Spoon1HandalRobolab(LibraryObject):
    registry_name = "spoon_1_handal_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/spoon_1.usd"


@register_asset
class Spoon2HandalRobolab(LibraryObject):
    registry_name = "spoon_2_handal_robolab"
    tags = ["object", "graspable", "tool", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/handal/spoon_2.usd"


@register_asset
class AlphabetSoupCanHopeRobolab(LibraryObject):
    registry_name = "alphabet_soup_can_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/alphabet_soup_can.usd"
    )


@register_asset
class BbqSauceBottleHopeRobolab(LibraryObject):
    registry_name = "bbq_sauce_bottle_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/bbq_sauce_bottle.usd"
    )
    scale = (0.9, 0.9, 1.4)


@register_asset
class ButterHopeRobolab(LibraryObject):
    registry_name = "butter_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/butter.usd"


@register_asset
class CannedMushroomsHopeRobolab(LibraryObject):
    registry_name = "canned_mushrooms_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/canned_mushrooms.usd"
    )


@register_asset
class CannedPeachesHopeRobolab(LibraryObject):
    registry_name = "canned_peaches_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/canned_peaches.usd"


@register_asset
class CannedTunaHopeRobolab(LibraryObject):
    registry_name = "canned_tuna_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/canned_tuna.usd"


@register_asset
class ChocolatePuddingMixHopeRobolab(LibraryObject):
    registry_name = "chocolate_pudding_mix_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/chocolate_pudding_mix.usd"
    )


@register_asset
class CornCanHopeRobolab(LibraryObject):
    registry_name = "corn_can_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/corn_can.usd"


@register_asset
class CreamCheeseHopeRobolab(LibraryObject):
    registry_name = "cream_cheese_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/cream_cheese.usd"


@register_asset
class GranolaBarsHopeRobolab(LibraryObject):
    registry_name = "granola_bars_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/granola_bars.usd"


@register_asset
class GreenBeansCanHopeRobolab(LibraryObject):
    registry_name = "green_beans_can_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/green_beans_can.usd"


@register_asset
class KetchupBottleHopeRobolab(LibraryObject):
    registry_name = "ketchup_bottle_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/ketchup_bottle.usd"
    scale = (0.8, 0.8, 1.2)


@register_asset
class MacaroniAndCheeseHopeRobolab(LibraryObject):
    registry_name = "macaroni_and_cheese_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/macaroni_and_cheese.usd"
    )


@register_asset
class MayonnaiseBottleHopeRobolab(LibraryObject):
    registry_name = "mayonnaise_bottle_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/mayonnaise_bottle.usd"
    )
    scale = (0.9, 0.9, 1.2)


@register_asset
class MilkCartonHopeRobolab(LibraryObject):
    registry_name = "milk_carton_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/milk_carton.usd"


@register_asset
class MustardBottleHopeRobolab(LibraryObject):
    registry_name = "mustard_bottle_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/mustard_bottle.usd"


@register_asset
class OatmealRaisinCookiesHopeRobolab(LibraryObject):
    registry_name = "oatmeal_raisin_cookies_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/oatmeal_raisin_cookies.usd"
    )


@register_asset
class OrangeJuiceCartonHopeRobolab(LibraryObject):
    registry_name = "orange_juice_carton_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/orange_juice_carton.usd"
    )


@register_asset
class ParmesanCheeseCanisterHopeRobolab(LibraryObject):
    registry_name = "parmesan_cheese_canister_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/parmesan_cheese_canister.usd"


@register_asset
class PeasAndCarrotsHopeRobolab(LibraryObject):
    registry_name = "peas_and_carrots_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/peas_and_carrots.usd"
    )


@register_asset
class PineappleSlicesCanHopeRobolab(LibraryObject):
    registry_name = "pineapple_slices_can_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/pineapple_slices_can.usd"
    )


@register_asset
class PittedCherriesHopeRobolab(LibraryObject):
    registry_name = "pitted_cherries_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/pitted_cherries.usd"


@register_asset
class PopcornBoxHopeRobolab(LibraryObject):
    registry_name = "popcorn_box_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/popcorn_box.usd"


@register_asset
class RaisinBoxHopeRobolab(LibraryObject):
    registry_name = "raisin_box_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/raisin_box.usd"


@register_asset
class RanchDressingHopeRobolab(LibraryObject):
    registry_name = "ranch_dressing_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/ranch_dressing.usd"
    scale = (0.8, 0.8, 1.2)


@register_asset
class SpaghettiHopeRobolab(LibraryObject):
    registry_name = "spaghetti_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/spaghetti.usd"


@register_asset
class TomatoSauceCanHopeRobolab(LibraryObject):
    registry_name = "tomato_sauce_can_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/tomato_sauce_can.usd"
    )


@register_asset
class YogurtCupHopeRobolab(LibraryObject):
    registry_name = "yogurt_cup_hope_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hope/yogurt_cup.usd"


@register_asset
class BbqSauceBottleHot3DRobolab(LibraryObject):
    registry_name = "bbq_sauce_bottle_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/bbq_sauce_bottle.usd"
    )


@register_asset
class BirdhouseHot3DRobolab(LibraryObject):
    registry_name = "birdhouse_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/birdhouse.usd"


@register_asset
class CeramicMugHot3DRobolab(LibraryObject):
    registry_name = "ceramic_mug_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/ceramic_mug.usd"


@register_asset
class ClayPlatesHot3DRobolab(LibraryObject):
    registry_name = "clay_plates_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/clay_plates.usd"


@register_asset
class CoffeePotHot3DRobolab(LibraryObject):
    registry_name = "coffee_pot_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/coffee_pot.usd"


@register_asset
class ComputerMouseHot3DRobolab(LibraryObject):
    registry_name = "computer_mouse_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/computer_mouse.usd"
    # The decomposed collider can launch the mouse off the desk at reset under OVPhysX.
    spawn_cfg_addon = {
        "mesh_collision_props": sim_utils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name="convexHull"),
    }


@register_asset
class DumbbellHot3DRobolab(LibraryObject):
    registry_name = "dumbbell_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/dumbbell.usd"


@register_asset
class FoamRollerHot3DRobolab(LibraryObject):
    registry_name = "foam_roller_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/foam_roller.usd"


@register_asset
class FrozenVegetableBlockHot3DRobolab(LibraryObject):
    registry_name = "frozen_vegetable_block_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/frozen_vegetable_block.usd"


@register_asset
class FrozenWafflesHot3DRobolab(LibraryObject):
    registry_name = "frozen_waffles_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/frozen_waffles.usd"


@register_asset
class GlassesHot3DRobolab(LibraryObject):
    registry_name = "glasses_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/glasses.usd"


@register_asset
class KeyboardHot3DRobolab(LibraryObject):
    registry_name = "keyboard_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/keyboard.usd"


@register_asset
class LizardFigurineHot3DRobolab(LibraryObject):
    registry_name = "lizard_figurine_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/lizard_figurine.usd"
    )


@register_asset
class MarkerHot3DRobolab(LibraryObject):
    registry_name = "marker_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/marker.usd"


@register_asset
class MegaphoneHot3DRobolab(LibraryObject):
    registry_name = "megaphone_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/megaphone.usd"


@register_asset
class MilkCartonHot3DRobolab(LibraryObject):
    registry_name = "milk_carton_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/milk_carton.usd"


@register_asset
class MugHot3DRobolab(LibraryObject):
    registry_name = "mug_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/mug.usd"


@register_asset
class MustardBottleHot3DRobolab(LibraryObject):
    registry_name = "mustard_bottle_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/mustard_bottle.usd"


@register_asset
class OrangeJuiceCartonHot3DRobolab(LibraryObject):
    registry_name = "orange_juice_carton_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/orange_juice_carton.usd"
    )


@register_asset
class ParmesanCheeseCanisterHot3DRobolab(LibraryObject):
    registry_name = "parmesan_cheese_canister_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/parmesan_cheese_canister.usd"


@register_asset
class PitcherHot3DRobolab(LibraryObject):
    registry_name = "pitcher_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/pitcher.usd"


@register_asset
class PotatoMasherHot3DRobolab(LibraryObject):
    registry_name = "potato_masher_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/potato_masher.usd"


@register_asset
class RemoteControlHot3DRobolab(LibraryObject):
    registry_name = "remote_control_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/remote_control.usd"


@register_asset
class RubiksCubeHot3DRobolab(LibraryObject):
    registry_name = "rubiks_cube_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/rubiks_cube.usd"


@register_asset
class SaladDressingBottleHot3DRobolab(LibraryObject):
    registry_name = "salad_dressing_bottle_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/salad_dressing_bottle.usd"
    )


@register_asset
class SmartphoneHot3DRobolab(LibraryObject):
    registry_name = "smartphone_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/smartphone.usd"


@register_asset
class SoupCanHot3DRobolab(LibraryObject):
    registry_name = "soup_can_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/soup_can.usd"


@register_asset
class SpatulaHot3DRobolab(LibraryObject):
    registry_name = "spatula_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/spatula.usd"


@register_asset
class StorageBoxHot3DRobolab(LibraryObject):
    registry_name = "storage_box_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/storage_box.usd"


@register_asset
class TomatoSauceCanHot3DRobolab(LibraryObject):
    registry_name = "tomato_sauce_can_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/tomato_sauce_can.usd"
    )


@register_asset
class WoodenBowlHot3DRobolab(LibraryObject):
    registry_name = "wooden_bowl_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/wooden_bowl.usd"


@register_asset
class WoodenSpoonsHot3DRobolab(LibraryObject):
    registry_name = "wooden_spoons_hot3d_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/hot3d/wooden_spoons.usd"


@register_asset
class Apple01ObjaverseRobolab(LibraryObject):
    registry_name = "apple_01_objaverse_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/objaverse/apple_01.usd"
    # Objaverse meshes ship at roughly 100x real-world scale; downscale to a realistic apple size.
    scale = (0.01, 0.01, 0.01)


@register_asset
class Apple02ObjaverseRobolab(LibraryObject):
    registry_name = "apple_02_objaverse_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/objaverse/apple_02.usd"
    # Unlike apple_01, this mesh has no root scale to replace and already measures ~7.5cm.


@register_asset
class Bagel00ObjaverseRobolab(LibraryObject):
    registry_name = "bagel_00_objaverse_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/objaverse/bagel_00.usd"


@register_asset
class Bagel06ObjaverseRobolab(LibraryObject):
    registry_name = "bagel_06_objaverse_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/objaverse/bagel_06.usd"


@register_asset
class Bagel07ObjaverseRobolab(LibraryObject):
    registry_name = "bagel_07_objaverse_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/objaverse/bagel_07.usd"


@register_asset
class Baguette02ObjaverseRobolab(LibraryObject):
    registry_name = "baguette_02_objaverse_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/objaverse/baguette_02.usd"
    )


@register_asset
class GregorysCoffeeCupObjaverseRobolab(LibraryObject):
    registry_name = "gregorys_coffee_cup_objaverse_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/objaverse/gregorys_coffee_cup.usd"


@register_asset
class LunchbagObjaverseRobolab(LibraryObject):
    registry_name = "lunchbag_objaverse_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/objaverse/lunchbag.usd"


@register_asset
class RedBellPepperObjaverseRobolab(LibraryObject):
    registry_name = "red_bell_pepper_objaverse_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/objaverse/red_bell_pepper.usd"
    )


@register_asset
class SnickersBarObjaverseRobolab(LibraryObject):
    registry_name = "snickers_bar_objaverse_robolab"
    tags = ["object", "graspable", "food", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/objaverse/snickers_bar.usd"
    )


@register_asset
class BananaYcbRobolab(LibraryObject):
    registry_name = "banana_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/banana.usd"


@register_asset
class BowlYcbRobolab(LibraryObject):
    registry_name = "bowl_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/bowl.usd"


# TODO(qianl, 2026-10-01): This is a temporary asset for offline clutter settling. Delete once we support spawn_cfg_addon
# though env yaml or clutter on supports dynamic supports.
@register_asset
class KinematicBowlYcbRobolab(BowlYcbRobolab):
    """YCB bowl fixed in place for offline clutter settling."""

    registry_name = "kinematic_bowl_ycb_robolab"
    spawn_cfg_addon = {"rigid_props": sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True)}


@register_asset
class BrickYcbRobolab(LibraryObject):
    registry_name = "brick_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/brick.usd"


@register_asset
class CheezItYcbRobolab(LibraryObject):
    registry_name = "cheez_it_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/cheez_it.usd"


@register_asset
class ChocolatePuddingYcbRobolab(LibraryObject):
    registry_name = "chocolate_pudding_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/chocolate_pudding.usd"
    )


@register_asset
class ClampYcbRobolab(LibraryObject):
    registry_name = "clamp_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/clamp.usd"


@register_asset
class CoffeeCanYcbRobolab(LibraryObject):
    registry_name = "coffee_can_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/coffee_can.usd"


@register_asset
class CordlessDrillYcbRobolab(LibraryObject):
    registry_name = "cordless_drill_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/cordless_drill.usd"


@register_asset
class DryEraseMarkerYcbRobolab(LibraryObject):
    registry_name = "dry_erase_marker_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/dry_erase_marker.usd"


@register_asset
class JelloYcbRobolab(LibraryObject):
    registry_name = "jello_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/jello.usd"


@register_asset
class MugYcbRobolab(LibraryObject):
    registry_name = "mug_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/mug.usd"


@register_asset
class MustardYcbRobolab(LibraryObject):
    registry_name = "mustard_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/mustard.usd"


@register_asset
class PitcherYcbRobolab(LibraryObject):
    registry_name = "pitcher_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/pitcher.usd"


@register_asset
class ScissorsYcbRobolab(LibraryObject):
    registry_name = "scissors_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/scissors.usd"


@register_asset
class SoftScrubYcbRobolab(LibraryObject):
    registry_name = "soft_scrub_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/soft_scrub.usd"


@register_asset
class SpamCanYcbRobolab(LibraryObject):
    registry_name = "spam_can_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/spam_can.usd"


@register_asset
class SpringClampYcbRobolab(LibraryObject):
    registry_name = "spring_clamp_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/spring_clamp.usd"


@register_asset
class SugarBoxYcbRobolab(LibraryObject):
    registry_name = "sugar_box_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/sugar_box.usd"


@register_asset
class TomatoSoupCanYcbRobolab(LibraryObject):
    registry_name = "tomato_soup_can_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/tomato_soup_can.usd"


@register_asset
class TunaCanYcbRobolab(LibraryObject):
    registry_name = "tuna_can_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/tuna_can.usd"


@register_asset
class WoodBlockYcbRobolab(LibraryObject):
    registry_name = "wood_block_ycb_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/ycb/wood_block.usd"


@register_asset
class AnzaMediumVompRobolab(LibraryObject):
    registry_name = "anza_medium_vomp_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/anza_medium/anza_medium.usd"


@register_asset
class BinA06VompRobolab(LibraryObject):
    registry_name = "bin_a06_vomp_robolab"
    tags = ["object", "container", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/bin_a06/bin_a06.usd"


@register_asset
class BinB03VompRobolab(LibraryObject):
    registry_name = "bin_b03_vomp_robolab"
    tags = ["object", "container", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/bin_b03/bin_b03.usd"


@register_asset
class BinB04VompRobolab(LibraryObject):
    registry_name = "bin_b04_vomp_robolab"
    tags = ["object", "container", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/bin_b04/bin_b04.usd"


@register_asset
class ContainerF24VompRobolab(LibraryObject):
    registry_name = "container_f24_vomp_robolab"
    tags = ["object", "container", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/container_f24/container_f24.usd"
    # USD scale >1m and too large for the maple table.
    scale = (0.25, 0.25, 0.25)


@register_asset
class CrabbypenholderVompRobolab(LibraryObject):
    registry_name = "crabbypenholder_vomp_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/crabbypenholder/crabbypenholder.usd"


@register_asset
class ForkBigVompRobolab(LibraryObject):
    registry_name = "fork_big_vomp_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/fork_big/fork_big.usd"
    )


@register_asset
class ForkSmallVompRobolab(LibraryObject):
    registry_name = "fork_small_vomp_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/fork_small/fork_small.usd"
    )


@register_asset
class MilkjugA01VompRobolab(LibraryObject):
    registry_name = "milkjug_a01_vomp_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/milkjug_a01/milkjug_a01.usd"


@register_asset
class PlasticpailA02VompRobolab(LibraryObject):
    registry_name = "plasticpail_a02_vomp_robolab"
    tags = ["object", "container", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/plasticpail_a02/plasticpail_a02.usd"


@register_asset
class PlateLargeVompRobolab(LibraryObject):
    registry_name = "plate_large_vomp_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/plate_large/plate_large.usd"


@register_asset
class PlateSmallVompRobolab(LibraryObject):
    registry_name = "plate_small_vomp_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/plate_small/plate_small.usd"


@register_asset
class PumpkinlargeVompRobolab(LibraryObject):
    registry_name = "pumpkinlarge_vomp_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/pumpkinlarge/pumpkinlarge.usd"


@register_asset
class PumpkinsmallVompRobolab(LibraryObject):
    registry_name = "pumpkinsmall_vomp_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/pumpkinsmall/pumpkinsmall.usd"


@register_asset
class RackL04VompRobolab(LibraryObject):
    registry_name = "rack_l04_vomp_robolab"
    tags = ["object", "container", "graspable", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/rack_l04/rack_l04.usd"
    )


@register_asset
class ServingBowlVompRobolab(LibraryObject):
    registry_name = "serving_bowl_vomp_robolab"
    tags = ["object", "container", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/serving_bowl/serving_bowl.usd"


@register_asset
class Spatula01VompRobolab(LibraryObject):
    registry_name = "spatula_01_vomp_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/spatula_01/spatula_01.usd"
    )


@register_asset
class Spatula13VompRobolab(LibraryObject):
    registry_name = "spatula_13_vomp_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/spatula_13/spatula_13.usd"
    )


@register_asset
class Spatula14VompRobolab(LibraryObject):
    registry_name = "spatula_14_vomp_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/spatula_14/spatula_14.usd"
    )


@register_asset
class Spatula15VompRobolab(LibraryObject):
    registry_name = "spatula_15_vomp_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/spatula_15/spatula_15.usd"
    )


@register_asset
class SpoonBigVompRobolab(LibraryObject):
    registry_name = "spoon_big_vomp_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/spoon_big/spoon_big.usd"
    )


@register_asset
class UtilityjugA01VompRobolab(LibraryObject):
    registry_name = "utilityjug_a01_vomp_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/utilityjug_a01/utilityjug_a01.usd"


@register_asset
class UtilityjugA03VompRobolab(LibraryObject):
    registry_name = "utilityjug_a03_vomp_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/utilityjug_a03/utilityjug_a03.usd"


@register_asset
class WhitepackerbottleA01VompRobolab(LibraryObject):
    registry_name = "whitepackerbottle_a01_vomp_robolab"
    tags = ["object", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/whitepackerbottle_a01/whitepackerbottle_a01.usd"


@register_asset
class WireshelvingA01VompRobolab(LibraryObject):
    registry_name = "wireshelving_a01_vomp_robolab"
    tags = ["object", "container", "graspable", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/objects/vomp/wireshelving_a01/wireshelving_a01.usd"


@register_asset
class GreyBinRobolab(LibraryObject):
    registry_name = "grey_bin_robolab"
    tags = ["object", "container", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/fixtures/grey_bin.usd"
    # USD has 0.07 scale which is ignored by spawner. Setting it back again.
    scale = (0.007, 0.007, 0.007)


# ---------------------------------------------------------------------------
# Procedural assets (Newton-safe, single-geometry cuboids)
# ---------------------------------------------------------------------------

_PROCEDURAL_TABLE_SPAWN_CFG = sim_utils.CuboidCfg(
    size=(0.8, 1.5, 0.04),
    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005),
    visible=False,
)


@register_asset
class ProceduralTable(Object):
    """Kinematic cuboid table (invisible collision surface). Newton-safe, single geometry."""

    registry_name = "procedural_table"
    tags = ["background", "procedural"]
    object_min_z: float = 0.0

    def __init__(
        self,
        name: str | None = None,
        prim_path: str | None = None,
        initial_pose: Pose | None = None,
    ):
        """Create the table.

        Args:
            name: Name of the object in the scene. Defaults to ``"table"``.
            prim_path: Prim path of the object. Defaults to ``{ENV_REGEX_NS}/table``.
            initial_pose: Initial pose of the object.
        """
        resolved_name = name if name is not None else "table"
        resolved_prim = prim_path if prim_path is not None else "{ENV_REGEX_NS}/table"
        super().__init__(
            name=resolved_name,
            prim_path=resolved_prim,
            object_type=ObjectType.RIGID,
            spawner_cfg=_PROCEDURAL_TABLE_SPAWN_CFG,
            initial_pose=initial_pose,
        )


_PROCEDURAL_CUBE_SPAWN_CFG = sim_utils.CuboidCfg(
    size=(0.05, 0.1, 0.1),
    physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.5),
    rigid_props=sim_utils.RigidBodyPropertiesCfg(
        solver_position_iteration_count=16,
        solver_velocity_iteration_count=0,
        disable_gravity=False,
    ),
    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005),
    mass_props=sim_utils.MassPropertiesCfg(mass=0.2),
)


@register_asset
class ProceduralCube(Object):
    """Rigid cuboid manipuland (0.2 kg, 5x10x10 cm). Newton-safe, single geometry."""

    registry_name = "procedural_cube"
    tags = ["object", "procedural"]

    def __init__(
        self,
        name: str | None = None,
        prim_path: str | None = None,
        initial_pose: Pose | None = None,
    ):
        """Create the cube.

        Args:
            name: Name of the object in the scene. Defaults to ``"object"``.
            prim_path: Prim path of the object. Defaults to ``{ENV_REGEX_NS}/Object``.
            initial_pose: Initial pose of the object.
        """
        resolved_name = name if name is not None else "object"
        resolved_prim = prim_path if prim_path is not None else "{ENV_REGEX_NS}/Object"
        super().__init__(
            name=resolved_name,
            prim_path=resolved_prim,
            object_type=ObjectType.RIGID,
            spawner_cfg=_PROCEDURAL_CUBE_SPAWN_CFG,
            initial_pose=initial_pose,
        )


def _newton_gear_insertion_spawn_cfg(*, mass: float, kinematic: bool, friction: float) -> dict[str, Any]:
    """Build the Newton rigid-body configuration shared by the gear insertion assets."""
    from isaaclab_newton.sim.schemas import (
        NewtonCollisionPropertiesCfg,
        NewtonMaterialPropertiesCfg,
        NewtonRigidBodyPropertiesCfg,
    )

    return {
        "make_uninstanceable": True,
        "rigid_props": NewtonRigidBodyPropertiesCfg(
            disable_gravity=False,
            kinematic_enabled=kinematic,
        ),
        "mass_props": sim_utils.MassPropertiesCfg(mass=mass),
        "collision_props": NewtonCollisionPropertiesCfg(
            contact_offset=1.0e-4,
            rest_offset=0.0,
        ),
        "physics_material": NewtonMaterialPropertiesCfg(
            static_friction=friction,
            dynamic_friction=friction,
            restitution=0.0,
        ),
    }


class _NewtonGearInsertionObject(LibraryObject):
    """Gear asset with collision and rigid-body properties authored for Newton."""

    tags = ["object", "gear", "gear_insertion", "newton_only"]

    def validate_simulation_cfg(self, sim_cfg: sim_utils.SimulationCfg) -> None:
        """Reject physics backends incompatible with the asset's Newton properties."""
        from isaaclab_newton.physics import NewtonCfg

        assert isinstance(sim_cfg.physics, NewtonCfg), f"Asset '{self.name}' requires the Newton physics backend."


@register_asset
class GearInsertionBase(_NewtonGearInsertionObject):
    """Fixed base used by the Newton gear insertion task."""

    registry_name = "gear_insertion_base"
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/gear_insertion/factory_gear_base.usda"
    object_type = ObjectType.RIGID
    spawn_cfg_addon = _newton_gear_insertion_spawn_cfg(mass=0.05, kinematic=True, friction=0.3)


@register_asset
class GearInsertionMediumGear(_NewtonGearInsertionObject):
    """Movable medium gear used by the Newton gear insertion task."""

    registry_name = "gear_insertion_medium_gear"
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/gear_insertion/factory_gear_medium.usda"
    object_type = ObjectType.RIGID
    spawn_cfg_addon = _newton_gear_insertion_spawn_cfg(mass=0.019, kinematic=False, friction=0.8)


def _make_simready_central_hand_tool_spawn_cfg_addon() -> dict[str, object]:
    """Create common spawn overrides for SimReady Central hand tools."""
    return {
        "variants": SIMREADY_CENTRAL_PHYSICS_VARIANTS,
        "make_uninstanceable": True,
        "rigid_props": sim_utils.RigidBodyPropertiesCfg(
            linear_damping=2.0,
            angular_damping=2.0,
            sleep_threshold=0.0,
        ),
        "collision_props": sim_utils.CollisionPropertiesCfg(
            contact_offset=0.001,
            rest_offset=0.0,
            mesh_collision_property=sim_utils.MeshCollisionPropertiesCfg(mesh_approximation_name="convexHull"),
        ),
    }


@register_asset
class SimReadyCentralWhiteBin(LibraryObject):
    """A white plastic bin from SimReady Central."""

    registry_name = "simready_central_white_bin"
    tags = ["object", "container", "sim-ready", "workbench"]
    usd_source = SimReadyCentralUsdSource(
        "https://huggingface.co/datasets/PalatialSim/palatial-nv-asset-library/resolve/"
        "69a87329036cec0440403351c12230970c4e67d8/D00814/simready_usd/D00814.usd"
    )
    object_type = ObjectType.RIGID
    spawn_cfg_addon = {"variants": SIMREADY_CENTRAL_PHYSICS_VARIANTS}


@register_asset
class SimReadyCentralSlottedScrewdriver(LibraryObject):
    """A slotted screwdriver from SimReady Central."""

    registry_name = "simready_central_slotted_screwdriver"
    tags = ["object", "graspable", "tool", "sim-ready", "workbench"]
    usd_source = SimReadyCentralUsdSource(
        "https://huggingface.co/datasets/nvidia/simready-assets/resolve/"
        "653d91e182011f357cf1644013cc94ddf194d349/handTool_screwdriver_slotted_55mm_a01/"
        "simready_usd/sm_handTool_screwdriver_slotted_55mm_a01_01.usd"
    )
    object_type = ObjectType.RIGID
    spawn_cfg_addon = _make_simready_central_hand_tool_spawn_cfg_addon()


@register_asset
class SimReadyCentralSmallWrench(LibraryObject):
    """A combination wrench from SimReady Central."""

    registry_name = "simready_central_small_wrench"
    tags = ["object", "graspable", "tool", "sim-ready", "workbench"]
    usd_source = SimReadyCentralUsdSource(
        "https://huggingface.co/datasets/nvidia/simready-assets/resolve/"
        "653d91e182011f357cf1644013cc94ddf194d349/handTool_wrench_combination_a01/"
        "simready_usd/sm_handTool_wrench_combination_a01_01.usd"
    )
    object_type = ObjectType.RIGID
    spawn_cfg_addon = _make_simready_central_hand_tool_spawn_cfg_addon()


@register_asset
class SimReadyCentralSocketSet(LibraryObject, Openable):
    """A fixed-base ratchet socket set from SimReady Central."""

    registry_name = "simready_central_socket_set"
    tags = ["object", "openable", "sim-ready", "workbench"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/workbench/socket_set.usda"
    object_type = ObjectType.ARTICULATION
    spawn_cfg_addon = {"variants": SIMREADY_PHYSICS_VARIANTS}
    openable_joint_name = "case_lid"

    def __init__(self, initial_joint_positions: dict[str, float] | None = None, **kwargs):
        kwargs.setdefault("openable_joint_name", self.openable_joint_name)
        super().__init__(**kwargs)
        if initial_joint_positions is not None:
            self.object_cfg.init_state.joint_pos = dict(initial_joint_positions)


@register_asset
class SimReadyCentralOscilloscope(LibraryObject, Pressable):
    """A fixed oscilloscope from SimReady Central."""

    registry_name = "simready_central_oscilloscope"
    tags = ["object", "pressable", "sim-ready", "workbench"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/workbench/oscilloscope.usda"
    object_type = ObjectType.ARTICULATION
    spawn_cfg_addon = {"variants": SIMREADY_PHYSICS_VARIANTS}
    pressable_joint_name = "joint_button_01_joint_00"

    def __init__(self, **kwargs):
        kwargs.setdefault("pressable_joint_name", self.pressable_joint_name)
        super().__init__(**kwargs)


@register_asset
class LightwheelBlender003(LibraryObject, Turnable):
    """A Lightwheel countertop blender with a speed dial."""

    registry_name = "lightwheel_blender003"
    tags = ["object", "turnable", "kitchen"]
    usd_source = LightwheelObjectUsdSource(registry_type="fixtures", file_name="Blender003", file_type="USD")
    object_type = ObjectType.ARTICULATION
    turnable_joint_name = "knob_speed_joint"
    min_level_angle_deg = 30.0
    max_level_angle_deg = 150.0
    num_levels = 5
    spawn_cfg_addon = {"fix_root_link": True}
    asset_cfg_addon = {"actuators": get_passive_joint_actuators(turnable_joint_name)}


@register_asset
class LightwheelBlender008(LibraryObject, Turnable):
    """A Lightwheel blender with a large numbered speed dial on a white base."""

    registry_name = "lightwheel_blender008"
    tags = ["object", "turnable", "kitchen"]
    usd_source = LightwheelObjectUsdSource(registry_type="fixtures", file_name="Blender008", file_type="USD")
    object_type = ObjectType.ARTICULATION
    turnable_joint_name = "knob_speed_joint"
    min_level_angle_deg = 30.0
    max_level_angle_deg = 150.0
    num_levels = 5
    spawn_cfg_addon = {"fix_root_link": True}
    asset_cfg_addon = {"actuators": get_passive_joint_actuators(turnable_joint_name)}


@register_asset
class LightwheelStandMixer003(LibraryObject, Turnable):
    """A Lightwheel stand mixer with a speed dial."""

    registry_name = "lightwheel_stand_mixer003"
    tags = ["object", "turnable", "kitchen"]
    usd_source = LightwheelObjectUsdSource(registry_type="fixtures", file_name="StandMixer003", file_type="USD")
    object_type = ObjectType.ARTICULATION
    turnable_joint_name = "knob_speed_joint"
    min_level_angle_deg = 30.0
    max_level_angle_deg = 150.0
    num_levels = 5
    spawn_cfg_addon = {"fix_root_link": True}
    asset_cfg_addon = {"actuators": get_passive_joint_actuators(turnable_joint_name)}


@register_asset
class LightwheelToaster002(LibraryObject, Turnable):
    """A Lightwheel toaster with a doneness dial."""

    registry_name = "lightwheel_toaster002"
    tags = ["object", "turnable", "kitchen"]
    usd_source = LightwheelObjectUsdSource(registry_type="fixtures", file_name="Toaster002", file_type="USD")
    object_type = ObjectType.ARTICULATION
    turnable_joint_name = "knob_doneness_joint"
    min_level_angle_deg = 30.0
    max_level_angle_deg = 150.0
    num_levels = 5
    spawn_cfg_addon = {"fix_root_link": True}
    asset_cfg_addon = {"actuators": get_passive_joint_actuators(turnable_joint_name)}


@register_asset
class LightwheelToasterOven001(LibraryObject, Turnable):
    """A Lightwheel toaster oven with a temperature dial."""

    registry_name = "lightwheel_toaster_oven001"
    tags = ["object", "turnable", "kitchen"]
    usd_source = LightwheelObjectUsdSource(registry_type="fixtures", file_name="ToasterOven001", file_type="USD")
    object_type = ObjectType.ARTICULATION
    turnable_joint_name = "knob_temp_joint"
    min_level_angle_deg = 30.0
    max_level_angle_deg = 150.0
    num_levels = 5
    spawn_cfg_addon = {
        "fix_root_link": True,
        # The USD authors the door drive on a non-angular instance, which PhysX ignores, so gravity swings the door
        # open; this angular drive holds it closed.
        "joint_drive_props": get_joint_drive_props("door_joint"),
    }
    asset_cfg_addon = {"actuators": get_passive_joint_actuators(turnable_joint_name)}


@register_asset
class ForgeCadToaster(LibraryObject, Turnable):
    """A ForgeCAD toaster from SimReady Central with a browning dial."""

    registry_name = "forgecad_toaster"
    tags = ["object", "turnable", "sim-ready", "kitchen"]
    usd_source = SimReadyCentralUsdSource(
        "https://huggingface.co/datasets/ForgeCAD/simready-assets/resolve/"
        "0573053fa2c9174ca2a4678a462ec4dfd3035d59/toaster/simready_usd/toaster.usda"
    )
    object_type = ObjectType.ARTICULATION
    turnable_joint_name = "dial"
    min_level_angle_deg = 30.0
    max_level_angle_deg = 150.0
    num_levels = 5
    spawn_cfg_addon = {"fix_root_link": True}
    asset_cfg_addon = {"actuators": get_passive_joint_actuators(turnable_joint_name)}


@register_asset
class ForgeCadAirFryer(LibraryObject, Turnable):
    """A ForgeCAD air fryer from SimReady Central with a front timer dial."""

    registry_name = "forgecad_air_fryer"
    tags = ["object", "turnable", "sim-ready", "kitchen"]
    usd_source = SimReadyCentralUsdSource(
        "https://huggingface.co/datasets/ForgeCAD/simready-assets/resolve/"
        "0573053fa2c9174ca2a4678a462ec4dfd3035d59/air_fryer/simready_usd/air_fryer.usda"
    )
    object_type = ObjectType.ARTICULATION
    turnable_joint_name = "dial"
    min_level_angle_deg = 30.0
    max_level_angle_deg = 150.0
    num_levels = 5
    # The USD authors its own fixed base joint, so the spawner does not add one.
    asset_cfg_addon = {"actuators": get_passive_joint_actuators(turnable_joint_name)}


@register_asset
class PalatialToaster(LibraryObject, Turnable):
    """A Palatial toaster from SimReady Central with a browning dial."""

    registry_name = "palatial_toaster"
    tags = ["object", "turnable", "sim-ready", "kitchen"]
    usd_source = SimReadyCentralUsdSource(
        "https://huggingface.co/datasets/PalatialSim/palatial-nv-asset-library/resolve/"
        "69a87329036cec0440403351c12230970c4e67d8/D00866/simready_usd/D00866.usd"
    )
    object_type = ObjectType.ARTICULATION
    turnable_joint_name = "dial_rotate"
    min_level_angle_deg = 30.0
    max_level_angle_deg = 150.0
    num_levels = 5
    spawn_cfg_addon = {"variants": SIMREADY_CENTRAL_PHYSICS_VARIANTS, "fix_root_link": True}
    asset_cfg_addon = {"actuators": get_passive_joint_actuators(turnable_joint_name)}


@register_asset
class LightwheelToaster053(LibraryObject, Pressable):
    """A Lightwheel toaster with a cancel button beside its browning dial."""

    registry_name = "lightwheel_toaster053"
    tags = ["object", "pressable", "kitchen"]
    usd_source = LightwheelObjectUsdSource(registry_type="fixtures", file_name="Toaster053", file_type="USD")
    object_type = ObjectType.ARTICULATION
    pressable_joint_name = "button_cancel_joint"
    spawn_cfg_addon = {"fix_root_link": True}
    asset_cfg_addon = {"actuators": get_passive_joint_actuators("knob_doneness_joint")}


@register_asset
class LightwheelBlender004(LibraryObject, Pressable):
    """A Lightwheel blender with a power button to the right of its speed dial."""

    registry_name = "lightwheel_blender004"
    tags = ["object", "pressable", "kitchen"]
    usd_source = LightwheelObjectUsdSource(registry_type="fixtures", file_name="Blender004", file_type="USD")
    object_type = ObjectType.ARTICULATION
    pressable_joint_name = "power_button_joint"
    spawn_cfg_addon = {"fix_root_link": True}
    asset_cfg_addon = {"actuators": get_passive_joint_actuators("knob_speed_joint")}


@register_asset
class LightwheelStandMixer012(LibraryObject, Pressable):
    """A Lightwheel stand mixer with a head-lock button on the left side of its column."""

    registry_name = "lightwheel_stand_mixer012"
    tags = ["object", "pressable", "kitchen"]
    usd_source = LightwheelObjectUsdSource(registry_type="fixtures", file_name="StandMixer012", file_type="USD")
    object_type = ObjectType.ARTICULATION
    pressable_joint_name = "button_head_lock_joint"
    # The USD leaves the tilting head undriven, so contacts swing it open; this drive holds it closed.
    spawn_cfg_addon = {
        "fix_root_link": True,
        "joint_drive_props": get_joint_drive_props("head_joint", stiffness=200.0, damping=20.0, max_force=50.0),
    }
    asset_cfg_addon = {"actuators": get_passive_joint_actuators("knob_speed_joint")}


@register_asset
class LightwheelElectricKettle004(LibraryObject, Pressable):
    """A Lightwheel electric kettle with a lid-release button on top of its handle."""

    registry_name = "lightwheel_electric_kettle004"
    tags = ["object", "pressable", "kitchen"]
    usd_source = LightwheelObjectUsdSource(registry_type="fixtures", file_name="ElectricKettle004", file_type="USD")
    object_type = ObjectType.ARTICULATION
    pressable_joint_name = "button_lid_joint"
    spawn_cfg_addon = {"fix_root_link": True}


@register_asset
class ForgeCadMicrowave(LibraryObject, Pressable):
    """A ForgeCAD microwave oven from SimReady Central with a door-release button."""

    registry_name = "forgecad_microwave"
    tags = ["object", "pressable", "sim-ready", "kitchen"]
    usd_source = SimReadyCentralUsdSource(
        "https://huggingface.co/datasets/ForgeCAD/simready-assets/resolve/"
        "0573053fa2c9174ca2a4678a462ec4dfd3035d59/microwave_oven/simready_usd/microwave_oven.usda"
    )
    object_type = ObjectType.ARTICULATION
    pressable_joint_name = "release"
    spawn_cfg_addon = {"fix_root_link": True}


@register_asset
class PalatialEspressoMachine(LibraryObject, Pressable):
    """A Palatial espresso machine from SimReady Central with a power button above its pressure gauge."""

    registry_name = "palatial_espresso_machine"
    tags = ["object", "pressable", "sim-ready", "kitchen"]
    usd_source = SimReadyCentralUsdSource(
        "https://huggingface.co/datasets/PalatialSim/palatial-nv-asset-library/resolve/"
        "69a87329036cec0440403351c12230970c4e67d8/D00693/simready_usd/D00693.usd"
    )
    object_type = ObjectType.ARTICULATION
    pressable_joint_name = "panel_button_onoff_press"
    # The USD authors the button's return spring on the angular drive instance, which a prismatic joint ignores.
    spawn_cfg_addon = {
        "fix_root_link": True,
        "joint_drive_props": get_joint_drive_props(pressable_joint_name, stiffness=200.0, damping=2.0, max_force=10.0),
    }
    asset_cfg_addon = {"actuators": get_passive_joint_actuators("steam_knob_spindle")}


@register_asset
class LightwheelToasterOven010(LibraryObject, Pressable):
    """A Lightwheel toaster oven with a push button below its timer knob."""

    registry_name = "lightwheel_toaster_oven010"
    tags = ["object", "pressable", "kitchen"]
    usd_source = LightwheelObjectUsdSource(registry_type="fixtures", file_name="ToasterOven010", file_type="USD")
    object_type = ObjectType.ARTICULATION
    pressable_joint_name = "Button001_joint"
    spawn_cfg_addon = {"fix_root_link": True}
    asset_cfg_addon = {"actuators": get_passive_joint_actuators("knob_(temp|time)_joint")}
