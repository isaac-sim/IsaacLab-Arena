# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from typing import Any

import isaaclab.sim as sim_utils
from isaaclab.envs.common import ViewerCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR

from isaaclab_arena.assets.background import Background
from isaaclab_arena.assets.lightwheel_kitchen_factory import register_lightwheel_kitchens
from isaaclab_arena.assets.nucleus import REPLICATOR_KITCHEN_DIR
from isaaclab_arena.assets.physics_config import ZeroVelocityCfg
from isaaclab_arena.assets.register import register_asset
from isaaclab_arena.assets.sources.base import UsdSource
from isaaclab_arena.assets.sources.lightwheel import LightwheelFloorplanUsdSource
from isaaclab_arena.utils.pose import Pose


class LibraryBackground(Background):
    """
    Base class for objects in the library which are defined in this file.
    These objects have class attributes (rather than instance attributes).
    """

    registry_name: str
    """Key of this asset class in the asset registry."""

    tags: list[str]
    usd_path: str | None = None
    usd_source: UsdSource | None = None
    initial_pose: Pose | None = None
    object_min_z: float
    ground_plane_z: float | None = None
    shared_light_prim_paths: list[str] = []
    spawn_cfg_addon: dict[str, Any] = {}
    asset_cfg_addon: dict[str, Any] = {}

    def __init__(self, **kwargs):
        super().__init__(
            name=self.registry_name,
            tags=self.tags,
            usd_path=self.usd_path,
            usd_source=self.usd_source,
            initial_pose=self.initial_pose,
            object_min_z=self.object_min_z,
            ground_plane_z=self.ground_plane_z,
            shared_light_prim_paths=self.shared_light_prim_paths,
            spawn_cfg_addon=self.spawn_cfg_addon,
            asset_cfg_addon=self.asset_cfg_addon,
            **kwargs,
        )


@register_asset
class KitchenBackground(LibraryBackground):
    """
    Encapsulates the background scene for the kitchen.
    """

    registry_name = "kitchen"
    tags = ["background"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/background_library/kitchen_background/kitchen_background.usd"
    initial_pose = Pose(position_xyz=(0.772, 3.39, -0.895), rotation_xyzw=(0, 0, -0.70711, 0.70711))
    object_min_z = -0.2


@register_asset
class KitchenWithOpenDrawerBackground(LibraryBackground):
    """
    Encapsulates the background scene for the kitchen with an open drawer.
    """

    registry_name = "kitchen_with_open_drawer"
    tags = ["background"]
    usd_path = (
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/background_library/kitchen_scene_teleop_v3/kitchen_scene_teleop_v3.usd"
    )
    initial_pose = Pose(position_xyz=(0.772, 3.39, -0.895), rotation_xyzw=(0, 0, -0.70711, 0.70711))
    object_min_z = -0.2


@register_asset
class PackingTableBackground(LibraryBackground):
    """
    Encapsulates the background scene for the packing table.
    """

    registry_name = "packing_table"
    tags = ["background"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/background_library/packing_table/packing_table.usd"
    initial_pose = Pose(position_xyz=(0.72193, -0.04727, -0.92512), rotation_xyzw=(0.0, 0.0, -0.70711, 0.70711))
    object_min_z = -0.2


@register_asset
class GalileoBackground(LibraryBackground):
    """
    Encapsulates the background scene for the galileo room.
    """

    registry_name = "galileo"
    tags = ["background"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/background_library/galileo_simplified/galileo_simplified.usd"
    initial_pose = Pose(position_xyz=(4.420, 1.408, -0.795), rotation_xyzw=(0.0, 0.0, 0.0, 1.0))
    object_min_z = -0.2


@register_asset
class GalileoLocomanipBackground(LibraryBackground):
    """
    Encapsulates the background scene for the galileo room for locomanip.
    """

    registry_name = "galileo_locomanip"
    tags = ["background"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/background_library/galileo_locomanip/galileo_locomanip.usd"
    initial_pose = Pose(position_xyz=(4.420, 1.408, -0.795), rotation_xyzw=(0.0, 0.0, 0.0, 1.0))
    object_min_z = -0.2

    def __init__(self, **kwargs):
        # NOTE: The dolly in the scene is authored as an articulation root but is not materialized as a PhysX articulation.
        super().__init__(reset_nested_physics=False, **kwargs)


@register_asset
class Table(LibraryBackground):
    """
    A table.
    """

    registry_name = "table"
    tags = ["background"]
    usd_path = f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd"
    object_min_z = -0.05


@register_asset
class OfficeTableBackground(LibraryBackground):
    """
    A basic office table.
    """

    registry_name = "office_table_background"
    tags = ["background"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Mimic/nut_pour_task/nut_pour_assets/table.usd"
    object_min_z = -0.05
    scale = (1.0, 1.0, 0.7)
    spawn_cfg_addon = {
        "rigid_props": sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
    }

    def __init__(self, **kwargs):
        super().__init__(scale=self.scale, **kwargs)


# Lightwheel (layout_id, style_id) -> relative fixture prim path -> joint name.
# TODO(qianl, 2026-12-15): Remove these defaults when the USD assets author the calibrated hinge friction.
_LIGHTWHEEL_FIXTURE_VISCOUS_FRICTION = {
    (1, 1): {  # One-wall coastal
        "fridge_main_group": {"fridge_door_joint": 0.006},
        "microwave_main_group": {"microjoint": 0.000032},
    },
    (1, 2): {  # One-wall farmhouse 1
        "fridge_main_group": {"fridge_door_joint": 0.00058},
    },
    (3, 8): {  # L-shaped Scandinavian
        "microwave_right_group": {"microjoint": 0.0},
    },
    (7, 10): {  # U-shaped with island farmhouse 2
        "cab_main_main_group": {"left_door_joint": 0.0023},
        "fridge_right_group": {"fridge_door_joint": 0.0016},
    },
    (9, 8): {  # G-shaped large Scandinavian
        "fridge_right_group": {"fridge_door_joint": 0.00038, "freezer_door_joint": 0.0},
        "microwave_right_group": {"microjoint": 0.000023},
        "oven_right_group": {"door_joint": 0.04},
    },
}

# Equal static and dynamic hinge effort in N·m.
# Calibrated with the viscous coefficients above using opening pulses from the closed limit.
_LIGHTWHEEL_FIXTURE_DRY_FRICTION = {
    (1, 1): {
        "microwave_main_group": {"microjoint": 8.1e-9},
    },
    (1, 2): {
        "fridge_main_group": {"fridge_door_joint": 1.4e-7},
    },
}


@register_asset
class LightwheelKitchenBackground(LibraryBackground):
    """
    Encapsulates the background scene for the Lightwheel Robocasa kitchen.
    """

    registry_name = "lightwheel_robocasa_kitchen"
    tags = ["background", "lightwheel", "kitchen"]
    usd_path = None
    initial_pose = Pose.identity()
    object_min_z = -0.2
    layout_id = 1
    style_id = 1

    def __init__(
        self,
        layout_id: int | None = None,
        style_id: int | None = None,
        **kwargs,
    ):
        if layout_id is None:
            layout_id = self.layout_id
        if style_id is None:
            style_id = self.style_id

        self.usd_source = LightwheelFloorplanUsdSource(
            scene="robocasakitchen",
            layout_id=layout_id,
            style_id=style_id,
            backend="robocasa",
        )
        super().__init__(**kwargs)
        kitchen = (layout_id, style_id)
        self.fixture_joint_viscous_friction = deepcopy(_LIGHTWHEEL_FIXTURE_VISCOUS_FRICTION.get(kitchen, {}))
        self.fixture_joint_dry_friction = deepcopy(_LIGHTWHEEL_FIXTURE_DRY_FRICTION.get(kitchen, {}))

    def get_viewer_cfg(self) -> ViewerCfg:
        # Looking in through the open front.
        return ViewerCfg(eye=(2.75, -5.5, 1.5), lookat=(2.75, -1.4, 0.9))


# `globals()` makes it possible to expose the generated classes as module-level classes
# so they can be imported like other background classes.
register_lightwheel_kitchens(LightwheelKitchenBackground, globals())


# The table fixture USDs have their origin at floor level, so the table must be lifted into place
# relative to the env origin. This puts the tabletop at z=0.003.
ROBOLAB_TABLE_FIXTURE_POSE = Pose(
    position_xyz=(0.5471954941749573, -5.750182754127309e-05, -0.3470015823841095),
    rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
)

# The table fixture USDs have a dynamic root body and no ground plane under the default prim,
# so a dynamic table falls under gravity. Kinematic keeps it at its pose.
ROBOLAB_TABLE_FIXTURE_SPAWN_CFG_ADDON = {
    "rigid_props": sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
}


@register_asset
class RobolabMapleTable(LibraryBackground):
    """The maple table scene from the RoboLab assets."""

    registry_name = "maple_table_robolab"
    tags = ["background", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/scenes/maple_table.usda"
    object_min_z = -0.05
    # maple_table.usda has its own infinite ground plane. With a copy in every environment, PhysX's pair count
    # grows with num_envs squared, so collision_props below disables the copies and all environments share one.
    ground_plane_z = -0.697
    # The scene authors a non-zero velocity on its table body. With the table kinematic, objects fall
    # through it unless that velocity is zeroed at spawn.
    spawn_cfg_addon = {
        **ROBOLAB_TABLE_FIXTURE_SPAWN_CFG_ADDON,
        "collision_props": {"/GroundPlane/CollisionPlane": [sim_utils.UsdPhysicsCollisionCfg(collision_enabled=False)]},
        "prim_physics": {"table": ZeroVelocityCfg()},
    }

    def __init__(self, **kwargs):
        # Disable reset by default so the nested-physics spawner does not replace the custom spawner above.
        kwargs.setdefault("reset_nested_physics", False)
        super().__init__(**kwargs)


@register_asset
class RobolabOakTable(LibraryBackground):
    """The oak table fixture from the RoboLab assets."""

    registry_name = "table_oak_robolab"
    tags = ["background", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/fixtures/table_oak.usd"
    initial_pose = ROBOLAB_TABLE_FIXTURE_POSE
    object_min_z = -0.05
    spawn_cfg_addon = ROBOLAB_TABLE_FIXTURE_SPAWN_CFG_ADDON


@register_asset
class RobolabBlackTable(LibraryBackground):
    """The black table fixture from the RoboLab assets."""

    registry_name = "table_black_robolab"
    tags = ["background", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/fixtures/table_black.usd"
    initial_pose = ROBOLAB_TABLE_FIXTURE_POSE
    object_min_z = -0.05
    spawn_cfg_addon = ROBOLAB_TABLE_FIXTURE_SPAWN_CFG_ADDON


@register_asset
class RobolabBambooTable(LibraryBackground):
    """The bamboo table fixture from the RoboLab assets."""

    registry_name = "table_bamboo_robolab"
    tags = ["background", "robolab"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/fixtures/table_bamboo.usd"
    initial_pose = ROBOLAB_TABLE_FIXTURE_POSE
    object_min_z = -0.05
    spawn_cfg_addon = ROBOLAB_TABLE_FIXTURE_SPAWN_CFG_ADDON


# -----------------------------------------------------------------------------
# Replicator kitchen backgrounds
# -----------------------------------------------------------------------------


class ReplicatorKitchenBackground(LibraryBackground):
    """Base class for Replicator-generated kitchen floorplans."""

    tags = ["background", "replicator"]
    initial_pose = Pose.identity()
    object_min_z = -0.2
    shared_light_prim_paths = ["OutsideEnvironment"]

    def get_viewer_cfg(self) -> ViewerCfg:
        return ViewerCfg(eye=(0.0, -1.0, 1.65), lookat=(0.0, 0.0, 1.35))


@register_asset
class ReplicatorKitchenGShape(ReplicatorKitchenBackground):
    """Replicator G-shaped kitchen."""

    registry_name = "replicator_kitchen_g_shape"
    usd_path = f"{REPLICATOR_KITCHEN_DIR}/kitchen_g_shape.usda"


@register_asset
class ReplicatorKitchenLIsland(ReplicatorKitchenBackground):
    """Replicator L-shaped kitchen with an island."""

    registry_name = "replicator_kitchen_l_island"
    usd_path = f"{REPLICATOR_KITCHEN_DIR}/kitchen_l_island.usda"


@register_asset
class ReplicatorKitchenLShape(ReplicatorKitchenBackground):
    """Replicator L-shaped kitchen."""

    registry_name = "replicator_kitchen_l_shape"
    usd_path = f"{REPLICATOR_KITCHEN_DIR}/kitchen_l_shape.usda"


@register_asset
class ReplicatorKitchenPeninsula(ReplicatorKitchenBackground):
    """Replicator kitchen with a peninsula."""

    registry_name = "replicator_kitchen_peninsula"
    usd_path = f"{REPLICATOR_KITCHEN_DIR}/kitchen_peninsula.usda"


@register_asset
class ReplicatorKitchenUShape(ReplicatorKitchenBackground):
    """Replicator U-shaped kitchen."""

    registry_name = "replicator_kitchen_u_shape"
    usd_path = f"{REPLICATOR_KITCHEN_DIR}/kitchen_u_shape.usda"


@register_asset
class SimReadyCentralWorkbench(LibraryBackground):
    """An articulated workbench from SimReady Central."""

    registry_name = "simready_central_workbench"
    tags = ["background", "sim-ready", "workbench"]
    usd_path = f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/workbench/workbench.usda"
    object_min_z = 0.0
