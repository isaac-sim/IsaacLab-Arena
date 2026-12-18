# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pathlib
from typing import TYPE_CHECKING, Any, Union

from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.assets.articulation.articulation_cfg import ArticulationCfg
from isaaclab.managers import EventTermCfg
from isaaclab.sensors.contact_sensor.contact_sensor_cfg import ContactSensorCfg
from isaaclab.sim import GroundPlaneCfg, SimulationCfg
from isaaclab.utils.assets import retrieve_file_path
from pxr import Gf, Usd, UsdGeom

from isaaclab_arena.assets.asset import Asset
from isaaclab_arena.assets.background import Background
from isaaclab_arena.assets.cable import Cable
from isaaclab_arena.assets.object import Object
from isaaclab_arena.assets.object_reference import ObjectReference
from isaaclab_arena.assets.object_set import RigidObjectSet
from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.relations.placement_asset import PlaceableAsset
from isaaclab_arena.utils.configclass import make_configclass
from isaaclab_arena.utils.phyx_utils import add_contact_report
from isaaclab_arena.utils.pose import Pose
from isaaclab_arena.variations.variation_base import VariationBase

if TYPE_CHECKING:
    from isaaclab_experimental import mdp2

AssetCfg = Union[AssetBaseCfg, RigidObjectCfg, ArticulationCfg, ContactSensorCfg]


class Scene:

    def __init__(self, assets: list[Asset, RigidObjectSet] | None = None):
        self.assets: dict[str, Asset | RigidObjectSet] = {}
        # We add these here so a user can override them if they want.
        self.observation_cfg = None
        self.events_cfg = None
        self.rewards_cfg = None
        self.curriculum_cfg = None
        self.commands_cfg = None
        self._background_physics_paths: dict[str, dict[str, ObjectType]] = {}
        self._background_physics_referenced_paths: dict[str, dict[str, ObjectType]] = {}
        self._background_physics_prim_paths: dict[str, str] = {}
        if assets is not None:
            self.add_assets(assets)

    def add_asset(self, asset: Asset | RigidObjectSet):
        """Add an asset to the scene.

        Args:
            asset: An Asset instance or a dictionary of Assets. If a dictionary is provided,
                   the keys will be used as the names of the assets and the values will be the list of assets.
        """
        if not isinstance(asset, Asset | RigidObjectSet):
            raise ValueError(f"Invalid asset type: {type(asset)}")

        if asset.name is None:
            print("Asset name is None. Skipping asset.")
            return
        # if name already exists, overwrite
        self.assets[asset.name] = asset

    def add_assets(self, assets: list[Asset | RigidObjectSet]):
        all_assets = set(assets)
        for asset in assets:
            if isinstance(asset, ObjectReference):
                assert asset.parent_asset in all_assets, (
                    f"ObjectReference '{asset.name}' refers to parent asset '{asset.parent_asset.name}' "
                    "which is not included in the scene."
                )
        sorted_assets = sorted(assets, key=lambda a: isinstance(a, ObjectReference))
        for asset in sorted_assets:
            self.add_asset(asset)

    def get_scene_cfg(self) -> Any:
        """Returns a configclass containing all the scene elements."""
        # Combine the configs into a configclass.
        fields: list[tuple[str, type, AssetCfg]] = []
        self._background_physics_paths = {}
        self._background_physics_referenced_paths = {}
        self._background_physics_prim_paths = {}
        backgrounds: list[Background] = []
        referenced_paths_by_background: dict[Background, dict[str, ObjectType]] = {}
        for asset in self.assets.values():
            asset_cfg_name, asset_cfg = asset.get_object_cfg()
            if isinstance(asset, Background):
                backgrounds.append(asset)
                background_cfg = asset.get_shared_light_background_cfg()
                if background_cfg is not None:
                    asset_cfg = background_cfg
                    lights = AssetBaseCfg(prim_path=background_cfg.shared_light_root, spawn=None, cloning_contexts=())
                    fields.append((f"{asset_cfg_name}_shared_lights", AssetBaseCfg, lights))
            elif isinstance(asset, ObjectReference) and isinstance(asset.parent_asset, Background):
                # Matching rigid and articulation references own complete reset
                # events and are excluded from private background views. BASE
                # references are observational and do not transfer reset ownership.
                referenced_paths_by_background.setdefault(asset.parent_asset, {})[asset.prim_path] = asset.object_type
            fields.append((asset_cfg_name, type(asset_cfg), asset_cfg))

        for background in backgrounds:
            if background.ground_plane_z is not None:
                ground_plane_name = f"{background.name}_ground_plane"
                fields.append(
                    (ground_plane_name, AssetBaseCfg, _get_shared_ground_plane_cfg(ground_plane_name, background))
                )
            if not background.reset_nested_physics:
                continue
            referenced_paths = referenced_paths_by_background.get(background, {})
            self._background_physics_paths[background.name] = background.get_nested_physics_prim_paths(referenced_paths)
            self._background_physics_referenced_paths[background.name] = referenced_paths
            self._background_physics_prim_paths[background.name] = background.prim_path
        SceneCfg = make_configclass("SceneCfg", fields)
        scene_cfg = SceneCfg()
        return scene_cfg

    def get_background_physics_paths(self) -> dict[str, dict[str, ObjectType]]:
        """Return reset-enabled backgrounds mapped to deferred-reset physics roots."""
        return {background: dict(paths) for background, paths in self._background_physics_paths.items()}

    def get_background_physics_referenced_paths(self) -> dict[str, dict[str, ObjectType]]:
        """Return reset-enabled backgrounds mapped to object-reference-owned runtime paths."""
        return {background: dict(paths) for background, paths in self._background_physics_referenced_paths.items()}

    def get_background_physics_prim_paths(self) -> dict[str, str]:
        """Return reset-enabled backgrounds mapped to their runtime root paths."""
        return dict(self._background_physics_prim_paths)

    def get_observation_cfg(self) -> Any:
        return self.observation_cfg

    def get_events_cfg(self) -> Any:
        # Combine the configs into a configclass.
        fields: list[tuple[str, type, EventTermCfg]] = []
        for asset in self.assets.values():
            for event_cfg_name, event_cfg in asset.get_event_cfgs():
                fields.append((event_cfg_name, type(event_cfg), event_cfg))
        EventCfg = make_configclass("EventCfg", fields)
        event_cfg = EventCfg()
        return event_cfg

    def get_mdp2_task_cfg(self) -> "mdp2.TaskCfg":
        """Restore scene assets to their defaults before placement and variations run."""
        from isaaclab_experimental import mdp2

        from isaaclab_arena.mdp2.scene_events import background_physics_event

        events = {}
        if self._background_physics_paths:
            # Restore nested physics first. Explicit asset resets own the referenced roots.
            events["reset_background_physics"] = background_physics_event(self)
        for asset in self.assets.values():
            for name, event in asset.get_mdp2_events().items():
                assert name not in events, f"Duplicate MDP2 scene event '{name}'"
                events[name] = event
        return mdp2.TaskCfg(events=events)

    def get_rewards_cfg(self) -> Any:
        return self.rewards_cfg

    def get_curriculum_cfg(self) -> Any:
        return self.curriculum_cfg

    def get_commands_cfg(self) -> Any:
        return self.commands_cfg

    def get_asset_variations(self) -> dict[str, list[VariationBase]]:
        """Return a dict mapping each asset name to a list of its variations."""
        asset_name_to_variations: dict[str, list[VariationBase]] = {}
        for asset in self.assets.values():
            asset_name_to_variations[asset.name] = asset.get_variations()
        return asset_name_to_variations

    def get_objects_with_relations(self) -> list[PlaceableAsset]:
        """Return placeable assets that have relations used in placement optimization."""
        objects_with_relations: list[PlaceableAsset] = []
        for asset in self.assets.values():
            if not isinstance(asset, PlaceableAsset):
                continue
            # Those with spatial relations or an anchor, exclude those are only used in validation, e.g. RequiresReachability.
            if asset.get_spatial_relations() or asset.is_anchor:
                objects_with_relations.append(asset)
        return objects_with_relations

    def export_to_usd(self, output_path: pathlib.Path, root_prim_path: str = "/World") -> None:
        """Exports the scene to a USD file.

        The resulting USD file will contain a root prim at the given root_prim_path,
        and each asset in the scene will be added as a child of the root prim.
        The pose of each asset prim will be set to the initial pose of the asset.
        Note that the resulting USD is flattened, so all asset references are resolved.

        Args:
            output_path: The path to the USD file to export to.
            root_prim_path: The path for a root prim added to the scene.
                All assets will be added as children of this prim.
        """
        export_scene_to_usd(self, output_path, root_prim_path)

    def validate_simulation_cfg(self, sim_cfg: SimulationCfg) -> None:
        """Validate the resolved simulation configuration against every asset the scene spawns."""
        for asset in self.assets.values():
            asset.get_spawned_asset().validate_simulation_cfg(sim_cfg)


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


def export_scene_to_usd(scene: Scene, output_path: pathlib.Path, root_prim_path: str = "/World") -> None:
    """Exports the scene to a USD file.

    The resulting USD file will contain a root prim at the given root_prim_path,
    and each asset in the scene will be added as a child of the root prim.
    The pose of each asset prim will be set to the initial pose of the asset.
    Note that the resulting USD is flattened, so all asset references are resolved.

    Args:
        scene: The scene to export.
        output_path: The path to the USD file to export to.
        root_prim_path: The path to the root prim in the USD file.
    """
    # Create a new stage for composition
    stage_out = Usd.Stage.CreateInMemory()
    # Add the root/default prim
    world = stage_out.DefinePrim(root_prim_path, "Xform")
    stage_out.SetDefaultPrim(world)
    # Add each asset to the stage, under the root prim
    for asset in scene.assets.values():
        _create_prim_from_asset(stage_out, asset)
    # Flatten
    flattened_layer = stage_out.Flatten()
    # Save to a file
    flattened_layer.Export(output_path.as_posix())


def _create_prim_from_asset(stage: Usd.Stage, asset: Asset) -> None:
    """Add a prim to the stage for the given asset.

    This is used internally by the scene.export_to_usd method.
    For the passed asset, this method will create a prim at the given stage,
    and reference the asset USD file.
    The pose of the prim will be set to the initial pose of the asset.
    File-backed objects are referenced into the stage, while procedural
    assets such as cables are authored directly.

    Args:
        stage: The stage to add the prim to.
        asset: The asset to add to the stage.
    """
    # Get the default prim path
    default_prim_path = stage.GetDefaultPrim().GetPath()
    assert default_prim_path is not None
    # Construct the path for the asset prim
    asset_path = str(default_prim_path) + "/" + asset.name
    if isinstance(asset, Cable):
        _create_cable_prim(stage, asset, asset_path)
        return

    assert isinstance(asset, Object)
    # After an asset selection, the object spawns another asset. The prim keeps the object's name and pose.
    spawned_asset = asset.get_spawned_asset()
    # Create the prim and reference the asset USD file.
    prim = stage.DefinePrim(asset_path, "Xform")
    prim.GetReferences().AddReference(retrieve_file_path(spawned_asset.usd_path))
    # Apply a contact reporter API this is a rigid object
    if asset.object_type == ObjectType.RIGID:
        add_contact_report(prim)
    # Adding the pose
    prim_xform = UsdGeom.Xform(prim)
    # We're going to overwrite the pose, but we need to match the floating point precision
    # of the existing prim pose. So we have to do some detection.
    trans_double = _is_double_precision(prim_xform.GetTranslateOp())
    orient_double = _is_double_precision(prim_xform.GetOrientOp())
    scale_double = _is_double_precision(prim_xform.GetScaleOp())
    # Add the transform
    prim_xform.ClearXformOpOrder()
    if asset.initial_pose is not None:
        t = Gf.Vec3d(asset.initial_pose.position_xyz) if trans_double else Gf.Vec3f(asset.initial_pose.position_xyz)
        rot = asset.initial_pose.rotation_xyzw
        r = Gf.Quatd(rot[3], *rot[:3]) if orient_double else Gf.Quatf(rot[3], *rot[:3])
        t_precision = UsdGeom.XformOp.PrecisionDouble if trans_double else UsdGeom.XformOp.PrecisionFloat
        r_precision = UsdGeom.XformOp.PrecisionDouble if orient_double else UsdGeom.XformOp.PrecisionFloat
        prim_xform.AddTranslateOp(precision=t_precision).Set(t)
        prim_xform.AddOrientOp(precision=r_precision).Set(r)
    s = Gf.Vec3d(spawned_asset.scale) if scale_double else Gf.Vec3f(spawned_asset.scale)
    s_precision = UsdGeom.XformOp.PrecisionDouble if scale_double else UsdGeom.XformOp.PrecisionFloat
    prim_xform.AddScaleOp(precision=s_precision).Set(s)


def _create_cable_prim(stage: Usd.Stage, cable: Cable, prim_path: str) -> None:
    """Author a procedural cable into an export stage."""
    import isaaclab.sim as sim_utils

    initial_pose = cable.get_initial_pose()
    translation = initial_pose.position_xyz if initial_pose is not None else None
    orientation = initial_pose.rotation_xyzw if initial_pose is not None else None
    spawn_cfg = cable.object_cfg.spawn
    assert spawn_cfg is not None, f"Cable '{cable.name}' has no spawn configuration."
    with sim_utils.use_stage(stage):
        spawn_cfg.func(prim_path, spawn_cfg, translation=translation, orientation=orientation)


def _is_double_precision(op: UsdGeom.XformOp) -> bool | None:
    # Detect if the op is None or doesn't contain precision.
    # In this case we default to float precision.
    if not op:
        return False
    return op.GetPrecision() == UsdGeom.XformOp.PrecisionDouble
