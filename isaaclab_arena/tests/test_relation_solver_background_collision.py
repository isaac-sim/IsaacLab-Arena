# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for passive background-mesh collision in the relation solver.

Background obstacles carry no relations (so they are absent from the relation graph)
but should still be avoided by placed objects.
"""

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

HEADLESS = True


def _with_placement_hooks(asset, asset_type):
    """Make a mock of an asset type answer the placement hooks as the type does, from the mock's attributes.

    Args:
        asset: A ``MagicMock`` with ``spec=asset_type``.
        asset_type: The mocked asset class.

    Returns:
        The mock.
    """
    asset.is_background = asset_type.is_background
    asset.has_per_env_variants = asset_type.has_per_env_variants
    asset.can_be_obstacle.side_effect = lambda: asset_type.can_be_obstacle(asset)
    asset.get_root_asset.side_effect = lambda: asset_type.get_root_asset(asset)
    return asset


def _make_desk():
    """Anchor desk, 2m x 1m wide so a box has room to relocate along X away from the obstacle."""
    from isaaclab_arena.tests.dummy_object import DummyObject
    from isaaclab_arena_relations.relations import IsAnchor
    from isaaclab_arena_relations.utils.bounding_box import AxisAlignedBoundingBox
    from isaaclab_arena_relations.utils.pose import Pose

    desk = DummyObject(
        name="desk",
        bounding_box=AxisAlignedBoundingBox(min_point=(0.0, 0.0, 0.0), max_point=(2.0, 1.0, 0.1)),
    )
    desk.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))
    desk.add_relation(IsAnchor())
    return desk


def _make_box(name: str = "box"):
    """A 0.3m cube to place On the desk (smaller than each desk half so a valid spot exists)."""
    from isaaclab_arena.tests.dummy_object import DummyObject
    from isaaclab_arena_relations.utils.bounding_box import AxisAlignedBoundingBox

    return DummyObject(
        name=name,
        bounding_box=AxisAlignedBoundingBox(min_point=(0.0, 0.0, 0.0), max_point=(0.3, 0.3, 0.3)),
    )


def _make_background():
    """Return an obstacle narrower than the desk to preserve a non-zero escape gradient."""
    from isaaclab_arena.tests.dummy_object import DummyObject
    from isaaclab_arena_relations.utils.bounding_box import AxisAlignedBoundingBox
    from isaaclab_arena_relations.utils.pose import Pose

    background = DummyObject(
        name="cabinet",
        bounding_box=AxisAlignedBoundingBox(min_point=(0.0, 0.0, 0.0), max_point=(0.5, 1.0, 1.0)),
    )
    background.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))
    return background


def _mesh_box(name: str, extents: tuple[float, float, float], position: tuple[float, float, float]):
    """Dummy object with a box collision mesh and fixed pose."""
    import trimesh

    from isaaclab_arena.tests.dummy_object import DummyObject
    from isaaclab_arena_relations.utils.bounding_box import AxisAlignedBoundingBox
    from isaaclab_arena_relations.utils.pose import Pose

    half = tuple(e / 2.0 for e in extents)
    obj = DummyObject(
        name=name,
        bounding_box=AxisAlignedBoundingBox(
            min_point=(-half[0], -half[1], -half[2]),
            max_point=(half[0], half[1], half[2]),
        ),
        collision_mesh=trimesh.creation.box(extents=extents),
    )
    obj.set_initial_pose(Pose(position_xyz=position, rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))
    return obj


def _make_usd_background():
    """Background stub for USD mesh extraction tests."""
    from types import SimpleNamespace

    import isaaclab.sim as sim_utils

    from isaaclab_arena.assets.background import Background
    from isaaclab_arena_relations.object_type import ObjectType
    from isaaclab_arena_relations.utils.pose import Pose

    background = Background.__new__(Background)
    background.name = "kitchen"
    background.usd_path = "/tmp/kitchen.usda"
    background.scale = (1.0, 1.0, 1.0)
    background.object_cfg = SimpleNamespace(
        spawn=sim_utils.UsdFileCfg(usd_path=background.usd_path, scale=background.scale)
    )
    background.object_type = ObjectType.BASE
    background.collision_mode = None
    background.initial_pose = Pose.identity()
    background.repair_collision_mesh_non_watertight = False
    return background


def test_background_collision_object_combines_meshes():
    """Multiple fixed background meshes are represented as one collision-only object."""
    from isaaclab_arena_relations.collision_mode import CollisionMode
    from isaaclab_arena_relations.geometry.background_collision_object import (
        FixedCollisionObject,
        make_fixed_collision_objects,
    )

    left = _mesh_box("left_cabinet", (0.2, 0.2, 0.2), (-1.0, 0.0, 0.0))
    right = _mesh_box("right_cabinet", (0.2, 0.2, 0.2), (1.0, 0.0, 0.0))
    meshless = _make_background()

    collision_objects = make_fixed_collision_objects([left, right])
    background = collision_objects[0]

    assert len(collision_objects) == 1
    assert background.name == "fixed_collision_mesh"
    assert not background.repair_collision_mesh_non_watertight
    assert len(background.get_collision_mesh().split()) == 2
    bounds = background.get_collision_mesh().bounds
    assert bounds[0][0] < -1.09
    assert bounds[1][0] > 1.09

    collision_objects = make_fixed_collision_objects([left, meshless])
    assert isinstance(collision_objects[0], FixedCollisionObject)
    assert collision_objects[1] is meshless

    bbox_only = _mesh_box("bbox_only", (0.2, 0.2, 0.2), (2.0, 0.0, 0.0))
    bbox_only.collision_mode = CollisionMode.BBOX
    collision_objects = make_fixed_collision_objects([left, bbox_only])
    assert isinstance(collision_objects[0], FixedCollisionObject)
    assert collision_objects[1] is bbox_only
    assert len(collision_objects[0].get_collision_mesh().split()) == 1


def test_background_collision_objects_reject_failed_whole_background(monkeypatch):
    """Whole-scene Background mesh extraction failure raises."""
    import pytest

    from isaaclab_arena.assets.background import Background
    from isaaclab_arena_relations.geometry.background_collision_object import make_fixed_collision_objects
    from isaaclab_arena_relations.geometry.warp_mesh_manager import WarpMeshAndSphereCache
    from isaaclab_arena_relations.utils.pose import Pose
    from isaaclab_arena_relations.utils.usd.helpers import NoCollisionMeshError

    left = _mesh_box("left_cabinet", (0.2, 0.2, 0.2), (-1.0, 0.0, 0.0))
    kitchen = Background.__new__(Background)
    kitchen.name = "kitchen"
    kitchen.collision_mode = None
    kitchen.initial_pose = Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0))

    def fail_strict_lookup(self, obj, excluded_prim_paths=()):
        assert obj is kitchen
        raise NoCollisionMeshError("No mesh geometry found")

    monkeypatch.setattr(WarpMeshAndSphereCache, "get_collision_mesh_or_raise", fail_strict_lookup)

    with pytest.raises(AssertionError, match="whole-scene Background"):
        make_fixed_collision_objects([left, kitchen])


def test_warp_mesh_cache_caches_unsupported_usd_geometry(monkeypatch):
    """Unsupported USD geometry degrades to cached meshless collision."""
    from types import SimpleNamespace

    import isaaclab.sim as sim_utils
    import pytest

    from isaaclab_arena.assets.object import Object
    from isaaclab_arena_relations.geometry.warp_mesh_manager import WarpMeshAndSphereCache
    from isaaclab_arena_relations.object_type import ObjectType
    from isaaclab_arena_relations.utils.usd.helpers import UnsupportedCollisionGeometryError

    obj = Object.__new__(Object)
    obj.name = "kitchen"
    obj.usd_path = "/tmp/kitchen.usd"
    obj.scale = [1.0, 1.0, 1.0]
    obj.object_cfg = SimpleNamespace(spawn=sim_utils.UsdFileCfg(usd_path=obj.usd_path, scale=tuple(obj.scale)))
    obj.object_type = ObjectType.BASE
    obj.repair_collision_mesh_non_watertight = True
    calls = {"count": 0}

    def fail_extract(usd_path, scale, excluded_prim_paths=()):
        calls["count"] += 1
        raise UnsupportedCollisionGeometryError("Unsupported non-mesh geometry in /tmp/kitchen.usd: /World/cube")

    monkeypatch.setattr("isaaclab_arena_relations.utils.usd.helpers.extract_trimesh_from_usd", fail_extract)
    manager = WarpMeshAndSphereCache(device="cpu")

    assert manager.get_collision_mesh(obj) is None
    assert manager.get_collision_mesh(obj) is None
    with pytest.raises(UnsupportedCollisionGeometryError):
        manager.get_collision_mesh_or_raise(obj)
    assert calls["count"] == 1


def test_warp_mesh_cache_keys_exclusions(monkeypatch):
    """Different anchor exclusions cannot reuse a stale whole-background mesh."""
    from types import SimpleNamespace

    import isaaclab.sim as sim_utils

    from isaaclab_arena.assets.object import Object
    from isaaclab_arena_relations.geometry.warp_mesh_manager import WarpMeshAndSphereCache
    from isaaclab_arena_relations.object_type import ObjectType

    obj = Object.__new__(Object)
    obj.name = "kitchen"
    obj.usd_path = "/tmp/kitchen.usda"
    obj.scale = (1.0, 1.0, 1.0)
    obj.object_cfg = SimpleNamespace(spawn=sim_utils.UsdFileCfg(usd_path=obj.usd_path, scale=tuple(obj.scale)))
    obj.object_type = ObjectType.BASE
    obj.repair_collision_mesh_non_watertight = False
    calls = []

    def fake_extract(usd_path, scale, excluded_prim_paths=()):
        calls.append(tuple(excluded_prim_paths))
        return _mesh_box("mesh", (0.2, 0.2, 0.2), (0.0, 0.0, 0.0)).get_collision_mesh()

    monkeypatch.setattr("isaaclab_arena_relations.utils.usd.helpers.extract_trimesh_from_usd", fake_extract)
    manager = WarpMeshAndSphereCache(device="cpu")

    manager.get_collision_mesh(obj, excluded_prim_paths=["/Kitchen/counter"])
    manager.get_collision_mesh(obj, excluded_prim_paths=["/Kitchen/counter"])
    manager.get_collision_mesh(obj, excluded_prim_paths=["/Kitchen/floor"])

    assert calls == [("/Kitchen/counter",), ("/Kitchen/floor",)]


def test_warp_mesh_cache_follows_spawn_cfg(monkeypatch):
    """Mesh extraction and Warp cache keys use the live spawn config, not the declared USD path."""
    from types import SimpleNamespace

    import isaaclab.sim as sim_utils
    import pytest

    from isaaclab_arena.assets.object import Object
    from isaaclab_arena_relations.geometry.warp_mesh_manager import WarpMeshAndSphereCache
    from isaaclab_arena_relations.object_type import ObjectType

    extents_by_path = {"/tmp/small.usda": 1.0, "/tmp/big.usda": 2.0}

    def fake_extract(usd_path, scale, excluded_prim_paths=()):
        extent = extents_by_path[usd_path]
        return _mesh_box("mesh", (extent, extent, extent), (0.0, 0.0, 0.0)).get_collision_mesh()

    monkeypatch.setattr("isaaclab_arena_relations.utils.usd.helpers.extract_trimesh_from_usd", fake_extract)
    obj = Object.__new__(Object)
    obj.name = "box"
    obj.usd_path = "/tmp/declared.usda"
    obj.scale = (1.0, 1.0, 1.0)
    obj.object_type = ObjectType.RIGID
    obj.repair_collision_mesh_non_watertight = False
    obj.object_cfg = SimpleNamespace(spawn=sim_utils.UsdFileCfg(usd_path="/tmp/small.usda", scale=(1.0, 1.0, 1.0)))
    manager = WarpMeshAndSphereCache(device="cpu")

    small_mesh = manager.get_collision_mesh(obj)
    small_warp_mesh = manager.get_warp_mesh(small_mesh, obj)
    assert small_mesh.extents.tolist() == [1.0, 1.0, 1.0]

    obj.object_cfg.spawn = sim_utils.UsdFileCfg(usd_path="/tmp/big.usda", scale=(1.0, 1.0, 1.0))
    big_mesh = manager.get_collision_mesh(obj)
    assert big_mesh.extents.tolist() == [2.0, 2.0, 2.0]
    # A Warp mesh cached under the declared asset would alias the old geometry.
    big_warp_mesh = manager.get_warp_mesh(big_mesh, obj)
    assert big_warp_mesh is not small_warp_mesh
    assert big_warp_mesh.points.numpy().max() == pytest.approx(1.0)

    obj.object_cfg.spawn = sim_utils.CuboidCfg(size=(1.0, 1.0, 1.0))
    assert manager.get_collision_mesh(obj) is None

    obj.object_cfg.spawn = sim_utils.MultiUsdFileCfg(usd_path=["/tmp/small.usda", "/tmp/big.usda"])
    assert manager.get_collision_mesh(obj) is None
    assert manager.get_collision_mesh_or_raise(obj) is None


def test_background_anchor_exclusions_can_remove_all_meshes(monkeypatch):
    """A background fully represented by anchors contributes no additional collision object."""
    from isaaclab_arena_relations.geometry.background_collision_object import make_fixed_collision_objects

    kitchen = _make_usd_background()

    def fake_extract(usd_path, scale, excluded_prim_paths=()):
        assert excluded_prim_paths == ("/Kitchen",)

    monkeypatch.setattr("isaaclab_arena_relations.utils.usd.helpers.extract_trimesh_from_usd", fake_extract)

    assert (
        make_fixed_collision_objects(
            [kitchen],
            excluded_prim_paths_by_object={kitchen: ["/Kitchen"]},
        )
        == []
    )


def test_background_exclusions_preserve_unsupported_geometry_error(monkeypatch):
    """Unsupported geometry outside exclusions remains a fatal background extraction failure."""
    import pytest

    from isaaclab_arena_relations.geometry.background_collision_object import make_fixed_collision_objects
    from isaaclab_arena_relations.utils.usd.helpers import UnsupportedCollisionGeometryError

    kitchen = _make_usd_background()

    def fail_extract(usd_path, scale, excluded_prim_paths=()):
        raise UnsupportedCollisionGeometryError("unsupported geometry remains")

    monkeypatch.setattr("isaaclab_arena_relations.utils.usd.helpers.extract_trimesh_from_usd", fail_extract)

    with pytest.raises(AssertionError, match="whole-scene Background"):
        make_fixed_collision_objects(
            [kitchen],
            excluded_prim_paths_by_object={kitchen: ["/Kitchen/counter"]},
        )


def test_passive_background_excludes_nested_relation_anchor_subtrees(monkeypatch):
    """Background aggregation omits nested geometry represented separately by relation anchors."""
    import isaaclab_arena_relations.geometry.passive_collision_objects as passive_module
    from isaaclab_arena.assets.background import Background
    from isaaclab_arena.assets.object_reference import ObjectReference
    from isaaclab_arena_relations.collision_mode import CollisionMode
    from isaaclab_arena_relations.geometry.passive_collision_objects import get_placement_collision_objects
    from isaaclab_arena_relations.relations import IsAnchor
    from isaaclab_arena_relations.utils.pose import Pose

    kitchen = Background.__new__(Background)
    kitchen.name = "kitchen"
    kitchen.usd_path = "/tmp/kitchen.usda"
    kitchen.initial_pose = Pose.identity()
    kitchen.relations = []

    cabinet = ObjectReference.__new__(ObjectReference)
    cabinet.parent_asset = kitchen
    counter = ObjectReference.__new__(ObjectReference)
    counter.relations = [IsAnchor()]
    counter.parent_asset = cabinet
    counter._prim_path_in_parent_usd = "/Kitchen/cabinet/counter"
    calls = {}

    def fake_make_fixed(objects, excluded_prim_paths_by_object=None):
        calls["objects"] = list(objects)
        calls["exclusions"] = excluded_prim_paths_by_object
        return list(objects)

    monkeypatch.setattr(passive_module, "make_fixed_collision_objects", fake_make_fixed)

    result = get_placement_collision_objects([counter, counter], [kitchen], CollisionMode.MESH)

    assert counter.root_asset is kitchen
    assert result == [kitchen]
    assert calls["objects"] == [kitchen]
    assert calls["exclusions"] == {kitchen: {"/Kitchen/cabinet/counter"}}


def test_background_collision_objects_treat_background_none_pose_as_identity(monkeypatch):
    """A Background with no initial pose is fixed at the USD origin for mesh aggregation."""
    import torch

    from isaaclab_arena.assets.background import Background
    from isaaclab_arena_relations.geometry.background_collision_object import make_fixed_collision_objects
    from isaaclab_arena_relations.geometry.warp_mesh_manager import WarpMeshAndSphereCache

    kitchen = Background.__new__(Background)
    kitchen.name = "kitchen"
    kitchen.collision_mode = None
    kitchen.initial_pose = None
    mesh_source = _mesh_box("source", (0.2, 0.2, 0.2), (0.0, 0.0, 0.0))
    monkeypatch.setattr(
        WarpMeshAndSphereCache,
        "get_collision_mesh_or_raise",
        lambda self, obj, excluded_prim_paths=(): mesh_source.get_collision_mesh(),
    )

    collision_objects = make_fixed_collision_objects([kitchen])

    assert len(collision_objects) == 1
    assert torch.allclose(collision_objects[0].get_bounding_box().min_point, torch.tensor([[-0.1, -0.1, -0.1]]))
    assert torch.allclose(collision_objects[0].get_bounding_box().max_point, torch.tensor([[0.1, 0.1, 0.1]]))


def test_background_collision_objects_reject_bbox_whole_background():
    """Whole-scene Backgrounds cannot use BBOX collision because their AABBs are room-scale."""
    import pytest

    from isaaclab_arena.assets.background import Background
    from isaaclab_arena_relations.collision_mode import CollisionMode
    from isaaclab_arena_relations.geometry.background_collision_object import make_fixed_collision_objects
    from isaaclab_arena_relations.utils.pose import Pose

    kitchen = Background.__new__(Background)
    kitchen.name = "kitchen"
    kitchen.collision_mode = CollisionMode.BBOX
    kitchen.initial_pose = Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0))

    with pytest.raises(AssertionError, match="Whole-scene Background assets cannot use explicit BBOX"):
        make_fixed_collision_objects([kitchen])


def test_mesh_in_world_frame_applies_pose_rotation():
    """Background aggregate meshes are transformed by the source object's fixed pose."""
    import torch
    import trimesh

    from isaaclab_arena_relations.utils.pose import Pose
    from isaaclab_arena_relations.utils.trimesh import mesh_in_world_frame

    mesh = trimesh.creation.box(extents=(2.0, 1.0, 1.0))
    yaw_90 = (0.0, 0.0, 2**-0.5, 2**-0.5)

    transformed = mesh_in_world_frame(
        mesh,
        Pose(position_xyz=(3.0, 4.0, 0.0), rotation_xyzw=yaw_90),
    )

    assert torch.allclose(
        torch.tensor(transformed.bounds[0], dtype=torch.float32), torch.tensor([2.5, 3.0, -0.5]), atol=1e-6
    )
    assert torch.allclose(
        torch.tensor(transformed.bounds[1], dtype=torch.float32), torch.tensor([3.5, 5.0, 0.5]), atol=1e-6
    )


def test_collision_objects_add_no_overlap_loss():
    """Box overlapping the obstacle incurs positive loss; zero loss when the obstacle is absent."""
    from isaaclab_arena_relations.optimization.relation_solver import RelationSolver
    from isaaclab_arena_relations.optimization.relation_solver_state import RelationSolverState
    from isaaclab_arena_relations.relation_solver_params import RelationSolverParams
    from isaaclab_arena_relations.relations import On

    desk = _make_desk()
    box = _make_box()
    box.add_relation(On(desk))
    background = _make_background()

    # Box on the desk top, inside the background footprint.
    initial_positions = [{desk: (0.0, 0.0, 0.0), box: (0.3, 0.3, 0.1)}]
    solver = RelationSolver(RelationSolverParams(verbose=False))

    state_with = RelationSolverState([desk, box], initial_positions, collision_objects=[background])
    state_without = RelationSolverState([desk, box], initial_positions)

    loss_with = solver._compute_no_overlap_loss(state_with).sum().item()
    loss_without = solver._compute_no_overlap_loss(state_without).sum().item()

    # Box-desk is an On pair (skipped), so the obstacle is the only overlap source.
    assert loss_without == 0.0
    assert loss_with > 0.0


def test_fixed_collision_object_from_factory_adds_mesh_loss():
    """Factory-built fixed meshes participate in MESH no-overlap loss."""
    from isaaclab_arena_relations.geometry.background_collision_object import (
        FixedCollisionObject,
        make_fixed_collision_objects,
    )
    from isaaclab_arena_relations.optimization.relation_solver import RelationSolver
    from isaaclab_arena_relations.optimization.relation_solver_state import RelationSolverState
    from isaaclab_arena_relations.relation_solver_params import CollisionMode, RelationSolverParams
    from isaaclab_arena_relations.relations import On

    desk = _make_desk()
    box = _make_box()
    box.add_relation(On(desk))
    fixture = _mesh_box("fixture", (0.4, 0.4, 0.4), (0.35, 0.35, 0.2))
    collision_objects = make_fixed_collision_objects([fixture])
    assert isinstance(collision_objects[0], FixedCollisionObject)

    initial_positions = [{desk: (0.0, 0.0, 0.0), box: (0.3, 0.3, 0.1)}]
    solver = RelationSolver(RelationSolverParams(collision_mode=CollisionMode.MESH, verbose=False))
    state = RelationSolverState([desk, box], initial_positions, collision_objects=collision_objects)

    assert solver._compute_no_overlap_loss(state).sum().item() > 0.0


def test_solver_pushes_object_off_background_obstacle():
    """Full solve moves the box onto the clear (right) half of the desk."""
    from isaaclab_arena_relations.optimization.relation_solver import RelationSolver
    from isaaclab_arena_relations.relation_solver_params import RelationSolverParams
    from isaaclab_arena_relations.relations import On

    desk = _make_desk()
    box = _make_box()
    box.add_relation(On(desk))
    background = _make_background()

    initial_positions = [{desk: (0.0, 0.0, 0.0), box: (0.3, 0.3, 0.1)}]
    solver_params = RelationSolverParams(verbose=False, save_position_history=False)
    solver = RelationSolver(solver_params)

    result = solver.solve([desk, box], initial_positions, collision_objects=[background])[0]

    box_world = box.get_bounding_box().translated(result[box])
    assert not box_world.overlaps(background.get_world_bounding_box(), margin=solver_params.clearance_m).item()


def test_solve_without_collision_objects_is_a_noop():
    """Omitting collision objects must not raise and still solves the On placement."""
    from isaaclab_arena_relations.optimization.relation_solver import RelationSolver
    from isaaclab_arena_relations.relation_solver_params import RelationSolverParams
    from isaaclab_arena_relations.relations import On

    desk = _make_desk()
    box = _make_box()
    box.add_relation(On(desk))

    initial_positions = [{desk: (0.0, 0.0, 0.0), box: (0.3, 0.3, 0.1)}]
    solver = RelationSolver(RelationSolverParams(verbose=False, save_position_history=False))

    result = solver.solve([desk, box], initial_positions)[0]
    box_bottom_z = box.get_bounding_box().min_point[0, 2].item() + result[box][2]
    assert abs(box_bottom_z - 0.1) < 0.05


def test_relation_solver_state_rejects_object_as_collision_object():
    """An object cannot be both optimized and a fixed collision obstacle."""
    import pytest

    from isaaclab_arena_relations.optimization.relation_solver_state import RelationSolverState

    desk = _make_desk()
    box = _make_box()
    initial_positions = [{desk: (0.0, 0.0, 0.0), box: (0.3, 0.3, 0.1)}]

    with pytest.raises(AssertionError, match="disjoint"):
        RelationSolverState([desk, box], initial_positions, collision_objects=[box])


def test_validate_no_overlap_rejects_background_overlap():
    """ObjectPlacer validation flags a placed object overlapping a fixed background obstacle."""
    from isaaclab_arena_relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena_relations.optimization.placement_candidate_batch import (
        PlacementCandidate,
        PlacementCandidateBatch,
    )
    from isaaclab_arena_relations.relations import On
    from isaaclab_arena_relations.validation.pre_physics import NoOverlapValidator

    desk = _make_desk()
    box = _make_box()
    box.add_relation(On(desk))
    background = _make_background()

    validator = NoOverlapValidator(ObjectPlacerParams())
    env_bboxes = {desk: desk.get_bounding_box(), box: box.get_bounding_box()}

    overlapping = {desk: (0.0, 0.0, 0.0), box: (0.3, 0.3, 0.1)}

    clear = {desk: (0.0, 0.0, 0.0), box: (1.5, 0.3, 0.1)}
    batch = PlacementCandidateBatch([
        PlacementCandidate(0, 0, overlapping, {}, env_bboxes),
        PlacementCandidate(1, 0, clear, {}, env_bboxes),
    ])
    assert validator.validate_batch(batch, [background]) == [False, True]


def _test_discover_passive_assets_filters(simulation_app) -> bool:
    """Discovery retains source identities; collision construction aggregates covered geometry."""
    from unittest.mock import MagicMock, patch

    import isaaclab_arena_relations.geometry.passive_collision_objects as passive_collision_module
    from isaaclab_arena.assets.background import Background
    from isaaclab_arena.assets.object import Object
    from isaaclab_arena.assets.object_reference import ObjectReference
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena_relations.object_type import ObjectType
    from isaaclab_arena_relations.relations import IsAnchor
    from isaaclab_arena_relations.utils.pose import Pose, PoseRange

    def fake_object(name, relations, usd_path, pose, spec=Object):
        obj = _with_placement_hooks(MagicMock(spec=spec), spec)
        obj.name = name
        obj.get_relations.return_value = relations
        obj.usd_path = usd_path
        obj.get_initial_pose.return_value = pose
        return obj

    fixed_pose = Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0))
    pose_range = PoseRange(
        position_xyz_min=(0.0, 0.0, 0.0),
        position_xyz_max=(1.0, 1.0, 1.0),
        rpy_min=(0.0, 0.0, 0.0),
        rpy_max=(0.0, 0.0, 0.0),
    )
    furniture = fake_object("furniture", [], "bg.usd", fixed_pose)
    # A Background qualifies on every other check but must still be excluded from AABB fallback.
    kitchen = fake_object("kitchen", [], "kitchen.usd", fixed_pose, spec=Background)
    kitchen_no_pose = fake_object("kitchen_no_pose", [], "kitchen.usd", None, spec=Background)
    counter_ref = fake_object("counter_ref", [], None, fixed_pose, spec=ObjectReference)
    counter_ref.parent_asset = kitchen
    # MagicMock does not evaluate ObjectReference's root_asset property from parent_asset.
    counter_ref.root_asset = kitchen
    anchored = fake_object("anchored", [IsAnchor()], "a.usd", fixed_pose)
    no_usd = fake_object("no_usd", [], None, fixed_pose)
    no_usd.object_type = ObjectType.BASE
    # A rigid object without a USD path, such as a primitive shape, takes its bounds from its spawn config.
    rigid_no_usd = fake_object("rigid_no_usd", [], None, fixed_pose)
    rigid_no_usd.object_type = ObjectType.RIGID
    no_pose = fake_object("no_pose", [], "n.usd", None)
    ranged = fake_object("ranged", [], "r.usd", pose_range)

    scene = Scene()
    scene.assets = {
        o.name: o
        for o in [furniture, counter_ref, kitchen, kitchen_no_pose, anchored, no_usd, no_pose, ranged, rigid_no_usd]
    }

    from isaaclab_arena_relations.collision_mode import CollisionMode

    sources = passive_collision_module.discover_passive_assets(scene.assets.values())
    all_sources = passive_collision_module.discover_passive_assets(scene.assets.values(), include_background=True)
    with patch.object(
        passive_collision_module, "make_fixed_collision_objects", side_effect=lambda objects, **_: objects
    ):
        combined = passive_collision_module.get_placement_collision_objects(
            [], scene.assets.values(), CollisionMode.MESH
        )
    assert sources == [furniture, counter_ref, rigid_no_usd]
    assert all_sources == [furniture, counter_ref, kitchen, kitchen_no_pose, rigid_no_usd]
    assert combined == [furniture, kitchen, kitchen_no_pose, rigid_no_usd]
    assert all_sources[1] is counter_ref
    return True


def test_discover_passive_assets_filters():
    result = run_function_with_persistent_simulation_app(_test_discover_passive_assets_filters, headless=HEADLESS)
    assert result, "discover_passive_assets() returned the wrong subset"


def _test_passive_references_follow_placed_parent(simulation_app, usd_path):
    """Neither empty frames nor geometry on a placed parent are fixed obstacles."""
    from pxr import Usd, UsdGeom

    from isaaclab_arena.assets.object import Object
    from isaaclab_arena.assets.object_reference import ObjectReference
    from isaaclab_arena_relations.collision_mode import CollisionMode
    from isaaclab_arena_relations.geometry.passive_collision_objects import (
        discover_passive_assets,
        get_placement_collision_objects,
    )
    from isaaclab_arena_relations.object_type import ObjectType
    from isaaclab_arena_relations.relations import AtPosition
    from isaaclab_arena_relations.utils.pose import Pose

    stage = Usd.Stage.CreateNew(usd_path)
    root = UsdGeom.Xform.Define(stage, "/Base")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Xform.Define(stage, "/Base/target")
    UsdGeom.Cube.Define(stage, "/Base/obstacle").CreateSizeAttr(0.1)
    stage.GetRootLayer().Save()

    parent = Object(name="base", usd_path=usd_path, object_type=ObjectType.BASE, initial_pose=Pose.identity())
    parent.add_relation(AtPosition(x=0.5, y=0.0))
    references = []
    for name in ("target", "obstacle"):
        references.append(
            ObjectReference(
                name=name,
                prim_path=f"{parent.get_prim_path()}/{name}",
                parent_asset=parent,
                object_type=ObjectType.BASE,
            )
        )
    scene_assets = [parent, *references]
    assert discover_passive_assets(scene_assets, placement_assets=[parent]) == []
    collision_objects = get_placement_collision_objects([parent], scene_assets, CollisionMode.BBOX)
    assert collision_objects == [], "References move with their placed parent, regardless of geometry."

    # Having relations alone does not mean the parent participates in this placement.
    assert get_placement_collision_objects([], [parent, references[1]], CollisionMode.BBOX) == [references[1]]

    # A passive parent already covers its child geometry; do not add it twice.
    parent.relations.clear()
    assert get_placement_collision_objects([], scene_assets, CollisionMode.BBOX) == [parent]
    return True


def test_passive_references_follow_placed_parent(tmp_path):
    assert run_function_with_persistent_simulation_app(
        _test_passive_references_follow_placed_parent,
        usd_path=str(tmp_path / "base_with_target.usda"),
    )


def test_background_with_pose_range_rejected_for_aggregate_collision():
    from unittest.mock import MagicMock

    import pytest

    from isaaclab_arena.assets.background import Background
    from isaaclab_arena_relations.geometry.passive_collision_objects import discover_passive_assets
    from isaaclab_arena_relations.utils.pose import PoseRange

    background = _with_placement_hooks(MagicMock(spec=Background), Background)
    background.name = "varying_background"
    background.usd_path = "background.usd"
    background.get_relations.return_value = []
    background.get_initial_pose.return_value = PoseRange(
        position_xyz_min=(0.0, 0.0, 0.0),
        position_xyz_max=(1.0, 0.0, 0.0),
        rpy_min=(0.0, 0.0, 0.0),
        rpy_max=(0.0, 0.0, 0.0),
    )

    with pytest.raises(AssertionError, match="must have a fixed Pose or no initial_pose"):
        discover_passive_assets([background], include_background=True)


def test_object_placer_place_forwards_collision_objects():
    """ObjectPlacer.place threads collision_objects into the solve and validation, yielding a clear layout."""
    from isaaclab_arena_relations.object_placer import ObjectPlacer
    from isaaclab_arena_relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena_relations.relation_solver_params import RelationSolverParams
    from isaaclab_arena_relations.relations import On

    desk = _make_desk()
    box = _make_box()
    box.add_relation(On(desk))
    background = _make_background()

    solver_params = RelationSolverParams(verbose=False, save_position_history=False)
    params = ObjectPlacerParams(
        placement_seed=0,
        solver_params=solver_params,
    )
    result = ObjectPlacer(params=params).place([desk, box], num_envs=1, collision_objects=[background])[0]

    assert result.success
    box_world = box.get_bounding_box().translated(result.positions[box])
    assert not box_world.overlaps(background.get_world_bounding_box(), margin=solver_params.clearance_m).item()


def test_pooled_object_placer_forwards_collision_objects():
    """PooledObjectPlacer (the production reset path) avoids background obstacles in pooled layouts."""
    from isaaclab_arena_relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena_relations.pooled_object_placer import PooledObjectPlacer
    from isaaclab_arena_relations.relation_solver_params import RelationSolverParams
    from isaaclab_arena_relations.relations import On

    desk = _make_desk()
    box = _make_box()
    box.add_relation(On(desk))
    background = _make_background()

    solver_params = RelationSolverParams(verbose=False, save_position_history=False)
    params = ObjectPlacerParams(
        placement_seed=0,
        apply_positions_to_objects=False,
        solver_params=solver_params,
    )
    pool = PooledObjectPlacer(
        objects=[desk, box],
        placer_params=params,
        pool_size=4,
        num_envs=1,
        collision_objects=[background],
    )
    layout = pool.sample_with_replacement(1)[0]

    box_world = box.get_bounding_box().translated(layout.positions[box])
    assert not box_world.overlaps(background.get_world_bounding_box(), margin=solver_params.clearance_m).item()


def test_pooled_object_placer_multi_env_avoids_obstacle():
    """With num_envs > 1, every per-env pooled layout still avoids the background obstacle."""
    from isaaclab_arena_relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena_relations.pooled_object_placer import PooledObjectPlacer
    from isaaclab_arena_relations.relation_solver_params import RelationSolverParams
    from isaaclab_arena_relations.relations import On

    desk = _make_desk()
    box = _make_box()
    box.add_relation(On(desk))
    background = _make_background()

    num_envs = 3
    solver_params = RelationSolverParams(verbose=False, save_position_history=False)
    params = ObjectPlacerParams(
        placement_seed=0,
        apply_positions_to_objects=False,
        solver_params=solver_params,
    )
    pool = PooledObjectPlacer(
        objects=[desk, box],
        placer_params=params,
        pool_size=4,
        num_envs=num_envs,
        collision_objects=[background],
    )
    # sample_with_replacement maps slot i to env i % num_envs, so count == num_envs covers every env.
    layouts = pool.sample_with_replacement(num_envs)

    assert len(layouts) == num_envs
    for layout in layouts:
        box_world = box.get_bounding_box().translated(layout.positions[box])
        assert not box_world.overlaps(background.get_world_bounding_box(), margin=solver_params.clearance_m).item()


def test_arena_env_builder_forwards_background_collisions_by_default(monkeypatch):
    """Relation solving forwards scene assets for passive collision discovery."""
    from types import SimpleNamespace

    import isaaclab_arena.environments.arena_env_builder as builder_module
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena_relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena_relations.relation_solver_params import CollisionMode, RelationSolverParams

    objects_with_relations = [SimpleNamespace(name="object")]
    background_collision = object()
    calls = {}

    class Scene:
        assets = {"background_collision": background_collision}

        def get_objects_with_relations(self):
            return objects_with_relations

    def fake_prepare_live_relation_placement(
        objects,
        num_envs,
        placer_params,
        collision_objects=None,
        scene_assets=None,
        **kwargs,
    ):
        calls["objects"] = objects
        calls["num_envs"] = num_envs
        calls["placer_params"] = placer_params
        calls["scene_assets"] = list(scene_assets)
        calls["collision_objects"] = collision_objects
        return "placement_sampler"

    monkeypatch.setattr(builder_module, "prepare_live_relation_placement", fake_prepare_live_relation_placement)
    placer_params = ObjectPlacerParams(solver_params=RelationSolverParams(collision_mode=CollisionMode.MESH))
    arena_env = SimpleNamespace(
        scene=Scene(),
        placer_params=placer_params,
        embodiment=None,
        task=None,
        get_placement_assets=lambda: objects_with_relations,
    )
    builder = ArenaEnvBuilder(arena_env, ArenaEnvBuilderCfg(num_envs=2))

    sampler = builder._prepare_relation_placement(None)

    assert calls["objects"] == objects_with_relations
    assert calls["num_envs"] == 2
    assert calls["placer_params"] is placer_params
    assert calls["scene_assets"] == [background_collision]
    assert calls["collision_objects"] is None
    assert sampler == "placement_sampler"


def test_arena_env_builder_forwards_empty_relation_graph(monkeypatch):
    """Builder keeps one relation-placement call even when the relation graph is empty."""
    from types import SimpleNamespace

    import isaaclab_arena.environments.arena_env_builder as builder_module
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg

    calls = {}

    class Scene:
        assets = {}

        def get_objects_with_relations(self):
            return []

    def fake_prepare_live_relation_placement(
        objects,
        num_envs,
        placer_params,
        collision_objects=None,
        scene_assets=None,
        **kwargs,
    ):
        calls["objects"] = objects
        calls["scene_assets"] = list(scene_assets)
        calls["collision_objects"] = collision_objects

    monkeypatch.setattr(builder_module, "prepare_live_relation_placement", fake_prepare_live_relation_placement)
    arena_env = SimpleNamespace(
        scene=Scene(),
        placer_params=None,
        embodiment=None,
        task=None,
        get_placement_assets=lambda: [],
    )
    builder = ArenaEnvBuilder(arena_env, ArenaEnvBuilderCfg())

    builder._prepare_relation_placement(None)

    assert calls["objects"] == []
    assert calls["scene_assets"] == []
    assert calls["collision_objects"] is None


def test_arena_env_builder_includes_embodiment_relations(monkeypatch):
    from types import SimpleNamespace

    import isaaclab_arena.environments.arena_env_builder as builder_module
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg

    calls = {}

    class Scene:
        assets = {}

        def get_objects_with_relations(self):
            return []

    class Embodiment:
        name = "droid"

        def get_relations(self):
            return [object()]

    def fake_prepare_live_relation_placement(*args, **kwargs):
        calls.update(kwargs)
        calls["objects"] = args[0]

    monkeypatch.setattr(builder_module, "prepare_live_relation_placement", fake_prepare_live_relation_placement)
    embodiment = Embodiment()
    arena_env = SimpleNamespace(
        scene=Scene(),
        embodiment=embodiment,
        placer_params=None,
        task=None,
        get_placement_assets=lambda: [embodiment],
    )

    ArenaEnvBuilder(arena_env, ArenaEnvBuilderCfg())._prepare_relation_placement(None)

    assert calls["objects"] == [embodiment]


def test_relation_placement_forwards_anchor_background_mesh_exclusions(monkeypatch):
    """Anchored object references are excluded from their background mesh."""
    from unittest.mock import MagicMock

    import isaaclab_arena_relations.runtime.relation_solver_interface as interface_module
    from isaaclab_arena.assets.background import Background
    from isaaclab_arena.assets.object_reference import ObjectReference
    from isaaclab_arena_relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena_relations.relation_solver_params import CollisionMode, RelationSolverParams
    from isaaclab_arena_relations.relations import IsAnchor
    from isaaclab_arena_relations.runtime.relation_solver_interface import prepare_live_relation_placement

    reference = _with_placement_hooks(MagicMock(spec=ObjectReference), ObjectReference)
    reference.name = "counter"
    reference.collision_mode = CollisionMode.MESH
    reference.get_scene_key.return_value = "counter"
    reference.get_relations.return_value = [IsAnchor()]
    background = _with_placement_hooks(MagicMock(spec=Background), Background)
    reference.parent_asset = background
    reference.root_asset = background
    reference.prim_path_in_parent_usd = "/Kitchen/counter"
    reference.is_anchor = True
    calls = {}

    def fake_discover_passive_assets(assets, include_background: bool = False, *, placement_assets=()):
        calls["assets"] = list(assets)
        calls["include_background"] = include_background
        calls["placement_assets"] = list(placement_assets)
        return [background]

    def aggregate(objects, excluded_prim_paths_by_object):
        calls["exclusions"] = excluded_prim_paths_by_object
        return []

    class FakePooledObjectPlacer:
        had_fallbacks = False

        def __init__(self, objects, placer_params, pool_size, num_envs, collision_objects):
            calls["objects"] = objects
            calls["collision_objects"] = collision_objects

    monkeypatch.setattr(
        "isaaclab_arena_relations.geometry.passive_collision_objects.discover_passive_assets",
        fake_discover_passive_assets,
    )
    monkeypatch.setattr(
        "isaaclab_arena_relations.geometry.passive_collision_objects.make_fixed_collision_objects", aggregate
    )
    monkeypatch.setattr(interface_module, "PooledObjectPlacer", FakePooledObjectPlacer)
    placer_params = ObjectPlacerParams(solver_params=RelationSolverParams(collision_mode=CollisionMode.BBOX))

    prepare_live_relation_placement([reference], num_envs=1, placer_params=placer_params, scene_assets=[])

    assert calls["assets"] == []
    assert calls["include_background"] is True
    assert calls["exclusions"] == {background: {"/Kitchen/counter"}}
    assert calls["placement_assets"] == [reference]
    assert calls["objects"] == [reference]
    assert calls["collision_objects"] == []


def test_relation_placement_includes_background_mesh_for_background_override(monkeypatch):
    """A passive Background can opt into mesh collision when the solver default is BBOX."""
    import isaaclab_arena_relations.runtime.relation_solver_interface as interface_module
    from isaaclab_arena.assets.background import Background
    from isaaclab_arena.tests.dummy_object import DummyObject
    from isaaclab_arena_relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena_relations.relation_solver_params import CollisionMode, RelationSolverParams
    from isaaclab_arena_relations.relations import IsAnchor
    from isaaclab_arena_relations.runtime.relation_solver_interface import prepare_live_relation_placement
    from isaaclab_arena_relations.utils.bounding_box import AxisAlignedBoundingBox

    background = Background.__new__(Background)
    background.collision_mode = CollisionMode.MESH
    placed_object = DummyObject(
        "placed_object",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.1, -0.1, -0.1), max_point=(0.1, 0.1, 0.1)),
    )
    placed_object.add_relation(IsAnchor())
    calls = {}

    def fake_discover_passive_assets(assets, include_background: bool = False, *, placement_assets=()):
        calls["assets"] = list(assets)
        calls["include_background"] = include_background
        return []

    class FakePooledObjectPlacer:
        had_fallbacks = False

        def __init__(self, objects, placer_params, pool_size, num_envs, collision_objects):
            calls["objects"] = objects
            calls["collision_objects"] = collision_objects

    monkeypatch.setattr(
        "isaaclab_arena_relations.geometry.passive_collision_objects.discover_passive_assets",
        fake_discover_passive_assets,
    )
    monkeypatch.setattr(interface_module, "PooledObjectPlacer", FakePooledObjectPlacer)
    placer_params = ObjectPlacerParams(solver_params=RelationSolverParams(collision_mode=CollisionMode.BBOX))

    prepare_live_relation_placement([placed_object], num_envs=1, placer_params=placer_params, scene_assets=[background])

    assert calls["assets"] == [background]
    assert calls["include_background"] is True
    assert calls["objects"] == [placed_object]
    assert calls["collision_objects"] == []


def test_relation_placement_skips_background_mesh_for_default_bbox(monkeypatch):
    """Default BBOX mode uses individual passive objects, not aggregate whole-scene meshes."""
    import isaaclab_arena_relations.runtime.relation_solver_interface as interface_module
    from isaaclab_arena.assets.background import Background
    from isaaclab_arena.tests.dummy_object import DummyObject
    from isaaclab_arena_relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena_relations.relation_solver_params import CollisionMode, RelationSolverParams
    from isaaclab_arena_relations.relations import IsAnchor
    from isaaclab_arena_relations.runtime.relation_solver_interface import prepare_live_relation_placement
    from isaaclab_arena_relations.utils.bounding_box import AxisAlignedBoundingBox

    background = Background.__new__(Background)
    background.collision_mode = None
    placed_object = DummyObject(
        "placed_object",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.1, -0.1, -0.1), max_point=(0.1, 0.1, 0.1)),
    )
    placed_object.add_relation(IsAnchor())
    calls = {}

    def fake_discover_passive_assets(assets, include_background: bool = False, *, placement_assets=()):
        calls["assets"] = list(assets)
        calls["include_background"] = include_background
        return []

    class FakePooledObjectPlacer:
        had_fallbacks = False

        def __init__(self, objects, placer_params, pool_size, num_envs, collision_objects):
            calls["objects"] = objects
            calls["collision_objects"] = collision_objects

    monkeypatch.setattr(
        "isaaclab_arena_relations.geometry.passive_collision_objects.discover_passive_assets",
        fake_discover_passive_assets,
    )
    monkeypatch.setattr(interface_module, "PooledObjectPlacer", FakePooledObjectPlacer)
    placer_params = ObjectPlacerParams(solver_params=RelationSolverParams(collision_mode=CollisionMode.BBOX))

    prepare_live_relation_placement([placed_object], num_envs=1, placer_params=placer_params, scene_assets=[background])

    assert calls["assets"] == [background]
    assert calls["include_background"] is False
    assert calls["objects"] == [placed_object]
    assert calls["collision_objects"] == []


def _test_clutter_release_uses_usd_mesh_geometry(simulation_app, tmp_path):
    import trimesh

    from pxr import Usd, UsdGeom

    from isaaclab_arena.assets.object import Object
    from isaaclab_arena_relations.collision_mode import CollisionMode
    from isaaclab_arena_relations.object_placer import ObjectPlacer
    from isaaclab_arena_relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena_relations.object_type import ObjectType
    from isaaclab_arena_relations.relations import ClutterOn
    from isaaclab_arena_relations.utils.pose import Pose

    slabs = []
    for height in (-0.05, 1.05):
        slab = trimesh.creation.box(extents=(4, 4, 0.1))
        slab.apply_translation((1, 0.5, height))
        slabs.append(slab)
    mesh = trimesh.util.concatenate(slabs)
    path = tmp_path / "room.usda"
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    usd_mesh = UsdGeom.Mesh.Define(stage, "/World/room")
    usd_mesh.CreatePointsAttr(mesh.vertices.tolist())
    usd_mesh.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
    usd_mesh.CreateFaceVertexIndicesAttr(mesh.faces.flatten().tolist())
    stage.GetRootLayer().Save()
    room = Object(
        name="room",
        usd_path=str(path),
        object_type=ObjectType.BASE,
        initial_pose=Pose.identity(),
        collision_mode=CollisionMode.MESH,
    )
    desk, box = _make_desk(), _make_box()
    box.relations = [ClutterOn(desk, spread=1.0, random_yaw=False)]
    placer = ObjectPlacer(ObjectPlacerParams(max_placement_attempts=1, allow_best_loss_fallbacks=False))
    layout = placer.place([desk, box], collision_objects=[room])[0]
    assert layout.success
    assert abs(layout.positions[box][2] - 0.11) < 1e-5
    return True


def test_clutter_release_uses_usd_mesh_geometry(tmp_path):
    assert run_function_with_persistent_simulation_app(_test_clutter_release_uses_usd_mesh_geometry, tmp_path=tmp_path)


def test_placed_background_with_mesh_collision_is_rejected(monkeypatch):
    """Relations on a mesh-collision background fail fast; with bbox collision they stay allowed."""
    import pytest

    from isaaclab_arena.assets.background import Background
    from isaaclab_arena_relations.geometry import passive_collision_objects
    from isaaclab_arena_relations.relation_solver_params import CollisionMode

    background = Background.__new__(Background)
    background.name = "kitchen"
    background.collision_mode = CollisionMode.MESH
    monkeypatch.setattr(passive_collision_objects, "discover_passive_assets", lambda *args, **kwargs: [])

    with pytest.raises(ValueError, match="Background 'kitchen' has relations and mesh collision"):
        passive_collision_objects.get_placement_collision_objects([background], [background], CollisionMode.BBOX)

    background.collision_mode = None
    assert (
        passive_collision_objects.get_placement_collision_objects([background], [background], CollisionMode.BBOX) == []
    )
    with pytest.raises(ValueError, match="anchor an object reference to the support surface"):
        passive_collision_objects.get_placement_collision_objects([background], [background], CollisionMode.MESH)
