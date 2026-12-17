# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the relation placement orchestration API."""

import pytest


def _make_desk():
    from isaaclab_arena.tests.dummy_object import DummyObject
    from isaaclab_arena_relations.relations import IsAnchor
    from isaaclab_arena_relations.utils.bounding_box import AxisAlignedBoundingBox
    from isaaclab_arena_relations.utils.pose import Pose

    desk = DummyObject(
        name="desk",
        bounding_box=AxisAlignedBoundingBox(min_point=(0.0, 0.0, 0.0), max_point=(1.0, 1.0, 0.1)),
    )
    desk.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))
    desk.add_relation(IsAnchor())
    return desk


def _make_box(name: str = "box"):
    from isaaclab_arena.tests.dummy_object import DummyObject
    from isaaclab_arena_relations.utils.bounding_box import AxisAlignedBoundingBox

    return DummyObject(
        name=name,
        bounding_box=AxisAlignedBoundingBox(min_point=(0.0, 0.0, 0.0), max_point=(0.2, 0.2, 0.2)),
    )


class _FakePlacementPool:
    def __init__(self, layouts, objects=None) -> None:
        self._layouts = layouts
        self._objects = objects or []

    @property
    def objects(self):
        return self._objects

    @property
    def had_fallbacks(self):
        return False

    def sample_with_replacement(self, count: int):
        return self._layouts[:count]


def _fallback_layout(positions):
    """A failed (best-loss fallback) PlacementResult: a failing required check makes success False."""
    from isaaclab_arena_relations.placement_result import PlacementResult
    from isaaclab_arena_relations.validation.types import PlacementCheck, PlacementValidationResults

    return PlacementResult(
        validation_results=PlacementValidationResults(validation_results={PlacementCheck.NO_OVERLAP: False}),
        positions=positions,
        final_loss=1.0,
        attempts=1,
    )


def test_prepare_live_relation_placement_with_no_objects_returns_empty_result():
    from isaaclab_arena.environments.relation_solver_interface import prepare_live_relation_placement

    sampler = prepare_live_relation_placement([], num_envs=1, scene_assets=[])

    assert sampler is None


def test_prepare_live_relation_placement_requires_unique_asset_names():
    from isaaclab_arena.environments.relation_solver_interface import prepare_live_relation_placement

    with pytest.raises(AssertionError, match="names must be unique"):
        prepare_live_relation_placement([_make_box(), _make_box()], num_envs=1)


def test_prepare_live_relation_placement_rejects_scene_name_collision():
    from isaaclab_arena.environments.relation_solver_interface import prepare_live_relation_placement
    from isaaclab_arena.tests.dummy_embodiment import DummyEmbodiment
    from isaaclab_arena_relations.utils.bounding_box import AxisAlignedBoundingBox

    embodiment = DummyEmbodiment(
        name="droid",
        scene_name="robot",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.2, -0.2, 0.0), max_point=(0.2, 0.2, 1.0)),
    )

    with pytest.raises(AssertionError, match="duplicate scene keys"):
        prepare_live_relation_placement([_make_box("robot"), embodiment], num_envs=1)


def test_prepare_live_relation_placement_with_only_anchors_returns_no_sampler():
    from isaaclab_arena.environments.relation_solver_interface import prepare_live_relation_placement
    from isaaclab_arena_relations.object_placer_params import ObjectPlacerParams

    params = ObjectPlacerParams(placement_seed=11, resolve_on_reset=False)
    sampler = prepare_live_relation_placement(
        [_make_desk()],
        num_envs=3,
        placer_params=params,
    )

    assert sampler is None


def test_static_prepare_live_relation_placement_reuses_object_only_placement():
    from isaaclab_arena.environments.relation_solver_interface import prepare_live_relation_placement
    from isaaclab_arena_relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena_relations.relations import On
    from isaaclab_arena_relations.utils.pose import PosePerEnv

    desk = _make_desk()
    box = _make_box()
    box.add_relation(On(desk, clearance_m=0.01))

    params = ObjectPlacerParams(placement_seed=7, resolve_on_reset=False)
    sampler = prepare_live_relation_placement(
        [desk, box],
        num_envs=2,
        placer_params=params,
    )

    assert sampler is not None

    initial_pose = box.get_initial_pose()
    assert isinstance(initial_pose, PosePerEnv)
    assert len(initial_pose.poses) == 2
    assert not box.has_pose_reset_event()


def test_prepare_live_relation_placement_places_each_env_for_its_object_set_member():
    from unittest.mock import patch

    from isaaclab_arena.assets.object import Object
    from isaaclab_arena.assets.object_set import RigidObjectSet
    from isaaclab_arena.assets.object_type import ObjectType
    from isaaclab_arena.assets.spawn_cfg_geometry import SpawnCfgGeometry
    from isaaclab_arena.environments.relation_solver_interface import prepare_live_relation_placement
    from isaaclab_arena_relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena_relations.relations import On
    from isaaclab_arena_relations.utils.bounding_box import AxisAlignedBoundingBox

    desk = _make_desk()
    object_sets = []
    for set_name in ("cans", "bottles"):
        # One member's bottom is at its root and the other's 0.2 below, so the root height shows which one was placed.
        low = Object(name=f"{set_name}_low", object_type=ObjectType.RIGID, usd_path=f"/tmp/{set_name}_low.usd")
        low.bounding_box = AxisAlignedBoundingBox(min_point=(0.0, 0.0, 0.0), max_point=(0.1, 0.1, 0.1))
        high = Object(name=f"{set_name}_high", object_type=ObjectType.RIGID, usd_path=f"/tmp/{set_name}_high.usd")
        high.bounding_box = AxisAlignedBoundingBox(min_point=(0.0, 0.0, -0.2), max_point=(0.1, 0.1, -0.1))
        # The members' USD paths are placeholders, so contact-body discovery must not open them.
        with patch.object(SpawnCfgGeometry, "get_contact_body_path", return_value="/rigid"):
            object_set = RigidObjectSet(name=set_name, objects=[low, high], random_choice=True)
        object_set.add_relation(On(desk, clearance_m=0.01))
        object_sets.append(object_set)

    num_envs = 4
    params = ObjectPlacerParams(placement_seed=7, resolve_on_reset=False)
    sampler = prepare_live_relation_placement([desk, *object_sets], num_envs=num_envs, placer_params=params)

    assert sampler is not None
    for object_set in object_sets:
        assert len(object_set.variant_indices_by_env) == num_envs
        for env_index, pose in enumerate(object_set.get_initial_pose().poses):
            member = object_set.objects[object_set.variant_indices_by_env[env_index]]
            # Desk top 0.1 plus clearance 0.01.
            bottom_z = pose.position_xyz[2] + member.get_bounding_box().min_point[0, 2].item()
            assert abs(bottom_z - 0.11) < 0.01, f"{object_set.name} env {env_index}: bottom z={bottom_z:.4f}"


def test_construction_pose_rejects_layout_missing_non_anchor():
    from isaaclab_arena.environments.relation_solver_interface import _seed_spawn_config_from_layouts

    desk = _make_desk()
    box = _make_box()

    with pytest.raises(AssertionError, match="missing non-anchor asset 'box'"):
        _seed_spawn_config_from_layouts(
            assets=[desk, box],
            anchor_assets={desk},
            layouts=[_fallback_layout(positions={})],
        )


def test_placement_sampler_uses_runtime_assets(monkeypatch):
    import isaaclab_arena.environments.relation_solver_interface as interface_module
    from isaaclab_arena.environments.relation_solver_interface import prepare_live_relation_placement
    from isaaclab_arena_relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena_relations.utils.pose import Pose, PosePerEnv

    desk = _make_desk()
    box = _make_box()
    placement_pool = _FakePlacementPool(
        [_fallback_layout(positions={box: (0.1, 0.2, 0.3)})],
        objects=[desk, box],
    )
    monkeypatch.setattr(interface_module, "PooledObjectPlacer", lambda **_kwargs: placement_pool)

    sampler = prepare_live_relation_placement(
        [desk, box],
        placer_params=ObjectPlacerParams(resolve_on_reset=True),
        num_envs=3,
    )

    assert sampler is not None
    assert [asset.name for asset in sampler.placement_pool.objects] == [
        "desk",
        "box",
    ]
    assert desk.get_initial_pose() == Pose(position_xyz=(0.0, 0.0, 0.0))
    initial_pose = box.get_initial_pose()
    assert isinstance(initial_pose, PosePerEnv)
    assert len(initial_pose.poses) == 3
    assert all(pose.position_xyz == (0.1, 0.2, 0.3) for pose in initial_pose.poses)
    assert not box.has_pose_reset_event()


def test_dynamic_spawn_pose_event_cfg_deepcopy_after_mesh_solve():
    """EventTermCfg deep-copies params; handle shares the pool across config copies."""
    import copy
    import trimesh

    from isaaclab.managers import EventTermCfg

    from isaaclab_arena.environments.relation_solver_interface import (
        make_placement_event,
        prepare_live_relation_placement,
    )
    from isaaclab_arena_relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena_relations.relation_solver_params import CollisionMode, RelationSolverParams
    from isaaclab_arena_relations.relations import On

    desk = _make_desk()
    box = _make_box()
    box.add_relation(On(desk, clearance_m=0.01))
    box.collision_mode = CollisionMode.MESH
    box._collision_mesh = trimesh.creation.box(extents=(0.2, 0.2, 0.2))

    params = ObjectPlacerParams(
        placement_seed=17,
        resolve_on_reset=True,
        min_unique_layouts_per_env=1,
        solver_params=RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=50),
    )
    sampler = prepare_live_relation_placement([desk, box], num_envs=1, placer_params=params)

    assert sampler is not None
    event_cfg = make_placement_event(sampler)
    assert isinstance(event_cfg, EventTermCfg)
    copy.deepcopy(event_cfg)
    from isaaclab.utils.configclass import _validate

    _validate(event_cfg, prefix="")


def test_static_embodiment_placement_stores_per_env_poses(monkeypatch):
    import isaaclab_arena.environments.relation_solver_interface as interface_module
    from isaaclab_arena.environments.relation_solver_interface import prepare_live_relation_placement
    from isaaclab_arena.tests.dummy_embodiment import DummyEmbodiment
    from isaaclab_arena_relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena_relations.utils.bounding_box import AxisAlignedBoundingBox
    from isaaclab_arena_relations.utils.pose import PosePerEnv

    desk = _make_desk()
    robot = DummyEmbodiment(
        name="robot",
        bounding_box=AxisAlignedBoundingBox(
            min_point=(-0.2, -0.2, 0.0),
            max_point=(0.2, 0.2, 1.0),
        ),
    )
    layouts = [
        _fallback_layout(positions={robot: (0.1, 0.2, 0.0)}),
        _fallback_layout(positions={robot: (0.3, 0.4, 0.0)}),
    ]
    placement_pool = _FakePlacementPool(layouts)
    monkeypatch.setattr(interface_module, "PooledObjectPlacer", lambda **_kwargs: placement_pool)

    sampler = prepare_live_relation_placement(
        [desk, robot],
        placer_params=ObjectPlacerParams(resolve_on_reset=False),
        num_envs=2,
    )

    assert sampler is not None
    initial_pose = robot.get_initial_pose()
    assert isinstance(initial_pose, PosePerEnv)
    assert initial_pose.poses[0].position_xyz == (0.1, 0.2, 0.0)
    assert initial_pose.poses[1].position_xyz == (0.3, 0.4, 0.0)


def test_static_initial_poses_reject_layout_missing_non_anchor():
    from isaaclab_arena.environments.relation_solver_interface import _seed_spawn_config_from_layouts

    desk = _make_desk()
    missing_box = _make_box("missing_box")
    placed_box = _make_box("placed_box")
    layouts = [
        _fallback_layout(positions={placed_box: (0.1, 0.0, 0.2)}),
        _fallback_layout(positions={placed_box: (0.2, 0.0, 0.2)}),
    ]

    with pytest.raises(AssertionError, match="missing non-anchor asset 'missing_box'"):
        _seed_spawn_config_from_layouts(
            assets=[desk, missing_box, placed_box],
            anchor_assets={desk},
            layouts=layouts,
        )


def test_set_initial_pose_create_reset_event_flag_controls_reset_event():
    """create_reset_event=False sets the construction pose only; the default also registers the reset event."""
    from isaaclab_arena_relations.utils.pose import Pose

    box = _make_box()
    assert not box.has_pose_reset_event()

    box.set_initial_pose(
        Pose(position_xyz=(0.1, 0.2, 0.3), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)), create_reset_event=False
    )
    assert not box.has_pose_reset_event()

    box.set_initial_pose(Pose(position_xyz=(0.1, 0.2, 0.3), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))
    assert box.has_pose_reset_event()
