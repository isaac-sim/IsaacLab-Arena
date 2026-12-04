# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for starting a placement pool from the layouts another process solved."""

import pickle

import pytest

from isaaclab_arena.relations.object_placer import ObjectPlacer
from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
from isaaclab_arena.relations.pooled_object_placer import PooledObjectPlacer
from isaaclab_arena.relations.relation_solver_params import RelationSolverParams
from isaaclab_arena.relations.relations import IsAnchor, On
from isaaclab_arena.tests.dummy_object import DummyObject
from isaaclab_arena.utils.bounding_box import AxisAlignedBoundingBox
from isaaclab_arena.utils.pose import Pose


def _desk_and_box() -> list[DummyObject]:
    desk = DummyObject(name="desk", bounding_box=AxisAlignedBoundingBox((0.0, 0.0, 0.0), (1.0, 1.0, 0.1)))
    desk.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))
    desk.add_relation(IsAnchor())
    box = DummyObject(name="box", bounding_box=AxisAlignedBoundingBox((0.0, 0.0, 0.0), (0.2, 0.2, 0.2)))
    box.add_relation(On(desk))
    return [desk, box]


def _placer_params() -> ObjectPlacerParams:
    return ObjectPlacerParams(
        solver_params=RelationSolverParams(max_iters=20, verbose=False),
        max_placement_attempts=2,
        max_pool_fill_batches=2,
        placement_seed=0,
    )


def _filled_pool_snapshot_after_a_pickle_round_trip():
    pool = PooledObjectPlacer(_desk_and_box(), _placer_params(), pool_size=2 * 3, num_envs=2)
    return pool, pickle.loads(pickle.dumps(pool.export_snapshot()))


def test_a_pool_started_from_a_snapshot_hands_out_the_layouts_that_filled_the_snapshot_pool(monkeypatch):
    """The layouts cross a process boundary by asset name and land on the receiving pool's own assets."""
    source_pool, snapshot = _filled_pool_snapshot_after_a_pickle_round_trip()
    received_assets = _desk_and_box()

    def fail_when_solving(*args, **kwargs):
        raise AssertionError("a pool started from a snapshot must not solve its first fill")

    monkeypatch.setattr(ObjectPlacer, "place_ranked_per_env", fail_when_solving)
    pool = PooledObjectPlacer(received_assets, _placer_params(), pool_size=2 * 3, num_envs=2, snapshot=snapshot)

    assert pool.total_remaining == source_pool.total_remaining == 2 * 3
    for source_layout, layout in zip(source_pool.sample_without_replacement(2), pool.sample_without_replacement(2)):
        assert set(layout.positions) == set(received_assets)
        assert {asset.name: position for asset, position in layout.positions.items()} == {
            asset.name: position for asset, position in source_layout.positions.items()
        }
        assert layout.success == source_layout.success
    assert pool.last_fill_diagnostics.batches


def test_a_pool_started_from_a_snapshot_refills_after_its_layouts_are_used():
    """The snapshot only replaces the first fill; a pool that runs dry solves again."""
    _, snapshot = _filled_pool_snapshot_after_a_pickle_round_trip()
    pool = PooledObjectPlacer(_desk_and_box(), _placer_params(), pool_size=2 * 3, num_envs=2, snapshot=snapshot)
    pool.sample_without_replacement(2 * 3)

    assert len(pool.sample_without_replacement(2)) == 2


def test_a_snapshot_of_another_pool_shape_is_rejected():
    _, snapshot = _filled_pool_snapshot_after_a_pickle_round_trip()

    with pytest.raises(AssertionError, match="envs"):
        PooledObjectPlacer(_desk_and_box(), _placer_params(), pool_size=2 * 3, num_envs=3, snapshot=snapshot)
    with pytest.raises(AssertionError, match="pool size"):
        PooledObjectPlacer(_desk_and_box(), _placer_params(), pool_size=2 * 4, num_envs=2, snapshot=snapshot)
