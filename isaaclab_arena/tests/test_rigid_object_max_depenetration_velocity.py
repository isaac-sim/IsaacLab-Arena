# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check the depenetration velocity limit that spawned rigid objects receive."""

from pathlib import Path

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

MAX_DEPENETRATION_VELOCITY_ATTRIBUTE = "physxRigidBody:maxDepenetrationVelocity"


def _write_rigid_box_asset(path: Path, max_depenetration_velocity: float | None = None) -> None:
    """Write a USD with one rigid body, which sets a depenetration velocity limit only when one is given."""
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateNew(str(path))
    box = UsdGeom.Xform.Define(stage, "/Box").GetPrim()
    stage.SetDefaultPrim(box)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.RigidBodyAPI.Apply(box)
    UsdPhysics.MassAPI.Apply(box).CreateMassAttr(0.1)
    if max_depenetration_velocity is not None:
        PhysxSchema.PhysxRigidBodyAPI.Apply(box).CreateMaxDepenetrationVelocityAttr(max_depenetration_velocity)
    collider = UsdGeom.Cube.Define(stage, "/Box/collision")
    collider.CreateSizeAttr(0.05)
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    stage.GetRootLayer().Save()


def _test_rigid_object_max_depenetration_velocity(simulation_app, tmp_path: Path) -> bool:
    import isaaclab.sim as sim_utils
    from isaaclab.sim.utils import create_new_stage

    from isaaclab_arena.assets.object import RIGID_OBJECT_MAX_DEPENETRATION_VELOCITY, Object
    from isaaclab_arena.assets.object_type import ObjectType

    create_new_stage()
    asset_path = tmp_path / "box.usda"
    _write_rigid_box_asset(asset_path)

    # An object without rigid body properties gets Arena's limit.
    box = Object(name="box", usd_path=str(asset_path))
    assert box.object_type == ObjectType.RIGID
    spawn_cfg = box.object_cfg.spawn
    box_prim = spawn_cfg.func("/World/Box", spawn_cfg)
    assert box_prim.GetAttribute(MAX_DEPENETRATION_VELOCITY_ATTRIBUTE).Get() == pytest.approx(
        RIGID_OBJECT_MAX_DEPENETRATION_VELOCITY
    )

    # Arena's limit replaces a limit set in the USD.
    usd_limit = 2.0
    asset_with_usd_limit_path = tmp_path / "box_with_usd_limit.usda"
    _write_rigid_box_asset(asset_with_usd_limit_path, max_depenetration_velocity=usd_limit)
    box_with_usd_limit = Object(name="box_with_usd_limit", usd_path=str(asset_with_usd_limit_path))
    spawn_cfg = box_with_usd_limit.object_cfg.spawn
    box_with_usd_limit_prim = spawn_cfg.func("/World/BoxWithUsdLimit", spawn_cfg)
    assert box_with_usd_limit_prim.GetAttribute(MAX_DEPENETRATION_VELOCITY_ATTRIBUTE).Get() == pytest.approx(
        RIGID_OBJECT_MAX_DEPENETRATION_VELOCITY
    )

    # Rigid body properties set by the object are kept.
    own_limit = 2.0
    box_with_own_limit = Object(
        name="box_with_own_limit",
        usd_path=str(asset_path),
        spawn_cfg_addon={"rigid_props": sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=own_limit)},
    )
    spawn_cfg = box_with_own_limit.object_cfg.spawn
    box_with_own_limit_prim = spawn_cfg.func("/World/BoxWithOwnLimit", spawn_cfg)
    assert box_with_own_limit_prim.GetAttribute(MAX_DEPENETRATION_VELOCITY_ATTRIBUTE).Get() == pytest.approx(own_limit)
    return True


def test_rigid_object_max_depenetration_velocity(tmp_path):
    assert run_function_with_persistent_simulation_app(_test_rigid_object_max_depenetration_velocity, tmp_path=tmp_path)
