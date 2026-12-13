# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_collider_disabled(simulation_app) -> bool:
    from pxr import Usd, UsdGeom, UsdPhysics

    from isaaclab_arena.assets.physics_config import ColliderDisabledCfg

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    disabled = UsdPhysics.CollisionAPI.Apply(UsdGeom.Cube.Define(stage, "/World/disabled").GetPrim())
    untouched = UsdPhysics.CollisionAPI.Apply(UsdGeom.Cube.Define(stage, "/World/untouched").GetPrim())

    config = ColliderDisabledCfg()
    config.validate_target(disabled.GetPrim(), root)
    config.apply(disabled.GetPrim(), root)

    assert disabled.GetCollisionEnabledAttr().Get() is False, "The target collider must be disabled"
    assert untouched.GetCollisionEnabledAttr().Get() is True, "Other colliders must stay enabled"
    return True


def test_collider_disabled():
    result = run_function_with_persistent_simulation_app(_test_collider_disabled)
    assert result
