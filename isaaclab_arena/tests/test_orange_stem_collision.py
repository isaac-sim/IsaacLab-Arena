# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check that the orange_01 library asset spawns with its stem collider turned off."""

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_orange_01_stem_collider_disabled(_simulation_app):
    from isaaclab.sim.utils import create_new_stage
    from pxr import UsdGeom, UsdPhysics

    from isaaclab_arena.assets.object_library import Orange01FruitsVeggiesRobolab

    stage = create_new_stage()
    for index in range(2):
        UsdGeom.Xform.Define(stage, f"/World/env_{index}")
    spawn = Orange01FruitsVeggiesRobolab().object_cfg.spawn
    spawn.func("/World/env_.*/orange", spawn)

    for index in range(2):
        mesh_root = f"/World/env_{index}/orange/orange_01_inst/Orange_01"
        stem = UsdPhysics.CollisionAPI(stage.GetPrimAtPath(f"{mesh_root}/OrangeStem"))
        skin = UsdPhysics.CollisionAPI(stage.GetPrimAtPath(f"{mesh_root}/OrangeSkin"))
        assert stem.GetCollisionEnabledAttr().Get() is False
        assert skin.GetCollisionEnabledAttr().Get() in (True, None)
    return True


def test_orange_01_stem_collider_disabled():
    assert run_function_with_persistent_simulation_app(_test_orange_01_stem_collider_disabled)
