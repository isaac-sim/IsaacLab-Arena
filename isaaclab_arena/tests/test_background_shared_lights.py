# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A cloned background contributes one stage-wide light."""

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

NUM_ENVS = 3


def _create_background_with_dome_light(usd_path: str) -> None:
    """Write a background USD holding a floor and a dome light."""
    from pxr import Usd, UsdGeom, UsdLux

    stage = Usd.Stage.CreateNew(usd_path)
    root = UsdGeom.Xform.Define(stage, "/Background")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Cube.Define(stage, "/Background/Floor")
    UsdGeom.Xform.Define(stage, "/Background/Rig").AddRotateZOp().Set(45.0)
    UsdLux.DomeLight.Define(stage, "/Background/Rig/Sky").CreateIntensityAttr(1000.0)
    stage.Save()


def _test_shared_background_light(simulation_app, tmp_path, usd_copies: bool) -> bool:
    from isaaclab.cloner import UsdReplicateContext
    from pxr import UsdGeom, UsdLux

    from isaaclab_arena.assets.background import Background
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene

    background_path = tmp_path / "background_with_dome_light.usda"
    _create_background_with_dome_light(str(background_path))
    background = Background(
        name="background",
        object_min_z=0.0,
        usd_path=str(background_path),
        shared_light_prim_paths=["Rig/Sky"],
    )
    if usd_copies:
        background.object_cfg.cloning_contexts = (UsdReplicateContext,)
    arena_environment = IsaacLabArenaEnvironment(name="shared_light", scene=Scene(assets=[background]))
    env = ArenaEnvBuilder(
        arena_environment, ArenaEnvBuilderCfg(num_envs=NUM_ENVS, device="cpu", solve_relations=False)
    ).make_registered()
    try:
        stage = env.unwrapped.sim.stage
        lights = [prim for prim in stage.Traverse() if prim.IsA(UsdLux.DomeLight)]
        assert len(lights) == 1
        assert UsdLux.DomeLight(lights[0]).GetIntensityAttr().Get() == 1000.0
        assert lights[0].GetPath() == "/World/ArenaSharedLights/background/Rig/Sky"
        T_W_L = UsdGeom.XformCache().GetLocalToWorldTransform(lights[0])
        assert T_W_L.ExtractRotation().GetAngle() == pytest.approx(45.0)
        if usd_copies:
            for root in env.unwrapped.scene.env_prim_paths:
                assert stage.GetPrimAtPath(f"{root}/background/Floor")
                light = stage.GetPrimAtPath(f"{root}/background/Rig/Sky")
                assert light and not light.IsActive()
    finally:
        env.close()
    return True


@pytest.mark.parametrize("usd_copies", [False, True], ids=["native", "usd"])
def test_shared_background_light(tmp_path, usd_copies):
    assert run_function_with_persistent_simulation_app(
        _test_shared_background_light, tmp_path=tmp_path, usd_copies=usd_copies
    )
