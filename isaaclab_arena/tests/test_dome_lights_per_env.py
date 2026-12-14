# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A dome light authored in a background USD lights the scene once, however many environments there are."""

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

NUM_ENVS = 3


def _create_background_with_dome_light(usd_path: str) -> None:
    """Write a background USD holding a floor and a dome light."""
    from pxr import Usd, UsdGeom, UsdLux

    stage = Usd.Stage.CreateNew(usd_path)
    root = UsdGeom.Xform.Define(stage, "/Background")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Cube.Define(stage, "/Background/Floor")
    UsdLux.DomeLight.Define(stage, "/Background/Sky").CreateIntensityAttr(1000.0)
    stage.Save()


def _test_only_first_env_dome_light_is_visible(simulation_app, tmp_path) -> bool:
    from pxr import UsdGeom

    from isaaclab_arena.assets.background import Background
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene

    background_path = tmp_path / "background_with_dome_light.usda"
    _create_background_with_dome_light(str(background_path))
    background = Background(name="background", object_min_z=0.0, usd_path=str(background_path))
    arena_environment = IsaacLabArenaEnvironment(name="dome_light_per_env", scene=Scene(assets=[background]))
    env = ArenaEnvBuilder(
        arena_environment, ArenaEnvBuilderCfg(num_envs=NUM_ENVS, device="cpu", solve_relations=False)
    ).make_registered()
    try:
        stage = env.unwrapped.sim.stage
        visibilities = []
        for env_index in range(NUM_ENVS):
            dome_light = stage.GetPrimAtPath(f"/World/envs/env_{env_index}/background/Sky")
            assert dome_light.IsValid(), f"Missing the dome light of environment {env_index}"
            visibilities.append(UsdGeom.Imageable(dome_light).ComputeVisibility())
        expected = [UsdGeom.Tokens.inherited] + [UsdGeom.Tokens.invisible] * (NUM_ENVS - 1)
        assert visibilities == expected, f"Expected dome light visibilities {expected}, got {visibilities}"
    finally:
        env.close()
    return True


def test_only_first_env_dome_light_is_visible(tmp_path):
    assert run_function_with_persistent_simulation_app(_test_only_first_env_dome_light_is_visible, tmp_path=tmp_path)
