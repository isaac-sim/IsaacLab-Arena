# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Only the first environment keeps a background's shared lights."""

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


def _test_only_first_env_keeps_shared_light(simulation_app, tmp_path) -> bool:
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
        shared_light_prim_paths=["Sky"],
    )
    arena_environment = IsaacLabArenaEnvironment(name="shared_light", scene=Scene(assets=[background]))
    env = ArenaEnvBuilder(
        arena_environment, ArenaEnvBuilderCfg(num_envs=NUM_ENVS, device="cpu", solve_relations=False)
    ).make_registered()
    try:
        stage = env.unwrapped.sim.stage
        active = []
        for env_index in range(NUM_ENVS):
            dome_light = stage.GetPrimAtPath(f"/World/envs/env_{env_index}/background/Sky")
            assert dome_light.IsValid(), f"Missing the dome light of environment {env_index}"
            active.append(dome_light.IsActive())
        expected = [True] + [False] * (NUM_ENVS - 1)
        assert active == expected, f"Expected dome lights active {expected}, got {active}"
    finally:
        env.close()
    return True


def test_only_first_env_keeps_shared_light(tmp_path):
    assert run_function_with_persistent_simulation_app(_test_only_first_env_keeps_shared_light, tmp_path=tmp_path)
