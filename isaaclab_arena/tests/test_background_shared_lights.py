# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A background's shared lights are created once, outside the environments."""

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

NUM_ENVS = 3
DOME_INTENSITY = 1000.0
DOME_YAW_DEG = 90.0


def _create_background_with_dome_light(usd_path: str) -> None:
    """Write a background USD holding a floor and a rotated dome light."""
    from pxr import Usd, UsdGeom, UsdLux

    stage = Usd.Stage.CreateNew(usd_path)
    root = UsdGeom.Xform.Define(stage, "/Background")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Cube.Define(stage, "/Background/Floor")
    dome_light = UsdLux.DomeLight.Define(stage, "/Background/Sky")
    dome_light.CreateIntensityAttr(DOME_INTENSITY)
    dome_light.AddRotateZOp().Set(DOME_YAW_DEG)
    stage.Save()


def _test_shared_dome_light_is_created_once(simulation_app, tmp_path) -> bool:
    from pxr import Gf, Usd, UsdGeom, UsdLux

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
    arena_environment = IsaacLabArenaEnvironment(name="shared_dome_light", scene=Scene(assets=[background]))
    env = ArenaEnvBuilder(
        arena_environment, ArenaEnvBuilderCfg(num_envs=NUM_ENVS, device="cpu", solve_relations=False)
    ).make_registered()
    try:
        stage = env.unwrapped.sim.stage
        for env_index in range(NUM_ENVS):
            env_dome_light = stage.GetPrimAtPath(f"/World/envs/env_{env_index}/background/Sky")
            assert env_dome_light.IsValid(), f"Missing the dome light of environment {env_index}"
            assert not env_dome_light.IsActive(), f"The dome light of environment {env_index} must be deactivated"

        dome_lights = [prim for prim in stage.Traverse() if prim.IsA(UsdLux.DomeLight)]
        assert len(dome_lights) == 1, f"Expected one active dome light, found {dome_lights}"
        shared_dome_light = dome_lights[0]
        assert str(shared_dome_light.GetPath()) == "/World/background_shared_lights/Sky"
        assert UsdLux.DomeLight(shared_dome_light).GetIntensityAttr().Get() == DOME_INTENSITY
        T_W_L = UsdGeom.Xformable(shared_dome_light).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        q_W_L = T_W_L.ExtractRotationQuat()
        expected_q_W_L = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), DOME_YAW_DEG).GetQuat()
        # q and -q are the same rotation.
        quat_dot = q_W_L.GetReal() * expected_q_W_L.GetReal() + Gf.Dot(
            q_W_L.GetImaginary(), expected_q_W_L.GetImaginary()
        )
        assert abs(abs(quat_dot) - 1.0) < 1e-6, f"Shared dome light rotation {q_W_L} is not a 90 deg yaw"
    finally:
        env.close()
    return True


def test_shared_dome_light_is_created_once(tmp_path):
    assert run_function_with_persistent_simulation_app(_test_shared_dome_light_is_created_once, tmp_path=tmp_path)
