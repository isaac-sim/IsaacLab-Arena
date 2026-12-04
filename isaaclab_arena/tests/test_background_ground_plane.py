# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A background's ground plane, spawned once and shared by all environments."""

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

BACKGROUND_Z = 0.2
GROUND_PLANE_Z = -0.5
MAPLE_TABLE_GROUND_PLANE_Z = -0.697
SPHERE_RADIUS = 0.1


def _get_enabled_plane_colliders(stage):
    """Return the plane prims on the stage whose collision is enabled."""
    from pxr import UsdGeom, UsdPhysics

    plane_colliders = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Plane) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            plane_colliders.append(prim)
    return plane_colliders


def _get_sphere_heights_after_settling(env, sphere_name):
    """Step the environment with zero actions and return each environment's sphere height [m]."""
    import torch

    import warp as wp

    action = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
    with torch.inference_mode():
        for _ in range(30):
            env.step(action)
    return wp.to_torch(env.unwrapped.scene[sphere_name].data.root_pos_w)[:, 2]


def _test_objects_rest_on_shared_ground_plane(simulation_app, output_dir) -> bool:
    import torch

    from pxr import Usd, UsdGeom

    from isaaclab_arena.assets.background import Background
    from isaaclab_arena.assets.object_library import Sphere
    from isaaclab_arena.embodiments.no_embodiment import NoEmbodiment
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.utils.pose import Pose

    # A background without colliders of its own, so only the shared plane can stop the spheres.
    background_path = str(output_dir / "background.usd")
    background_stage = Usd.Stage.CreateNew(background_path)
    background_stage.SetDefaultPrim(UsdGeom.Xform.Define(background_stage, "/Background").GetPrim())
    background_stage.GetRootLayer().Save()

    background = Background(
        name="background",
        usd_path=background_path,
        object_min_z=-10.0,
        initial_pose=Pose(position_xyz=(0.0, 0.0, BACKGROUND_Z), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)),
        reset_nested_physics=False,
        ground_plane_z=GROUND_PLANE_Z,
    )
    sphere = Sphere(initial_pose=Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))
    arena_environment = IsaacLabArenaEnvironment(
        name="shared_ground_plane",
        scene=Scene(assets=[background, sphere]),
        embodiment=NoEmbodiment(),
    )
    builder = ArenaEnvBuilder(arena_environment, ArenaEnvBuilderCfg(num_envs=2, solve_relations=False))
    env = builder.make_registered()
    try:
        env.reset()
        plane_colliders = _get_enabled_plane_colliders(env.unwrapped.sim.stage)
        assert len(plane_colliders) == 1, f"Expected one shared ground plane collider, found {plane_colliders}"
        assert not str(plane_colliders[0].GetPath()).startswith("/World/envs/"), "The ground plane must be global"

        sphere_heights = _get_sphere_heights_after_settling(env, sphere.name)
        # The plane follows the background's height, as the per-environment plane it replaces did.
        expected_heights = torch.full_like(sphere_heights, BACKGROUND_Z + GROUND_PLANE_Z + SPHERE_RADIUS)
        assert torch.allclose(
            sphere_heights, expected_heights, atol=0.01
        ), f"Spheres must rest on the shared ground plane, got heights {sphere_heights.tolist()}"
    finally:
        env.close()
    return True


def test_objects_rest_on_shared_ground_plane(tmp_path):
    assert run_function_with_persistent_simulation_app(_test_objects_rest_on_shared_ground_plane, output_dir=tmp_path)


def _test_maple_table_shares_one_ground_plane(simulation_app, cli_options) -> bool:
    import torch

    from pxr import Usd, UsdGeom

    from isaaclab_arena.assets.object_library import Sphere
    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.cli.isaaclab_arena_cli import arena_env_builder_cfg_from_argparse, get_isaaclab_arena_cli_parser
    from isaaclab_arena.embodiments.no_embodiment import NoEmbodiment
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.utils.pose import Pose

    background = AssetRegistry().get_asset_by_name("maple_table_robolab")()
    # Beyond the far edge of the tabletop, so the sphere falls to the floor.
    sphere = Sphere(initial_pose=Pose(position_xyz=(1.3, 0.0, 0.3), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))
    arena_environment = IsaacLabArenaEnvironment(
        name="maple_table_ground_plane",
        scene=Scene(assets=[background, sphere]),
        embodiment=NoEmbodiment(),
    )
    args = get_isaaclab_arena_cli_parser().parse_args(["--num_envs", "2", "--no_solve_relations", *cli_options])
    builder = ArenaEnvBuilder(arena_environment, arena_env_builder_cfg_from_argparse(args))
    env = builder.make_registered()
    try:
        env.reset()
        # Each environment's copy of the scene's own plane is disabled; one shared plane replaces them.
        plane_colliders = _get_enabled_plane_colliders(env.unwrapped.sim.stage)
        assert len(plane_colliders) == 1, f"Expected one shared ground plane collider, found {plane_colliders}"
        plane_path = str(plane_colliders[0].GetPath())
        assert not plane_path.startswith("/World/envs/"), f"The ground plane must be global, found {plane_path}"
        plane_world_transform = UsdGeom.Xformable(plane_colliders[0]).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()
        )
        assert plane_world_transform.ExtractTranslation()[2] == pytest.approx(MAPLE_TABLE_GROUND_PLANE_Z)

        sphere_heights = _get_sphere_heights_after_settling(env, sphere.name)
        expected_heights = torch.full_like(sphere_heights, MAPLE_TABLE_GROUND_PLANE_Z + SPHERE_RADIUS)
        assert torch.allclose(
            sphere_heights, expected_heights, atol=0.01
        ), f"Spheres must rest on the Maple table's floor, got heights {sphere_heights.tolist()}"
    finally:
        env.close()
    return True


def test_maple_table_shares_one_ground_plane():
    assert run_function_with_persistent_simulation_app(_test_maple_table_shares_one_ground_plane, cli_options=())


@pytest.mark.with_newton
def test_maple_table_shares_one_ground_plane_with_newton():
    assert run_function_with_persistent_simulation_app(
        _test_maple_table_shares_one_ground_plane, cli_options=("--presets", "newton")
    )
