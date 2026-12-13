# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import torch
import tqdm
import traceback

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

NUM_STEPS = 100
HEADLESS = True
MOVEMENT_EPS = 0.001


def _test_object_of_type_base(simulation_app):

    from isaaclab_arena.assets.object_library import LibraryObject
    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.cli.isaaclab_arena_cli import arena_env_builder_cfg_from_argparse, get_isaaclab_arena_cli_parser
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena_relations.object_type import ObjectType
    from isaaclab_arena_relations.utils.pose import Pose

    asset_registry = AssetRegistry()

    class ConeNoPhysics(LibraryObject):
        """
        Cone without physics.
        """

        registry_name = "cone_no_physics"
        tags = ["object"]
        usd_path = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5/Isaac/Props/Shapes/cone.usd"
        default_prim_path = "{ENV_REGEX_NS}/target_cone_no_physics"
        object_type = ObjectType.BASE

        def __init__(self, prim_path: str = default_prim_path, initial_pose: Pose | None = None):
            super().__init__(prim_path=prim_path, initial_pose=initial_pose)

    # Scene
    background = asset_registry.get_asset_by_name("kitchen")()
    embodiment = asset_registry.get_asset_by_name("franka_ik")()
    cone = ConeNoPhysics()

    # Put the thing in the center of the room floating.
    cone.set_initial_pose(Pose(position_xyz=(-1.6, 0.0, 1.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))

    scene = Scene(assets=[background, cone])
    isaaclab_arena_environment = IsaacLabArenaEnvironment(
        name="base_object_test",
        embodiment=embodiment,
        scene=scene,
    )

    try:

        args_cli = get_isaaclab_arena_cli_parser().parse_args([])
        env_builder = ArenaEnvBuilder(isaaclab_arena_environment, arena_env_builder_cfg_from_argparse(args_cli))
        env = env_builder.make_registered()
        env.reset()

        position_before_simulation = torch.tensor(cone.get_initial_pose().position_xyz)

        # Run some zero actions.
        for _ in tqdm.tqdm(range(NUM_STEPS)):
            with torch.inference_mode():
                actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
                env.step(actions)

            # Check the the object is floating.
            position_after_simulation = env.unwrapped.arena_world.get_pose_e(cone.name)[:, :3]
            movement = position_after_simulation.cpu() - position_before_simulation.cpu()
            assert torch.norm(movement).item() < MOVEMENT_EPS, "Object moved. Should not have physics."

    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()
        return False

    finally:
        env.close()

    return True


def test_object_of_type_base():
    result = run_function_with_persistent_simulation_app(
        _test_object_of_type_base,
        headless=HEADLESS,
    )
    assert result, "Test failed"


if __name__ == "__main__":
    test_object_of_type_base()
