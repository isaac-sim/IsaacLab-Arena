# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""An MDP2 environment composed from Arena's objects, relation placement, an embodiment, and a task, without the
environment builder."""

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

NUM_ENVS = 3


def _test_mdp2_compose_objects_placement_embodiment_and_task(simulation_app) -> bool:
    import torch

    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab_experimental import mdp2
    from isaaclab_experimental.envs import MDP2RLEnv, MDP2RLEnvCfg

    from isaaclab_arena.assets.object_reference import ObjectReference
    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import ARENA_DECIMATION
    from isaaclab_arena.mdp2.env_builder import build_mdp2_sim_cfg
    from isaaclab_arena.tasks.pick_and_place_task import PickAndPlaceTask
    from isaaclab_arena_relations.mdp2.placement import LAYOUT_EVENT_NAME, RelationPlacement
    from isaaclab_arena_relations.object_type import ObjectType
    from isaaclab_arena_relations.relations import IsAnchor, On

    # Objects, their relations, and lights, as an Arena environment declares them.
    assets = AssetRegistry()
    background = assets.get_asset_by_name("maple_table_robolab")()
    table = ObjectReference(
        name="table",
        prim_path="{ENV_REGEX_NS}/maple_table_robolab/table",
        parent_asset=background,
        object_type=ObjectType.RIGID,
    )
    table.add_relation(IsAnchor())
    cube = assets.get_asset_by_name("rubiks_cube_hot3d_robolab")(name="pick_up_object")
    bowl = assets.get_asset_by_name("bowl_ycb_robolab")(name="destination_location")
    cube.add_relation(On(table))
    bowl.add_relation(On(table))
    light = assets.get_asset_by_name("light")()
    objects = [background, table, cube, bowl, light]
    robot = assets.get_asset_by_name("droid_abs_joint_pos")(enable_cameras=False)
    task = PickAndPlaceTask(
        pick_up_object=cube, destination_location=bowl, background_scene=background, episode_length_s=2.0
    )
    task.configure_for_embodiment(robot)

    # Solve the relations before composing, which reads the objects' spawn poses.
    placement = RelationPlacement.solve(objects, num_envs=NUM_ENVS, embodiment=robot, seed=7)
    task_cfg = mdp2.compose(*objects, robot, task, placement)
    assert list(task_cfg.scene)[:2] == ["maple_table_robolab", "maple_table_robolab_ground_plane"]
    assert {"table", "pick_up_object", "destination_location", "light", "robot"} <= task_cfg.scene.keys()
    # Placement resets the cube and the bowl after the objects' own resets.
    assert list(task_cfg.events)[-1] == LAYOUT_EVENT_NAME
    assert "reset_pick_up_object_pose" not in task_cfg.events, "Placement owns the poses of the objects it places"

    env_cfg = MDP2RLEnvCfg(
        sim=build_mdp2_sim_cfg(),
        scene=InteractiveSceneCfg(num_envs=NUM_ENVS, env_spacing=2.0, replicate_physics=False),
        task=task_cfg,
        decimation=ARENA_DECIMATION,
        seed=7,
    )
    env_cfg.sim.device = "cuda:0"
    env = MDP2RLEnv(env_cfg)
    try:
        env.reset()
        origins = env.scene.env_origins
        # Each world starts from one of the solved layouts.
        for name in ("pick_up_object", "destination_location"):
            t_E_O = env.scene[name].data.root_link_pose_w.torch[:, :3] - origins
            t_E_layouts = torch.tensor(
                [layout.poses[name].position_xyz for layout in placement.layouts], device=env.device
            )
            distance = torch.cdist(t_E_O, t_E_layouts).min(dim=1).values
            assert (distance < 1e-4).all(), f"{name} does not start from a solved layout: {distance.tolist()}"
        actions = torch.zeros(NUM_ENVS, 8, device=env.device)
        actions[:, :7] = env.scene["robot"].data.default_joint_pos.torch[:, :7]
        for _ in range(5):
            env.step(actions)
    finally:
        env.close()
    return True


def test_mdp2_compose_objects_placement_embodiment_and_task():
    assert run_function_with_persistent_simulation_app(_test_mdp2_compose_objects_placement_embodiment_and_task)
