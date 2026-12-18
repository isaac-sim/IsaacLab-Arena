# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import torch
import tqdm
import traceback

import pytest
import warp as wp

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

NUM_STEPS = 10
HEADLESS = True
# The per-env pose is checked right after reset, before any physics step: the box at (0.4, 0.4) is ejected
# from the kitchen geometry within the first step in some run orderings, so stepping first is unreliable
# regardless of how few steps we take. The tolerance only needs to absorb the reset write's round-trip
# precision - far tighter than the 0.4 m spacing between the two envs, so a swapped per-env index is caught.
PLACEMENT_EPS = 0.02

# For object initial velocity test: min displacement in velocity direction
OBJECT_VELOCITY_MIN_DISPLACEMENT = 0.05  # minimum movement in meters

# Microwave door angle configured as the initial joint state, in radians. The door opens toward -pi/2.
INITIAL_DOOR_ANGLE = -0.5


def _test_set_object_pose_per_env_event(simulation_app):
    """Returns a scene which we use for these tests."""

    from isaaclab.managers import EventTermCfg, SceneEntityCfg

    from isaaclab_arena.assets.object_reference import ObjectReference
    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.cli.isaaclab_arena_cli import arena_env_builder_cfg_from_argparse, get_isaaclab_arena_cli_parser
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.tasks.pick_and_place_task import PickAndPlaceTask
    from isaaclab_arena.terms.events import set_object_pose_per_env
    from isaaclab_arena.utils.pose import Pose

    asset_registry = AssetRegistry()

    background = asset_registry.get_asset_by_name("kitchen_with_open_drawer")()
    embodiment = asset_registry.get_asset_by_name("franka_ik")()
    cracker_box = asset_registry.get_asset_by_name("cracker_box")()
    destination_location = ObjectReference(
        name="destination_location",
        prim_path="{ENV_REGEX_NS}/kitchen_with_open_drawer/Cabinet_B_02",
        parent_asset=background,
    )

    scene = Scene(assets=[background, cracker_box, destination_location])
    isaaclab_arena_environment = IsaacLabArenaEnvironment(
        name="robot_initial_position",
        embodiment=embodiment,
        scene=scene,
        task=PickAndPlaceTask(cracker_box, destination_location, background),
        teleop_device=None,
    )

    # Build the cfg, but dont register so we can make some adjustments.
    NUM_ENVS = 2
    args_cli = get_isaaclab_arena_cli_parser().parse_args([])
    args_cli.num_envs = NUM_ENVS
    env_builder = ArenaEnvBuilder(isaaclab_arena_environment, arena_env_builder_cfg_from_argparse(args_cli))
    env_cfg, env_kwargs = env_builder.build_env_cfg()

    # Replace the pose reset term:
    # - from: constant per env,
    # - to: per env pose
    pose_list = [
        Pose(position_xyz=(0.4, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)),
        Pose(position_xyz=(0.4, 0.4, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)),
    ]
    env_cfg.events.reset_pick_up_object_pose = EventTermCfg(
        func=set_object_pose_per_env,
        mode="reset",
        params={
            "pose_list": pose_list,
            "asset_cfg": SceneEntityCfg(cracker_box.name),
        },
    )

    env = env_builder.make_registered(env_cfg, env_kwargs)
    env.reset()

    try:

        # Check the pose right after reset, before the box is stepped: the reset event is the unit under
        # test, so we verify each env received its assigned pose rather than where physics carries it.
        cracker_box_poses = env.unwrapped.arena_world.get_pose_e(cracker_box.name)
        initial_poses = torch.cat(
            (
                pose_list[0].to_tensor(device=env.unwrapped.device).unsqueeze(0),
                pose_list[1].to_tensor(device=env.unwrapped.device).unsqueeze(0),
            ),
            dim=0,
        )
        position_errors = torch.norm(cracker_box_poses[:, :3] - initial_poses[:, :3], dim=1)
        print(f"Cranker box poses: {cracker_box_poses}")
        print(f"Initial poses: {initial_poses}")
        print(f"Position errors: {position_errors}")
        assert torch.all(position_errors < PLACEMENT_EPS), "Position errors are too large"

    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()
        return False

    finally:
        env.close()

    return True


def _test_object_moves_with_initial_velocity(simulation_app):
    """Test that a sphere moves with the given initial velocity after reset."""
    import isaaclab.sim as sim_utils

    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.cli.isaaclab_arena_cli import arena_env_builder_cfg_from_argparse, get_isaaclab_arena_cli_parser
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.utils.pose import Pose
    from isaaclab_arena.utils.velocity import Velocity

    asset_registry = AssetRegistry()
    no_gravity_cfg = sim_utils.SphereCfg(
        radius=0.1,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.2)),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            max_angular_velocity=1000.0,
            max_linear_velocity=1000.0,
            max_depenetration_velocity=5.0,
            disable_gravity=True,
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.25),
    )
    sphere = asset_registry.get_asset_by_name("sphere")(spawner_cfg=no_gravity_cfg)

    initial_velocity = Velocity(linear_xyz=(-0.5, 0.0, 0.0))  # There is a wall in +x
    sphere.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.5), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))
    sphere.set_initial_velocity(initial_velocity)

    scene = Scene(assets=[sphere])
    isaaclab_arena_environment = IsaacLabArenaEnvironment(
        name="object_initial_velocity_test",
        scene=scene,
    )

    args_cli = get_isaaclab_arena_cli_parser().parse_args([])
    args_cli.num_envs = 1
    env_builder = ArenaEnvBuilder(isaaclab_arena_environment, arena_env_builder_cfg_from_argparse(args_cli))
    env = env_builder.make_registered()
    env.reset()

    try:
        initial_position = wp.to_torch(env.unwrapped.scene[sphere.name].data.root_pose_w)[0, :3].clone()
        initial_position[:3] -= env.unwrapped.scene.env_origins[0]

        for _ in tqdm.tqdm(range(NUM_STEPS)):
            with torch.inference_mode():
                actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
                env.step(actions)

        final_position = wp.to_torch(env.unwrapped.scene[sphere.name].data.root_pose_w)[0, :3].clone()
        final_position[:3] -= env.unwrapped.scene.env_origins[0]

        print(f"Initial position: {initial_position}")
        print(f"Final position: {final_position}")

        displacement = final_position - initial_position
        assert (
            displacement[0].item() < -OBJECT_VELOCITY_MIN_DISPLACEMENT  # - x because initial velocity is in -x
        ), f"Object did not move with given velocity: displacement in x was {displacement[0].item()}"

    except Exception as e:
        print(f"Error: {e}")
        import traceback

        traceback.print_exc()
        return False

    finally:
        env.close()

    return True


def _test_pose_writes_skip_kinematic_velocities(simulation_app, backend, path_expression, copy_mode, expected_ids):
    """Partial pose resets retain articulation/dynamic velocity writes and skip kinematic instances."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from isaaclab.assets import BaseArticulation, BaseRigidObject, RigidObjectCfg
    from isaaclab.cloner import make_clone_plan
    from isaaclab.managers import SceneEntityCfg
    from pxr import Usd, UsdGeom, UsdPhysics

    from isaaclab_arena.relations.runtime.placement_poses import write_scene_poses_to_sim
    from isaaclab_arena.terms.events import set_object_pose, write_root_velocity_to_sim
    from isaaclab_arena.utils.pose import Pose

    stage = Usd.Stage.CreateInMemory()
    env_prim_paths = [f"/World/envs/env_{index}" for index in range(4)]
    env_regex_ns = "/World/envs/env_[^/]+"
    source_env_ids = {"prop": (0, 2), "fixed": (0,)}
    for name, source_ids in source_env_ids.items():
        for env_id, env_path in enumerate(env_prim_paths):
            if env_id not in source_ids and (copy_mode == "native" or (copy_mode == "mixed" and env_id != 3)):
                continue
            # Copies of the prop override the dynamic source in env_0 and the kinematic source in env_2.
            body_prim = UsdGeom.Xform.Define(stage, f"{env_path}/{name}/Body").GetPrim()
            body = UsdPhysics.RigidBodyAPI.Apply(body_prim)
            body.CreateRigidBodyEnabledAttr(not (env_id == 1 and copy_mode == "disabled"))
            body.CreateKinematicEnabledAttr(
                name == "fixed" or env_id == 2 or (env_id == 1 and copy_mode == "kinematic")
            )

    assets = {}
    for name in ("prop", "fixed"):
        asset = MagicMock(spec=BaseRigidObject)
        asset.cfg = RigidObjectCfg(prim_path=f"{path_expression}/{name}")
        asset.__backend_name__ = backend
        paths = [f"{path}/{name}/Body" for path in env_prim_paths]
        if backend == "ovphysx":
            asset.root_view = SimpleNamespace(prim_paths=paths)
        else:
            asset.root_view = SimpleNamespace(
                articulation_ids=wp.array([3, 2, 1, 0], dtype=wp.int32, device="cpu"),
                model=SimpleNamespace(articulation_label=paths[::-1]),
            )
        assets[name] = asset
    assets["robot"] = MagicMock(spec=BaseArticulation)
    scene = MagicMock()
    scene.stage = stage
    scene.rigid_objects = {name: assets[name] for name in ("prop", "fixed")}
    scene.env_regex_ns = env_regex_ns
    scene.cfg = SimpleNamespace(prop=assets["prop"].cfg, fixed=assets["fixed"].cfg)
    scene.num_envs = len(env_prim_paths)
    scene.clone_plan = make_clone_plan(
        [scene.cfg.prop, scene.cfg.prop.copy(), scene.cfg.fixed], [[0, 2], [1, 2]], num_worlds=scene.num_envs
    )
    scene.env_origins = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]])
    scene.__getitem__.side_effect = assets.__getitem__
    env = SimpleNamespace(scene=scene, device="cpu")
    env_ids = torch.tensor([3, 1])
    pose = Pose(position_xyz=(0.2, 0.3, 0.4), rotation_xyzw=(0.0, 0.0, 0.0, 1.0))
    pose_rows = pose.to_tensor(device="cpu").repeat(len(env_ids), 1)
    expected_pose = pose_rows.clone()
    expected_pose[:, :3] += scene.env_origins[env_ids]

    for pose_writer in ("placement", "reset"):
        for asset in assets.values():
            asset.reset_mock()
        if pose_writer == "placement":
            write_scene_poses_to_sim(env, env_ids, {name: pose_rows for name in assets})
        else:
            for name in assets:
                set_object_pose(env, env_ids, SceneEntityCfg(name), pose)

        for asset in assets.values():
            asset.write_root_pose_to_sim.assert_called_once()
            pose_call = asset.write_root_pose_to_sim.call_args
            torch.testing.assert_close(pose_call.args[0], expected_pose)
            torch.testing.assert_close(pose_call.kwargs["env_ids"], env_ids)
        assets["fixed"].write_root_velocity_to_sim.assert_not_called()
        assets["prop"].write_root_velocity_to_sim.assert_called_once()
        prop_call = assets["prop"].write_root_velocity_to_sim.call_args
        torch.testing.assert_close(prop_call.kwargs["env_ids"], torch.tensor(expected_ids))
        torch.testing.assert_close(prop_call.args[0], torch.zeros(len(expected_ids), 6))
        assets["robot"].write_root_velocity_to_sim.assert_called_once()
        robot_call = assets["robot"].write_root_velocity_to_sim.call_args
        torch.testing.assert_close(robot_call.kwargs["env_ids"], env_ids)
        torch.testing.assert_close(robot_call.args[0], torch.zeros(2, 6))

    # Explicit initial velocities still reach selected dynamic instances unchanged.
    velocities = torch.arange(12, dtype=torch.float32).reshape(2, 6)
    assets["prop"].reset_mock()
    write_root_velocity_to_sim(env, assets["prop"], velocities, env_ids)
    velocity_call = assets["prop"].write_root_velocity_to_sim.call_args
    torch.testing.assert_close(velocity_call.kwargs["env_ids"], torch.tensor(expected_ids))
    torch.testing.assert_close(velocity_call.args[0], velocities[[env_ids.tolist().index(i) for i in expected_ids]])
    return True


@pytest.mark.parametrize(
    ("backend", "path_expression"), [("ovphysx", "/World/envs/env_[^/]+"), ("newton", "/World/envs/env_.*")]
)
@pytest.mark.parametrize(
    ("copy_mode", "expected_ids"),
    [("native", [1]), ("mixed", [3, 1]), ("kinematic", [3]), ("disabled", [3])],
)
def test_pose_writes_skip_kinematic_velocities(backend, path_expression, copy_mode, expected_ids):
    assert run_function_with_persistent_simulation_app(
        _test_pose_writes_skip_kinematic_velocities,
        backend=backend,
        path_expression=path_expression,
        copy_mode=copy_mode,
        expected_ids=expected_ids,
    )


def _test_shared_rigid_body_velocity(simulation_app):
    from types import SimpleNamespace

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab_ov.physics import OvPhysxCfg

    from isaaclab_arena.terms.events import write_root_velocity_to_sim

    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=2.0)
    scene_cfg.cube = RigidObjectCfg(
        prim_path="/World/SharedCube",
        spawn=sim_utils.CuboidCfg(size=(0.1, 0.1, 0.1), rigid_props=sim_utils.UsdPhysicsRigidBodyCfg()),
    )
    with sim_utils.build_simulation_context(sim_cfg=sim_utils.SimulationCfg(physics=OvPhysxCfg())) as sim:
        scene = InteractiveScene(scene_cfg)
        sim.reset()
        cube = scene["cube"]
        velocity = torch.tensor([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0]], device=sim.device)
        write_root_velocity_to_sim(SimpleNamespace(scene=scene), cube, velocity, torch.tensor([0], device=sim.device))
        torch.testing.assert_close(cube.data.root_vel_w.torch, velocity)
    return True


def test_shared_rigid_body_velocity():
    assert run_function_with_persistent_simulation_app(_test_shared_rigid_body_velocity)


def _test_articulation_reset_restores_initial_joint_positions(simulation_app):
    """Check that resets restore configured joints whether or not the articulation owns its root reset."""
    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.cli.isaaclab_arena_cli import arena_env_builder_cfg_from_argparse, get_isaaclab_arena_cli_parser
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.utils.pose import Pose, PosePerEnv, PoseRange

    microwave_type = AssetRegistry().get_asset_by_name("microwave")
    # Each kind of initial pose selects its own root reset; without one, no event resets the root.
    fixed_pose_microwave = microwave_type(name="fixed_pose_microwave", initial_pose=Pose(position_xyz=(1.0, 0.0, 0.0)))
    per_env_pose_microwave = microwave_type(name="per_env_pose_microwave")
    per_env_pose_microwave.set_initial_pose(PosePerEnv(poses=[Pose(position_xyz=(2.0, 0.0, 0.0))] * 2))
    pose_range_microwave = microwave_type(name="pose_range_microwave")
    pose_range_microwave.set_initial_pose(PoseRange(position_xyz_min=(3.0, 0.0, 0.0), position_xyz_max=(3.0, 0.5, 0.0)))
    unposed_microwave = microwave_type(name="unposed_microwave")
    microwaves = (fixed_pose_microwave, per_env_pose_microwave, pose_range_microwave, unposed_microwave)
    for microwave in microwaves:
        microwave.object_cfg.init_state.joint_pos = {"microjoint": INITIAL_DOOR_ANGLE}
    # Bounds on each reset root's position in its environment frame E.
    t_E_O_bounds_per_microwave = {
        fixed_pose_microwave.name: ((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        per_env_pose_microwave.name: ((2.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
        pose_range_microwave.name: ((3.0, 0.0, 0.0), (3.0, 0.5, 0.0)),
    }

    args_cli = get_isaaclab_arena_cli_parser().parse_args(["--num_envs", "2"])
    isaaclab_arena_environment = IsaacLabArenaEnvironment(
        name="articulation_joint_reset", scene=Scene(assets=list(microwaves))
    )
    env = ArenaEnvBuilder(isaaclab_arena_environment, arena_env_builder_cfg_from_argparse(args_cli)).make_registered()
    try:
        world = env.unwrapped.arena_world
        t_W_E = env.unwrapped.scene.env_origins

        def assert_reset_state():
            for microwave in microwaves:
                door_angle = world.get_joint_position(microwave.name, "microjoint")
                torch.testing.assert_close(door_angle, torch.full_like(door_angle, INITIAL_DOOR_ANGLE))
            for name, (t_E_O_min, t_E_O_max) in t_E_O_bounds_per_microwave.items():
                t_E_O = world.get_pose_w(name)[:, :3] - t_W_E
                assert torch.all(t_E_O >= torch.tensor(t_E_O_min, device=t_E_O.device) - PLACEMENT_EPS) and torch.all(
                    t_E_O <= torch.tensor(t_E_O_max, device=t_E_O.device) + PLACEMENT_EPS
                ), f"{name} root is at {t_E_O.tolist()}, outside {t_E_O_min} to {t_E_O_max}."

        env.reset()
        assert_reset_state()
        # Close every door and lift every root, so the next reset must write both back.
        for microwave in microwaves:
            articulation = env.unwrapped.scene[microwave.name]
            articulation.write_joint_position_to_sim_index(position=torch.zeros_like(articulation.data.joint_pos.torch))
            T_W_O = articulation.data.root_pose_w.torch.clone()
            T_W_O[:, 2] += 1.0
            articulation.write_root_pose_to_sim_index(root_pose=T_W_O)

        env.reset()
        assert_reset_state()
    finally:
        env.close()
    return True


def test_articulation_reset_restores_initial_joint_positions():
    assert run_function_with_persistent_simulation_app(
        _test_articulation_reset_restores_initial_joint_positions,
        headless=HEADLESS,
    )


def test_set_object_post_per_env_event():
    result = run_function_with_persistent_simulation_app(
        _test_set_object_pose_per_env_event,
        headless=HEADLESS,
    )
    assert result, f"Test {test_set_object_post_per_env_event.__name__} failed"


def test_object_moves_with_initial_velocity():
    result = run_function_with_persistent_simulation_app(
        _test_object_moves_with_initial_velocity,
        headless=HEADLESS,
    )
    assert result, f"Test {test_object_moves_with_initial_velocity.__name__} failed"


if __name__ == "__main__":
    test_set_object_post_per_env_event()
    test_object_moves_with_initial_velocity()
