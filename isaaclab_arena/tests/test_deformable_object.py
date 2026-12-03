# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Configuration and backend smoke tests for deformables."""

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app
from isaaclab_arena.utils.physics_backend import PhysicsBackend


def _make_soft_cube(physics_backend: PhysicsBackend, initial_pose=None):
    import isaaclab.sim as sim_utils
    from isaaclab_newton.sim.schemas import NewtonDeformableBodyPropertiesCfg
    from isaaclab_newton.sim.spawners.materials import NewtonDeformableBodyMaterialCfg
    from isaaclab_physx.sim.schemas import PhysxCollisionCfg, PhysxDeformableBodyPropertiesCfg
    from isaaclab_physx.sim.spawners.materials import PhysxDeformableBodyMaterialCfg

    from isaaclab_arena.assets.deformable_object import DeformableObject

    if physics_backend is PhysicsBackend.PHYSX:
        deformable_props = PhysxDeformableBodyPropertiesCfg()
        collision_props = [PhysxCollisionCfg(rest_offset=0.0025, contact_offset=0.01)]
        physics_material = PhysxDeformableBodyMaterialCfg()
    else:
        deformable_props = NewtonDeformableBodyPropertiesCfg()
        collision_props = None
        physics_material = NewtonDeformableBodyMaterialCfg()
    return DeformableObject(
        name="soft_cube",
        spawner_cfg=sim_utils.MeshCuboidCfg(
            size=(0.1, 0.1, 0.1),
            deformable_props=deformable_props,
            collision_props=collision_props,
            physics_material=physics_material,
        ),
        initial_pose=initial_pose,
    )


def _test_backend_specific_deformable_config(simulation_app) -> bool:
    from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
    from isaaclab_physx.sim.schemas import PhysxDeformableBodyPropertiesCfg
    from isaaclab_physx.sim.spawners.materials import PhysxDeformableBodyMaterialCfg

    from isaaclab_arena.assets.deformable_object import DeformableObject
    from isaaclab_arena.utils.pose import Pose, PoseRange

    pose = Pose(position_xyz=(0.1, -0.2, 0.3), rotation_xyzw=(0.0, 0.0, 0.0, 1.0))
    soft_cube = _make_soft_cube(PhysicsBackend.PHYSX, initial_pose=pose)
    _, physx_cfg = soft_cube.get_object_cfg()

    assert isinstance(physx_cfg.spawn.deformable_props, PhysxDeformableBodyPropertiesCfg)
    assert isinstance(physx_cfg.spawn.physics_material, PhysxDeformableBodyMaterialCfg)
    assert physx_cfg.init_state.pos == pose.position_xyz
    assert physx_cfg.init_state.rot == pose.rotation_xyzw

    with pytest.raises(AssertionError, match="backend-specific deformable_props"):
        DeformableObject(
            name="authored_soft_body",
            spawner_cfg=UsdFileCfg(usd_path="/tmp/authored_soft_body.usd"),
        )

    updated_pose = Pose(position_xyz=(0.4, 0.0, 0.5))
    soft_cube.set_initial_pose(updated_pose)
    assert physx_cfg.init_state.pos == updated_pose.position_xyz
    with pytest.raises(AssertionError, match="fixed Pose or PosePerEnv"):
        soft_cube.set_initial_pose(PoseRange())
    return True


def _test_deformable_validates_simulation_cfg(simulation_app) -> bool:
    from isaaclab.sim import SimulationCfg
    from isaaclab_contrib.coupling import CouplerEntryCfg, CouplerProxyCfg
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, VBDSolverCfg
    from isaaclab_physx.physics import PhysxCfg

    from isaaclab_arena.scene.scene import Scene

    physx_scene = Scene(assets=[_make_soft_cube(PhysicsBackend.PHYSX)])
    physx_scene.validate_simulation_cfg(SimulationCfg(physics=PhysxCfg()))

    newton_scene = Scene(assets=[_make_soft_cube(PhysicsBackend.NEWTON)])
    newton_scene.validate_simulation_cfg(SimulationCfg(physics=NewtonCfg(solver_cfg=VBDSolverCfg())))
    coupled_solver_cfg = CouplerProxyCfg(
        entries=[CouplerEntryCfg(name="soft", solver_cfg=VBDSolverCfg(), all_particles=True)]
    )
    newton_scene.validate_simulation_cfg(SimulationCfg(physics=NewtonCfg(solver_cfg=coupled_solver_cfg)))

    with pytest.raises(AssertionError, match="requires a Newton VBD solver.*MJWarpSolverCfg"):
        newton_scene.validate_simulation_cfg(SimulationCfg(physics=NewtonCfg(solver_cfg=MJWarpSolverCfg())))

    with pytest.raises(AssertionError, match="requires a Newton VBD solver.*CouplerProxyCfg"):
        unassigned_vbd_cfg = CouplerProxyCfg(entries=[CouplerEntryCfg(name="soft", solver_cfg=VBDSolverCfg())])
        newton_scene.validate_simulation_cfg(SimulationCfg(physics=NewtonCfg(solver_cfg=unassigned_vbd_cfg)))

    for scene, wrong_backend_cfg in (
        (physx_scene, SimulationCfg(physics=NewtonCfg(solver_cfg=VBDSolverCfg()))),
        (newton_scene, SimulationCfg(physics=PhysxCfg())),
    ):
        with pytest.raises(AssertionError, match="configured for.*not the selected backend"):
            scene.validate_simulation_cfg(wrong_backend_cfg)
    return True


def _test_deformable_nodal_reset_terms(simulation_app) -> bool:
    import torch
    from types import SimpleNamespace

    from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
    from isaaclab.utils import math as math_utils

    from isaaclab_arena.terms.events import set_deformable_object_pose, set_deformable_object_pose_per_env
    from isaaclab_arena.utils.pose import Pose
    from isaaclab_arena.utils.velocity import Velocity

    class FakeAsset:
        def __init__(self, usd_backed: bool = False):
            default_state = torch.zeros((2, 2, 6))
            default_state[0, :, :3] = torch.tensor([[-0.05, 0.0, 0.5], [0.05, 0.0, 0.5]])
            default_state[1, :, :3] = torch.tensor([[9.95, 0.0, 0.5], [10.05, 0.0, 0.5]])
            self.data = SimpleNamespace(default_nodal_state_w=SimpleNamespace(torch=default_state))
            spawn = UsdFileCfg(usd_path="/tmp/fake.usd") if usd_backed else SimpleNamespace()
            self.cfg = SimpleNamespace(
                init_state=SimpleNamespace(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0)),
                spawn=spawn,
            )
            self.written_state = default_state.clone()
            self.reset_env_ids = None

        def write_nodal_state_to_sim_index(self, nodal_state, env_ids):
            self.written_state[env_ids] = nodal_state

        def transform_nodal_pos(self, nodal_pos, pos, quat):
            mean_nodal_pos = nodal_pos.mean(dim=1, keepdim=True)
            return math_utils.transform_points(nodal_pos - mean_nodal_pos, pos, quat) + mean_nodal_pos

        def reset(self, env_ids):
            self.reset_env_ids = env_ids.clone()

    class FakeScene(dict):
        def __init__(self, asset):
            super().__init__(soft_cube=asset)
            self.env_origins = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])

    asset = FakeAsset()
    env = SimpleNamespace(scene=FakeScene(asset), device=torch.device("cpu"))
    asset_cfg = SimpleNamespace(name="soft_cube")
    env_ids = torch.tensor([0, 1])

    fixed_pose = Pose(position_xyz=(1.0, 2.0, 3.0))
    set_deformable_object_pose(
        env,
        env_ids,
        asset_cfg,
        fixed_pose,
        Velocity(linear_xyz=(0.1, 0.2, 0.3)),
    )
    torch.testing.assert_close(
        asset.written_state[..., :3].mean(dim=1),
        torch.tensor([[1.0, 2.0, 3.0], [11.0, 2.0, 3.0]]),
    )
    torch.testing.assert_close(asset.written_state[..., 3:], torch.tensor([0.1, 0.2, 0.3]).expand(2, 2, 3))

    poses = [Pose(position_xyz=(0.0, 1.0, 2.0)), Pose(position_xyz=(3.0, 4.0, 5.0))]
    set_deformable_object_pose_per_env(env, env_ids, asset_cfg, poses)
    torch.testing.assert_close(
        asset.written_state[..., :3].mean(dim=1),
        torch.tensor([[0.0, 1.0, 2.0], [13.0, 4.0, 5.0]]),
    )
    torch.testing.assert_close(asset.written_state[..., 3:], torch.zeros((2, 2, 3)))
    torch.testing.assert_close(asset.reset_env_ids, env_ids)

    usd_asset = FakeAsset(usd_backed=True)
    usd_env = SimpleNamespace(scene=FakeScene(usd_asset), device=torch.device("cpu"))
    set_deformable_object_pose(usd_env, env_ids, asset_cfg, fixed_pose)
    torch.testing.assert_close(
        usd_asset.written_state[..., :3].mean(dim=1),
        torch.tensor([[1.0, 2.0, 3.5], [11.0, 2.0, 3.5]]),
    )
    return True


def _test_deformable_reset_and_initial_pose(simulation_app) -> bool:
    import torch
    from unittest.mock import Mock

    from isaaclab.assets import DeformableObjectCfg

    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.offline_placement.pool_validation import validate_pool_layouts
    from isaaclab_arena.relations.physics_settle_params import PhysicsSettleParams
    from isaaclab_arena.relations.placement_result import PlacementResult
    from isaaclab_arena.relations.pooled_object_placer import PooledObjectPlacer
    from isaaclab_arena.relations.validation.types import PlacementCheck, PlacementValidationResults
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.utils.pose import Pose, PosePerEnv

    poses = PosePerEnv(
        poses=[
            Pose(position_xyz=(0.0, 0.0, 0.5), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)),
            Pose(position_xyz=(0.2, 0.0, 0.6), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)),
        ]
    )
    physics_backend = PhysicsBackend.PHYSX
    soft_cube = AssetRegistry().get_asset_by_name("deformable_cube_physx")(name="soft_cube")
    soft_cube.set_initial_pose(poses)
    arena_env = IsaacLabArenaEnvironment(
        name=f"{physics_backend}_deformable_reset_and_initial_pose",
        scene=Scene(assets=[soft_cube]),
    )
    builder = ArenaEnvBuilder(
        arena_env,
        ArenaEnvBuilderCfg(num_envs=2, presets=physics_backend, solve_relations=False),
    )
    env_cfg, env_kwargs = builder.build_env_cfg()
    assert isinstance(env_cfg.scene.soft_cube, DeformableObjectCfg)
    env = builder.make_registered(env_cfg, env_kwargs)
    env.reset()

    try:
        deformable_asset = env.unwrapped.scene[soft_cube.name]
        initial_nodal_state = deformable_asset.data.nodal_state_w.torch.clone()
        assert torch.isfinite(initial_nodal_state).all()
        expected = torch.tensor([pose.position_xyz for pose in poses.poses], device=env.unwrapped.device)
        aggregate_positions = deformable_asset.data.root_pos_w.torch - env.unwrapped.scene.env_origins
        torch.testing.assert_close(aggregate_positions, expected, atol=2.0e-3, rtol=0.0)

        displaced = initial_nodal_state.clone()
        displaced[..., 0] += 0.25
        displaced[..., 1] += torch.linspace(
            0.0,
            0.05,
            displaced.shape[1],
            device=displaced.device,
        )
        displaced[..., 3:] = 0.5
        deformable_asset.write_nodal_state_to_sim_index(displaced)
        env.reset()
        restored_nodal_state = deformable_asset.data.nodal_state_w.torch.clone()
        torch.testing.assert_close(restored_nodal_state, initial_nodal_state)

        # Pool validation supports nodal bodies without requiring a rigid root pose.
        pool = Mock(spec=PooledObjectPlacer)
        pool.objects = [soft_cube]
        pool.layouts_per_env.return_value = [
            [PlacementResult(PlacementValidationResults(), {soft_cube: pose.position_xyz}, 0.0, 1)]
            for pose in poses.poses
        ]
        results = validate_pool_layouts(env, pool, PhysicsSettleParams(num_steps=5))
        assert len(results) == 2
        assert all(not checks.validation_results[PlacementCheck.PHYSICS_SETTLED] for _, _, checks in results)
    finally:
        env.close()
    return True


def _test_deformable_placement_is_not_immediate_task_success(simulation_app) -> bool:
    import torch

    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.tasks.pick_and_place_task import PickAndPlaceTask
    from isaaclab_arena.utils.pose import Pose

    soft_cube = AssetRegistry().get_asset_by_name("deformable_cube_physx")(name="soft_cube")
    soft_cube.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.05)))
    table = AssetRegistry().get_asset_by_name("procedural_table")(
        name="destination",
        initial_pose=Pose(position_xyz=(0.0, 0.0, 0.0)),
    )
    task = PickAndPlaceTask(
        pick_up_object=soft_cube,
        destination_location=table,
        background_scene=table,
    )
    arena_env = IsaacLabArenaEnvironment(
        name="deformable_pick_and_place_success",
        scene=Scene(assets=[soft_cube, table]),
        task=task,
    )
    builder = ArenaEnvBuilder(
        arena_env,
        ArenaEnvBuilderCfg(num_envs=1, presets="physx", solve_relations=False),
    )
    env_cfg, env_kwargs = builder.build_env_cfg()
    env = builder.make_registered(env_cfg, env_kwargs)

    try:
        env.reset()
        success_objective = task.get_termination_cfg().success[0]
        placement_requirement = success_objective.predicate_sequence[-1]
        placement_predicate = placement_requirement.predicate
        placed = placement_predicate(env.unwrapped)
        torch.testing.assert_close(placed, torch.ones(1, dtype=torch.bool, device=env.unwrapped.device))

        # Starting on the destination must not skip the required lift.
        env.unwrapped.termination_manager.compute()
        success = env.unwrapped.termination_manager.get_term("success")
        torch.testing.assert_close(success, torch.zeros(1, dtype=torch.bool, device=env.unwrapped.device))
    finally:
        env.close()
    return True


def _test_droid_deformable_environment(simulation_app, physics_backend: str) -> bool:
    """Spawn the requested backend and complete pick-and-place after teleporting the object."""
    import math
    import sys
    import torch

    from isaaclab_newton.physics import NewtonCfg
    from isaaclab_newton.sim.schemas import NewtonDeformableBodyPropertiesCfg
    from isaaclab_physx.physics import PhysxCfg
    from isaaclab_physx.sim.schemas import PhysxDeformableBodyPropertiesCfg

    from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
    from isaaclab_arena_environments.cli import get_arena_builder_from_cli, get_isaaclab_arena_environments_cli_parser

    cli_args = [
        "--num_envs",
        "4",
        "--presets",
        physics_backend,
        "droid_deformable_pick_and_place",
        "--pick_object",
        f"deformable_cube_{physics_backend}",
        "--embodiment",
        "droid_differential_ik",
        "--teleop_device",
        "keyboard",
    ]
    original_argv = sys.argv
    try:
        sys.argv = ["test_deformable_object.py", *cli_args]
        parser = get_isaaclab_arena_environments_cli_parser(get_isaaclab_arena_cli_parser())
    finally:
        sys.argv = original_argv
    args = parser.parse_args(cli_args)
    builder = get_arena_builder_from_cli(args)
    assert builder.arena_env.task.get_task_description() == "Pick up the deformable cube and place it on the plate."
    env_cfg, env_kwargs = builder.build_env_cfg()
    assert env_cfg.teleop_devices is not None
    assert "keyboard" in env_cfg.teleop_devices.devices
    if physics_backend == "newton":
        assert isinstance(env_cfg.sim.physics, NewtonCfg)
        expected_deformable_props_type = NewtonDeformableBodyPropertiesCfg
    else:
        assert isinstance(env_cfg.sim.physics, PhysxCfg)
        expected_deformable_props_type = PhysxDeformableBodyPropertiesCfg

    env = builder.make_registered(env_cfg, env_kwargs)
    try:
        env.reset()
        actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        deformable = env.unwrapped.scene.deformable_objects["pick_object"]
        assert isinstance(deformable.cfg.spawn.deformable_props, expected_deformable_props_type)
        # Teleportation excites elastic motion, which can take more than two seconds to decay.
        # Keep the production speed threshold and exit each settling phase as soon as it completes.
        settling_steps = math.ceil(5.0 / env.unwrapped.step_dt)

        def motion_diagnostics() -> dict[str, list[float]]:
            nodal_velocity_W = deformable.data.nodal_vel_w.torch
            mean_velocity_W = env.unwrapped.arena_world.get_mean_linear_velocity_w("pick_object")
            mean_speed = torch.linalg.vector_norm(mean_velocity_W, dim=-1)
            nodal_speed = torch.linalg.vector_norm(nodal_velocity_W, dim=-1)
            return {
                "mean_speed_m_s": mean_speed.tolist(),
                "nodal_p90_speed_m_s": torch.quantile(nodal_speed, 0.9, dim=1).tolist(),
            }

        rest_state = deformable.data.nodal_state_w.torch.clone()
        rest_state[..., 3:] = 0.0
        deformable.write_nodal_state_to_sim_index(rest_state)
        rest_targets = torch.zeros((*rest_state.shape[:-1], 4), device=env.unwrapped.device)
        rest_targets[..., :3] = rest_state[..., :3]
        rest_targets[..., 3] = 1.0
        deformable.write_nodal_kinematic_target_to_sim_index(rest_targets)

        def step_until_predicates_complete(required_count: int, max_steps: int, phase: str) -> None:
            for _ in range(max_steps):
                _, _, terminated, truncated, extras = env.step(actions)
                assert not terminated.any() and not truncated.any(), f"{phase} should not end the task."
                events = extras["progress_tracking"]["events"]
                if all(len(env_events) >= required_count for env_events in events):
                    return
            raise AssertionError(
                f"{phase} did not complete predicate {required_count} within {max_steps} steps. "
                f"Progress counts: {[len(env_events) for env_events in events]}; {motion_diagnostics()}"
            )

        step_until_predicates_complete(
            required_count=1, max_steps=settling_steps, phase="Recording the initial rest pose"
        )

        lifted_state = deformable.data.nodal_state_w.torch.clone()
        lifted_state[..., 2] += 0.1
        lifted_state[..., 3:] = 0.0
        deformable.write_nodal_state_to_sim_index(lifted_state)
        lifted_targets = torch.zeros((*lifted_state.shape[:-1], 4), device=env.unwrapped.device)
        lifted_targets[..., :3] = lifted_state[..., :3]
        lifted_targets[..., 3] = 1.0
        deformable.write_nodal_kinematic_target_to_sim_index(lifted_targets)
        step_until_predicates_complete(required_count=2, max_steps=5, phase="Lifting")

        destination_bounds = env.unwrapped.arena_world.get_aabb_w("plate")
        placed_state = deformable.data.nodal_state_w.torch.clone()
        node_positions = placed_state[..., :3]
        destination_center = destination_bounds.center
        translation = torch.zeros((env.unwrapped.num_envs, 3), device=env.unwrapped.device)
        translation[:, :2] = destination_center[:, :2] - node_positions.mean(dim=1)[:, :2]
        translation[:, 2] = destination_bounds.max_point[:, 2] - node_positions.amin(dim=1)[:, 2]
        placed_state[..., :3] += translation[:, None, :]
        placed_state[..., 3:] = 0.0
        deformable.write_nodal_state_to_sim_index(placed_state)
        kinematic_targets = torch.zeros((*placed_state.shape[:-1], 4), device=env.unwrapped.device)
        kinematic_targets[..., :3] = placed_state[..., :3]
        kinematic_targets[..., 3] = 1.0
        deformable.write_nodal_kinematic_target_to_sim_index(kinematic_targets)

        completed = torch.zeros(env.unwrapped.num_envs, dtype=torch.bool, device=env.unwrapped.device)
        for _ in range(builder.arena_env.task.placement_consecutive_steps + settling_steps):
            _, _, terminated, truncated, extras = env.step(actions)
            assert not truncated.any(), "The task timed out before the placement could register."
            progress_states = extras["progress_tracking"]["states"]
            for env_id in terminated.nonzero(as_tuple=False).flatten().tolist():
                assert progress_states[env_id].all_complete
            completed |= terminated
            if completed.all():
                break
        assert completed.all(), (
            "Teleporting the lifted deformable objects onto the plate did not terminate every environment: "
            f"{completed.tolist()}; {motion_diagnostics()}"
        )
    finally:
        env.close()
    return True


def _test_exported_deformable_collision_properties(simulation_app, physics_backend: str, output) -> bool:
    import numpy as np
    from unittest.mock import patch

    import isaaclab.sim as sim_utils
    from isaaclab_newton.physics import NewtonCfg, VBDSolverCfg
    from isaaclab_physx.physics import PhysxCfg
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

    from isaaclab_arena.assets.preprocessing.export_deformable_mesh import export_deformable_mesh
    from isaaclab_arena.assets.registries import AssetRegistry

    asset_name = f"deformable_cube_{physics_backend}"
    original = AssetRegistry().get_asset_by_name(asset_name)().spawner_cfg
    export_deformable_mesh(asset_name, output)
    saved_stage = Usd.Stage.Open(str(output))
    saved_tet = UsdGeom.TetMesh(saved_stage.GetPrimAtPath("/Deformable/simulation"))
    assert saved_tet.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
    assert not saved_tet.GetPrim().HasAPI(PhysxSchema.PhysxCollisionAPI)
    assert not saved_tet.GetPrim().HasAPI("NewtonCollisionAPI")
    expected_points_M = np.array(saved_tet.GetPointsAttr().Get())
    expected_indices = np.array(saved_tet.GetTetVertexIndicesAttr().Get())

    cfg = sim_utils.UsdFileCfg(
        usd_path=str(output),
        deformable_props=original.deformable_props,
        collision_props=original.collision_props,
        visual_material=original.visual_material,
        physics_material=original.physics_material,
    )
    physics = NewtonCfg(solver_cfg=VBDSolverCfg()) if physics_backend == "newton" else PhysxCfg()
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device="cpu", physics=physics))
    try:
        with patch("pytetwild.tetrahedralize", side_effect=AssertionError("Exported mesh was regenerated")):
            root = cfg.func("/Reloaded", cfg)
        tet = UsdGeom.TetMesh(root.GetStage().GetPrimAtPath("/Reloaded/simulation"))
        assert tet.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
        assert not root.HasAPI(UsdPhysics.CollisionAPI)
        np.testing.assert_array_equal(tet.GetPointsAttr().Get(), expected_points_M)
        np.testing.assert_array_equal(tet.GetTetVertexIndicesAttr().Get(), expected_indices)
        if physics_backend == "physx":
            collision = PhysxSchema.PhysxCollisionAPI(tet.GetPrim())
            assert collision
            assert collision.GetRestOffsetAttr().Get() == pytest.approx(0.0)
            assert collision.GetContactOffsetAttr().Get() == pytest.approx(0.0025)
        else:
            assert not tet.GetPrim().HasAPI(PhysxSchema.PhysxCollisionAPI)
    finally:
        sim.clear_instance()
    return True


@pytest.mark.parametrize(
    "physics_backend",
    ["physx", pytest.param("newton", marks=pytest.mark.with_newton)],
)
def test_exported_deformable_collision_properties(tmp_path, physics_backend):
    assert run_function_with_persistent_simulation_app(
        _test_exported_deformable_collision_properties,
        physics_backend=physics_backend,
        output=tmp_path / f"{physics_backend}.usda",
    )


@pytest.mark.with_subprocess
@pytest.mark.parametrize(
    "failure, expected_error",
    [
        ("existing_output", "Refusing to overwrite an existing topology"),
        ("wrong_asset", "is not a deformable asset"),
        ("export_failure", "FileExistsError"),
    ],
)
def test_export_deformable_mesh_cli_errors(tmp_path, failure, expected_error):
    import subprocess
    from pathlib import Path

    from isaaclab_arena.tests.utils.constants import TestConstants

    output = tmp_path / "cube.usda"
    asset_name = "deformable_cube_physx"
    if failure == "existing_output":
        output.write_text("existing bake")
    elif failure == "wrong_asset":
        asset_name = "banana_ycb_robolab"
    else:
        parent = tmp_path / "not_a_directory"
        parent.write_text("existing file")
        output = parent / "cube.usda"
    script = Path(TestConstants.repo_root) / "isaaclab_arena/assets/preprocessing/export_deformable_mesh.py"
    result = subprocess.run(
        [TestConstants.python_path, str(script), "--asset", asset_name, "--output", str(output)],
        capture_output=True,
        text=True,
        timeout=180,
        start_new_session=True,
    )
    message = result.stdout + result.stderr
    assert result.returncode == 1, message
    assert "Traceback" in message and expected_error in message, message
    if failure == "existing_output":
        assert output.read_text() == "existing bake"
    else:
        assert not output.exists()


def test_backend_specific_deformable_config():
    assert run_function_with_persistent_simulation_app(_test_backend_specific_deformable_config)


def test_deformable_validates_simulation_cfg():
    assert run_function_with_persistent_simulation_app(_test_deformable_validates_simulation_cfg)


def test_deformable_nodal_reset_terms():
    assert run_function_with_persistent_simulation_app(_test_deformable_nodal_reset_terms)


def test_deformable_reset_and_initial_pose():
    assert run_function_with_persistent_simulation_app(_test_deformable_reset_and_initial_pose)


def test_deformable_placement_is_not_immediate_task_success():
    assert run_function_with_persistent_simulation_app(_test_deformable_placement_is_not_immediate_task_success)


@pytest.mark.parametrize(
    "physics_backend",
    [
        "physx",
        pytest.param("newton", marks=pytest.mark.with_newton),
    ],
)
def test_droid_deformable_environment(physics_backend):
    assert run_function_with_persistent_simulation_app(
        _test_droid_deformable_environment,
        physics_backend=physics_backend,
    )
