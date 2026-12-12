# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Verify ArenaWorld scene reads and derived local geometry."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _check_geometry_bounds_in_prim_frame(scene_access_module) -> None:
    """Check that runtime bounds remove pose but retain spawned scale."""
    import torch

    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    wrapper = UsdGeom.Xform.Define(stage, "/World/Wrapper")
    wrapper.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(100.0, -50.0, 3.0))
    wrapper.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble).Set(37.0)
    wrapper.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(2.0, 3.0, 4.0))

    reference = UsdGeom.Xform.Define(stage, "/World/Wrapper/Reference")
    cube = UsdGeom.Cube.Define(stage, "/World/Wrapper/Reference/Cube")
    cube.GetSizeAttr().Set(1.0)
    UsdGeom.Xformable(cube.GetPrim()).AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(1.0, 0.0, 0.0))

    ignored_cube = UsdGeom.Cube.Define(stage, "/World/Wrapper/Reference/IgnoredCube")
    ignored_cube.GetSizeAttr().Set(100.0)
    ignored_cube.GetPurposeAttr().Set(UsdGeom.Tokens.render)

    shelf = UsdGeom.Cube.Define(stage, "/World/Wrapper/Reference/ShelfCollider")
    shelf.GetSizeAttr().Set(1.0)
    shelf.AddScaleOp().Set(Gf.Vec3f(10.0, 1.0, 0.01))
    shelf.GetPurposeAttr().Set(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(shelf.GetPrim())

    geometry_bounds_P = scene_access_module._compute_geometry_bounds_in_prim_frame(reference.GetPrim())
    torch.testing.assert_close(geometry_bounds_P.min_point[0], torch.tensor([1.0, -1.5, -2.0]))
    torch.testing.assert_close(geometry_bounds_P.max_point[0], torch.tensor([3.0, 1.5, 2.0]))

    # Explicitly selecting a collider must yield its physical extent even when it is a guide.
    shelf_bounds = scene_access_module._compute_geometry_bounds_in_prim_frame(shelf.GetPrim())
    torch.testing.assert_close(shelf_bounds.min_point[0], torch.tensor([-10.0, -1.5, -0.02]))
    torch.testing.assert_close(shelf_bounds.max_point[0], torch.tensor([10.0, 1.5, 0.02]))

    # Build-time bounds select the same guide geometry. Rotation about z leaves the vertical extent unchanged.
    from isaaclab_arena.utils.usd.helpers import compute_world_aligned_bounding_box_relative_to_prim_origin

    shelf_build_time_bounds = compute_world_aligned_bounding_box_relative_to_prim_origin(stage, str(shelf.GetPath()))
    assert shelf_build_time_bounds.min_point[0, 2].item() == pytest.approx(-0.02)
    assert shelf_build_time_bounds.max_point[0, 2].item() == pytest.approx(0.02)


def _check_rigid_object_reads_and_local_aabb_cache(
    arena_world_module,
    scene_access_module,
    axis_aligned_bounding_box_type,
) -> None:
    """Check live rigid-object reads and one cached AABB per scene key."""
    import torch

    class RigidObjectDouble:
        def __init__(
            self,
            T_W_F: torch.Tensor,
            root_linear_velocity_w: torch.Tensor,
            root_angular_velocity_w: torch.Tensor,
        ):
            self.data = SimpleNamespace(
                root_pose_w=SimpleNamespace(torch=T_W_F),
                root_lin_vel_w=SimpleNamespace(torch=root_linear_velocity_w),
                root_ang_vel_w=SimpleNamespace(torch=root_angular_velocity_w),
            )

    class SceneDouble:
        def __init__(self):
            self.num_envs = 2
            self.device = "cpu"
            self.env_origins = torch.tensor([
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ])
            self.rigid_objects = {
                "object": RigidObjectDouble(
                    T_W_F=torch.tensor([
                        [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0],
                        [1.0, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0],
                    ]),
                    root_linear_velocity_w=torch.tensor([
                        [0.0, 0.0, 0.0],
                        [0.1, 0.2, 0.3],
                    ]),
                    root_angular_velocity_w=torch.tensor([
                        [0.0, 0.0, 0.0],
                        [0.4, 0.5, 0.6],
                    ]),
                ),
                "destination": RigidObjectDouble(
                    T_W_F=torch.tensor([
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    ]),
                    root_linear_velocity_w=torch.zeros((2, 3)),
                    root_angular_velocity_w=torch.zeros((2, 3)),
                ),
            }
            self.articulations = {}
            self.deformable_objects = {}
            self.extras = {}

    scene = SceneDouble()
    arena_world = arena_world_module.ArenaWorld(scene)
    geometry_build_calls: list[str] = []

    def compute_geometry_bounds(_scene, scene_key: str):
        geometry_build_calls.append(scene_key)
        if scene_key == "object":
            return axis_aligned_bounding_box_type(
                min_point=torch.tensor([-0.1, -0.1, -0.1]).expand(2, 3),
                max_point=torch.tensor([0.3, 0.1, 0.1]).expand(2, 3),
            )
        return axis_aligned_bounding_box_type(
            min_point=torch.tensor([-1.0, -0.5, 0.0]).expand(2, 3),
            max_point=torch.tensor([1.0, 0.5, 0.4]).expand(2, 3),
        )

    T_W_O_initial = scene.rigid_objects["object"].data.root_pose_w.torch.clone()
    T_E_O_initial = T_W_O_initial.clone()
    T_E_O_initial[:, :3] -= scene.env_origins
    initial_root_linear_velocity_w = scene.rigid_objects["object"].data.root_lin_vel_w.torch.clone()
    initial_root_angular_velocity_w = scene.rigid_objects["object"].data.root_ang_vel_w.torch.clone()
    torch.testing.assert_close(arena_world.get_pose_w("object"), T_W_O_initial)
    torch.testing.assert_close(arena_world.get_position_w("object"), T_W_O_initial[:, :3])
    torch.testing.assert_close(arena_world.get_pose_e("object"), T_E_O_initial)
    torch.testing.assert_close(arena_world.get_pose_w("object"), T_W_O_initial)
    torch.testing.assert_close(arena_world.get_root_linear_velocity_w("object"), initial_root_linear_velocity_w)
    torch.testing.assert_close(arena_world.get_root_angular_velocity_w("object"), initial_root_angular_velocity_w)
    torch.testing.assert_close(
        arena_world.get_mean_linear_velocity_w("object"),
        initial_root_linear_velocity_w,
    )

    T_W_O_moved = T_W_O_initial.clone()
    T_W_O_moved[:, 0] += 0.25
    changed_root_linear_velocity_w = initial_root_linear_velocity_w + 0.5
    changed_root_angular_velocity_w = initial_root_angular_velocity_w + 0.25
    scene.rigid_objects["object"].data.root_pose_w.torch = T_W_O_moved
    scene.rigid_objects["object"].data.root_lin_vel_w.torch = changed_root_linear_velocity_w
    scene.rigid_objects["object"].data.root_ang_vel_w.torch = changed_root_angular_velocity_w
    T_E_O_moved = T_W_O_moved.clone()
    T_E_O_moved[:, :3] -= scene.env_origins
    torch.testing.assert_close(arena_world.get_pose_w("object"), T_W_O_moved)
    torch.testing.assert_close(arena_world.get_position_w("object"), T_W_O_moved[:, :3])
    torch.testing.assert_close(arena_world.get_pose_e("object"), T_E_O_moved)
    torch.testing.assert_close(arena_world.get_pose_w("object"), T_W_O_moved)
    torch.testing.assert_close(arena_world.get_root_linear_velocity_w("object"), changed_root_linear_velocity_w)
    torch.testing.assert_close(arena_world.get_root_angular_velocity_w("object"), changed_root_angular_velocity_w)

    with patch.object(
        scene_access_module,
        "compute_spawned_geometry_bounds_in_local_frame",
        side_effect=compute_geometry_bounds,
    ):
        object_bounds_O = arena_world.get_aabb_in_local_frame("object")
        destination_bounds_D = arena_world.get_aabb_in_local_frame("destination")
        assert arena_world.get_aabb_in_local_frame("object") is object_bounds_O
        assert arena_world.get_aabb_in_local_frame("destination") is destination_bounds_D
        torch.testing.assert_close(
            arena_world.get_centroid_w("object"),
            T_W_O_moved[:, :3] + torch.tensor([0.1, 0.0, 0.0]),
        )

    assert object_bounds_O is not destination_bounds_D
    assert geometry_build_calls == ["object", "destination"]


def _check_articulation_root_state_reads(arena_world_module) -> None:
    """Check that articulation root poses and velocities are read live."""
    import torch

    T_W_F_initial = torch.tensor([
        [0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.4, 0.0, 0.0, 0.0, 1.0],
    ])
    root_linear_velocity_w_initial = torch.tensor([
        [0.0, 0.0, 0.0],
        [0.1, 0.2, 0.3],
    ])
    root_angular_velocity_w_initial = torch.tensor([
        [0.0, 0.0, 0.0],
        [0.4, 0.5, 0.6],
    ])
    articulation = SimpleNamespace(
        data=SimpleNamespace(
            root_pose_w=SimpleNamespace(torch=T_W_F_initial),
            root_lin_vel_w=SimpleNamespace(torch=root_linear_velocity_w_initial),
            root_ang_vel_w=SimpleNamespace(torch=root_angular_velocity_w_initial),
        )
    )
    scene = SimpleNamespace(
        num_envs=2,
        rigid_objects={},
        articulations={"cabinet": articulation},
        extras={},
    )
    arena_world = arena_world_module.ArenaWorld(scene)

    torch.testing.assert_close(arena_world.get_pose_w("cabinet"), T_W_F_initial)
    torch.testing.assert_close(
        arena_world.get_root_linear_velocity_w("cabinet"),
        root_linear_velocity_w_initial,
    )
    torch.testing.assert_close(
        arena_world.get_root_angular_velocity_w("cabinet"),
        root_angular_velocity_w_initial,
    )

    T_W_F_moved = T_W_F_initial.clone()
    T_W_F_moved[:, 2] += 0.1
    root_linear_velocity_w_changed = root_linear_velocity_w_initial + 0.5
    root_angular_velocity_w_changed = root_angular_velocity_w_initial + 0.25
    articulation.data.root_pose_w.torch = T_W_F_moved
    articulation.data.root_lin_vel_w.torch = root_linear_velocity_w_changed
    articulation.data.root_ang_vel_w.torch = root_angular_velocity_w_changed
    torch.testing.assert_close(arena_world.get_pose_w("cabinet"), T_W_F_moved)
    torch.testing.assert_close(
        arena_world.get_root_linear_velocity_w("cabinet"),
        root_linear_velocity_w_changed,
    )
    torch.testing.assert_close(
        arena_world.get_root_angular_velocity_w("cabinet"),
        root_angular_velocity_w_changed,
    )


def _check_deformable_object_reads(arena_world_module) -> None:
    """Check live aggregate and nodal state reads for a deformable object."""
    import torch

    class RuntimeBufferDouble:
        def __init__(self, tensor: torch.Tensor):
            self.torch = tensor

    root_pos_w = torch.tensor([[0.1, 0.2, 0.3], [1.1, 1.2, 1.3]])
    root_vel_w = torch.tensor([[0.0, 0.3, 0.4], [0.0, 0.0, 0.1]])
    nodal_pos_w = torch.tensor([
        [[0.0, 0.0, 0.2], [0.2, 0.3, 0.4]],
        [[1.0, 1.0, 1.2], [1.2, 1.3, 1.4]],
    ])
    nodal_vel_w = torch.tensor([
        [[0.0, 0.0, 0.0], [0.3, 0.4, 0.0]],
        [[0.0, 0.0, 0.1], [0.0, 0.0, 0.2]],
    ])
    deformable = SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=RuntimeBufferDouble(root_pos_w),
            root_vel_w=RuntimeBufferDouble(root_vel_w),
            nodal_pos_w=RuntimeBufferDouble(nodal_pos_w),
            nodal_vel_w=RuntimeBufferDouble(nodal_vel_w),
        )
    )
    scene = SimpleNamespace(
        num_envs=2,
        rigid_objects={},
        articulations={},
        deformable_objects={"deformable": deformable},
        extras={},
    )
    arena_world = arena_world_module.ArenaWorld(scene)

    torch.testing.assert_close(arena_world.get_position_w("deformable"), root_pos_w)
    torch.testing.assert_close(arena_world.get_centroid_w("deformable"), root_pos_w)
    torch.testing.assert_close(arena_world.get_nodal_positions_w("deformable"), nodal_pos_w)
    torch.testing.assert_close(arena_world.get_nodal_velocities_w("deformable"), nodal_vel_w)
    torch.testing.assert_close(arena_world.get_mean_linear_velocity_w("deformable"), root_vel_w)
    torch.testing.assert_close(arena_world.get_vertices_w("deformable"), nodal_pos_w)

    for rooted_query in (
        arena_world.get_pose_w,
        arena_world.get_root_linear_velocity_w,
        arena_world.get_root_angular_velocity_w,
    ):
        try:
            rooted_query("deformable")
        except AssertionError:
            pass
        else:
            raise AssertionError(f"{rooted_query.__name__} accepted a deformable object.")


def _check_arena_world_reuses_scene_extra_pose_reader(
    arena_world_module,
    scene_access_module,
) -> None:
    """Check that ArenaWorld caches the reader while returning its latest T_W_F."""
    import torch

    class SceneDouble:
        def __init__(self):
            self.num_envs = 1
            self.rigid_objects = {}
            self.articulations = {}
            self.extras = {"reference": object()}
            self.cfg = SimpleNamespace(reference=object())

    class PoseReaderDouble:
        def __init__(self):
            self.read_count = 0
            self.T_W_F_values = [
                torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]),
                torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]),
            ]

        def get_pose_w(self):
            T_W_F = self.T_W_F_values[self.read_count]
            self.read_count += 1
            return T_W_F

    scene = SceneDouble()
    pose_reader = PoseReaderDouble()
    with patch.object(scene_access_module, "SceneExtraPoseReader", return_value=pose_reader) as make_pose_reader:
        arena_world = arena_world_module.ArenaWorld(scene)
        T_W_F_first = arena_world.get_pose_w("reference")
        T_W_F_second = arena_world.get_pose_w("reference")

    make_pose_reader.assert_called_once_with(scene, "reference")
    assert pose_reader.read_count == 2
    torch.testing.assert_close(T_W_F_first, pose_reader.T_W_F_values[0])
    torch.testing.assert_close(T_W_F_second, pose_reader.T_W_F_values[1])


def _check_arena_world_rejects_unsupported_pose_scene_key(arena_world_module) -> None:
    """Check that a pose query reports ArenaWorld's supported scene categories."""

    scene = SimpleNamespace(rigid_objects={}, articulations={}, extras={})
    arena_world = arena_world_module.ArenaWorld(scene)

    try:
        arena_world.get_pose_w("robot")
    except AssertionError as error:
        assert (
            str(error)
            == "ArenaWorld pose queries require a scene key registered in InteractiveScene.rigid_objects, "
            "InteractiveScene.articulations, or InteractiveScene.extras; 'robot' is registered in none of them."
        )
    else:
        raise AssertionError("ArenaWorld accepted an unsupported pose scene key.")


def _check_scene_extra_pose_reader_uses_current_frame_view_poses(scene_access_module) -> None:
    """Check FrameView construction and current T_W_F reads in environment row order."""
    import torch

    from pxr import Usd

    stage = Usd.Stage.CreateInMemory()
    prims = [stage.DefinePrim(f"/World/envs/env_{i}/reference", "Xform") for i in range(2)]

    class FrameViewDouble:
        def __init__(self):
            self.count = 2
            self.prims = []
            self.read_count = 0
            self.t_W_F_values = [
                torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
                torch.tensor([[0.0, 0.0, 0.5], [1.0, 0.0, 0.5]]),
            ]
            self.q_W_F_values = [
                torch.tensor([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]),
                torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]]),
            ]

        def get_world_poses(self):
            t_W_F = self.t_W_F_values[self.read_count]
            q_W_F = self.q_W_F_values[self.read_count]
            self.read_count += 1
            return SimpleNamespace(torch=t_W_F), SimpleNamespace(torch=q_W_F)

    scene = SimpleNamespace(
        num_envs=2,
        device="cpu",
        stage=stage,
        extras={"reference": object()},
        cfg=SimpleNamespace(reference=SimpleNamespace(prim_path="{ENV_REGEX_NS}/reference")),
        env_regex_ns="/World/envs/env_.*",
        env_prim_paths=["/World/envs/env_0", "/World/envs/env_1"],
    )
    frame_view = FrameViewDouble()
    with patch.object(scene_access_module, "FrameView", return_value=frame_view) as make_frame_view:
        pose_reader = scene_access_module.SceneExtraPoseReader(scene, "reference")
        T_W_F_first = pose_reader.get_pose_w()
        T_W_F_second = pose_reader.get_pose_w()

    make_frame_view.assert_called_once_with(
        "/World/envs/env_.*/reference",
        device="cpu",
        stage=scene.stage,
        validate_xform_ops=True,
    )
    assert frame_view.read_count == 2
    frame_view.prim_paths = [str(prim.GetPath()) for prim in prims]
    with patch.object(scene_access_module, "FrameView", return_value=frame_view):
        scene_access_module.SceneExtraPoseReader(scene, "reference")
        frame_view.prim_paths.reverse()
        with pytest.raises(AssertionError, match="pose row 0 belongs to"):
            scene_access_module.SceneExtraPoseReader(scene, "reference")
    frame_view.count = 1
    with patch.object(scene_access_module, "FrameView", return_value=frame_view):
        with pytest.raises(AssertionError, match="resolved to 1 frames; expected 2"):
            scene_access_module.SceneExtraPoseReader(scene, "reference")
    torch.testing.assert_close(
        T_W_F_first,
        torch.cat((frame_view.t_W_F_values[0], frame_view.q_W_F_values[0]), dim=-1),
    )
    torch.testing.assert_close(
        T_W_F_second,
        torch.cat((frame_view.t_W_F_values[1], frame_view.q_W_F_values[1]), dim=-1),
    )


def _check_scene_extra_pose_reader_reads_physx_bodies_in_environment_order(scene_access_module) -> None:
    """Check that rigid-body scene extras on PhysX read body-view poses reordered to environment rows."""
    import torch

    import warp as wp
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    for environment_id in range(2):
        prim = stage.DefinePrim(f"/World/envs/env_{environment_id}/drawer", "Xform")
        UsdPhysics.RigidBodyAPI.Apply(prim)

    # PhysX lists env_1's body first, so the reader must reorder rows.
    T_W_F_by_body_row = torch.tensor([
        [1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0],
    ])

    class RigidBodyViewDouble:
        prim_paths = ["/World/envs/env_1/drawer", "/World/envs/env_0/drawer"]

        def get_transforms(self):
            return wp.from_torch(T_W_F_by_body_row)

    body_view = RigidBodyViewDouble()
    physics_sim_view = SimpleNamespace(create_rigid_body_view=lambda glob: body_view)
    backend_manager = SimpleNamespace(backend_name="physx", get_physics_sim_view=lambda: physics_sim_view)
    simulation_context = SimpleNamespace(backend_manager=backend_manager)
    scene = SimpleNamespace(
        num_envs=2,
        device="cpu",
        stage=stage,
        extras={"drawer": object()},
        cfg=SimpleNamespace(drawer=SimpleNamespace(prim_path="{ENV_REGEX_NS}/drawer")),
        env_regex_ns="/World/envs/env_.*",
        env_prim_paths=["/World/envs/env_0", "/World/envs/env_1"],
    )
    with (
        patch.object(scene_access_module.sim_utils.SimulationContext, "instance", return_value=simulation_context),
        patch.object(scene_access_module, "FrameView") as make_frame_view,
    ):
        T_W_F = scene_access_module.SceneExtraPoseReader(scene, "drawer").get_pose_w()

    make_frame_view.assert_not_called()
    torch.testing.assert_close(T_W_F, T_W_F_by_body_row[[1, 0]])


def _test_arena_world_scene_access(_simulation_app) -> bool:
    import isaaclab_arena.environments.arena_world as arena_world
    import isaaclab_arena.environments.arena_world_scene_access as scene_access
    from isaaclab_arena.utils.bounding_box import AxisAlignedBoundingBox

    _check_geometry_bounds_in_prim_frame(scene_access)
    _check_rigid_object_reads_and_local_aabb_cache(
        arena_world,
        scene_access,
        AxisAlignedBoundingBox,
    )
    _check_articulation_root_state_reads(arena_world)
    _check_deformable_object_reads(arena_world)
    _check_arena_world_reuses_scene_extra_pose_reader(arena_world, scene_access)
    _check_arena_world_rejects_unsupported_pose_scene_key(arena_world)
    _check_scene_extra_pose_reader_uses_current_frame_view_poses(scene_access)
    _check_scene_extra_pose_reader_reads_physx_bodies_in_environment_order(scene_access)
    return True


def test_arena_world_scene_access():
    assert run_function_with_persistent_simulation_app(_test_arena_world_scene_access)


def _test_ovphysx_cloned_shelf_pose(_simulation_app) -> bool:
    import torch

    from isaaclab_arena.cli.isaaclab_arena_cli import arena_env_builder_cfg_from_argparse, get_isaaclab_arena_cli_parser
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena_environments.gr1_put_and_close_door_environment import (
        GR1PutAndCloseDoorEnvironment,
        GR1PutAndCloseDoorEnvironmentCfg,
    )

    args = get_isaaclab_arena_cli_parser().parse_args(["--presets", "ovphysx", "--num_envs", "2"])
    environment = GR1PutAndCloseDoorEnvironment().build(GR1PutAndCloseDoorEnvironmentCfg(embodiment="gr1_joint"))
    env = ArenaEnvBuilder(environment, arena_env_builder_cfg_from_argparse(args)).make_registered()
    try:
        env.reset()
        T_W_S = env.unwrapped.arena_world.get_pose_w("refrigerator_shelf")
        origins = env.unwrapped.scene.env_origins
        assert not torch.equal(origins[0], origins[1])
        torch.testing.assert_close(T_W_S[1, :3] - T_W_S[0, :3], origins[1] - origins[0], atol=1e-5, rtol=1e-5)
    finally:
        env.close()
    return True


def test_ovphysx_cloned_shelf_pose():
    """Each cloned refrigerator shelf has its own environment's world-space offset."""
    assert run_function_with_persistent_simulation_app(_test_ovphysx_cloned_shelf_pose)


if __name__ == "__main__":
    test_arena_world_scene_access()
