# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Test the renderer selection of camera rigs."""

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app
from isaaclab_arena.utils.camera_renderer import CameraRenderer


def _test_camera_rig_selects_newton_warp_for_every_camera(simulation_app):
    # The renderer configs import Kit modules, so they are imported after the SimulationApp starts.
    from isaaclab_newton.renderers import NewtonWarpRendererCfg
    from isaaclab_physx.renderers import IsaacRtxRendererCfg

    from isaaclab_arena.embodiments.droid.droid import DroidCameraCfg

    source_rig = DroidCameraCfg()
    # Use nondefault output settings to verify they carry over to Newton Warp.
    source_rig.wrist_camera.renderer_cfg.depth_clipping_behavior = "max"
    source_rig.wrist_camera.renderer_cfg.semantic_filter = "class:*"
    source_rig.set_renderer(CameraRenderer.NEWTON_WARP)
    rig = source_rig.get_cfg()

    for camera_name in rig.camera_names():
        camera_cfg = getattr(rig, camera_name)
        assert isinstance(camera_cfg.renderer_cfg, NewtonWarpRendererCfg)
        assert camera_cfg.update_latest_camera_pose
        assert isinstance(getattr(source_rig, camera_name).renderer_cfg, IsaacRtxRendererCfg)
    assert rig.wrist_camera.renderer_cfg.depth_clipping_behavior == "max"
    assert rig.wrist_camera.renderer_cfg.semantic_filter == "class:*"
    return True


def test_camera_rig_selects_newton_warp_for_every_camera():
    """Render every camera with Newton Warp, keeping its output settings, and leave the source rig reusable."""
    assert run_function_with_persistent_simulation_app(_test_camera_rig_selects_newton_warp_for_every_camera)


def _test_camera_rig_rejects_newton_warp_for_untiled_cameras(simulation_app):
    from isaaclab_arena.embodiments.droid.droid import DroidCameraCfg

    rig = DroidCameraCfg()
    rig.set_use_tiled_camera(False)
    rig.set_renderer(CameraRenderer.NEWTON_WARP)

    with pytest.raises(AssertionError, match="Newton Warp renders tiled cameras only"):
        rig.get_cfg()
    return True


def test_camera_rig_rejects_newton_warp_for_untiled_cameras():
    """Reject Newton Warp for untiled cameras, which only the Isaac RTX renderer provides."""
    assert run_function_with_persistent_simulation_app(_test_camera_rig_rejects_newton_warp_for_untiled_cameras)


def _test_camera_rig_rejects_newton_warp_for_other_renderers(simulation_app):
    from isaaclab_newton.renderers import NewtonWarpRendererCfg

    from isaaclab_arena.embodiments.droid.droid import DroidCameraCfg

    rig = DroidCameraCfg()
    rig.wrist_camera.renderer_cfg = NewtonWarpRendererCfg()
    rig.set_renderer(CameraRenderer.NEWTON_WARP)

    with pytest.raises(AssertionError, match="Newton Warp replaces the Isaac RTX renderer"):
        rig.get_cfg()
    return True


def test_camera_rig_rejects_newton_warp_for_other_renderers():
    """Reject Newton Warp for a camera that does not start from the Isaac RTX renderer."""
    assert run_function_with_persistent_simulation_app(_test_camera_rig_rejects_newton_warp_for_other_renderers)


def _test_camera_rig_rejects_renderer_strings(simulation_app):
    from isaaclab_arena.embodiments.droid.droid import DroidCameraCfg

    with pytest.raises(AssertionError, match="Expected a CameraRenderer"):
        DroidCameraCfg().set_renderer("newton_warp")
    return True


def test_camera_rig_rejects_renderer_strings():
    """Reject a plain string, which would otherwise select Isaac RTX without an error."""
    assert run_function_with_persistent_simulation_app(_test_camera_rig_rejects_renderer_strings)


def _test_physx_mounted_newton_warp_camera_follows_body(simulation_app):
    import torch

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg
    from isaaclab.sim import SimulationCfg, build_simulation_context
    from isaaclab_newton.renderers import NewtonWarpRendererCfg
    from isaaclab_physx.physics import PhysxCfg

    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=2.0)
    scene_cfg.cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.2, 0.2, 0.2),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=1.0),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
    )
    # A camera on a moving body, rendered by Newton Warp the way the Arena camera rig configures it.
    scene_cfg.camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Cube/Camera",
        height=32,
        width=32,
        data_types=["rgb"],
        renderer_cfg=NewtonWarpRendererCfg(),
        update_latest_camera_pose=True,
        offset=CameraCfg.OffsetCfg(pos=(0.5, 0.0, 0.2), convention="opengl"),
        spawn=sim_utils.PinholeCameraCfg(),
    )
    sim_cfg = SimulationCfg(physics=PhysxCfg(), gravity=(0.0, 0.0, 0.0))
    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        scene = InteractiveScene(scene_cfg)
        sim.reset()
        cube, camera = scene["cube"], scene["camera"]
        cube.write_root_velocity_to_sim_index(
            root_velocity=torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], device=sim.device)
        )
        scene.update(sim.get_physics_dt())
        cube_start = cube.data.root_pos_w.torch.clone()
        camera_start = camera.data.pos_w.torch.clone()
        # Step the way an Arena environment does: physics, then a render, then the scene update.
        for _ in range(10):
            sim.step(render=False)
            sim.render()
            scene.update(sim.get_physics_dt())
        cube_motion = cube.data.root_pos_w.torch - cube_start
        camera_motion = camera.data.pos_w.torch - camera_start
    assert cube_motion[0, 2] > 0.1, f"The cube did not move: {cube_motion}"
    assert camera_motion[0, 2] > 0.9 * cube_motion[0, 2], f"The camera did not follow the cube: {camera_motion}"
    return True


@pytest.mark.with_cameras
def test_physx_mounted_newton_warp_camera_follows_body():
    """A Newton Warp camera mounted on a moving PhysX body follows the body."""
    assert run_function_with_persistent_simulation_app(
        _test_physx_mounted_newton_warp_camera_follows_body, enable_cameras=True
    )


def _test_newton_warp_cameras_render_with_arena_lighting(simulation_app):
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.utils import tensor_processors
    from isaaclab.utils.tensor_processors import TensorProcessorCfg

    from isaaclab_arena.embodiments.droid.droid import DroidCameraCfg
    from isaaclab_arena.utils.isaaclab_utils.newton_warp_renderer import (
        ArenaNewtonWarpRenderer,
        configure_arena_newton_warp_renderer,
    )

    source_rig = DroidCameraCfg()
    source_rig.set_renderer(CameraRenderer.NEWTON_WARP)
    rig = source_rig.get_cfg()
    rig.wrist_camera.renderer_cfg.depth_clipping_behavior = "max"
    isaac_rtx_camera = DroidCameraCfg().get_cfg().external_camera
    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=1.0)
    # An environment callback adds cameras as attributes, which the scene renders too.
    scene_cfg.wrist_camera = rig.wrist_camera
    scene_cfg.isaac_rtx_camera = isaac_rtx_camera
    configure_arena_newton_warp_renderer(scene_cfg)

    assert scene_cfg.wrist_camera.renderer_cfg.class_type is ArenaNewtonWarpRenderer
    assert scene_cfg.wrist_camera.renderer_cfg.depth_clipping_behavior == "max"
    # The camera config the scene held before is unchanged.
    assert rig.wrist_camera.renderer_cfg.class_type is not ArenaNewtonWarpRenderer
    assert scene_cfg.isaac_rtx_camera is isaac_rtx_camera
    # Configuring the scene again leaves it unchanged.
    arena_wrist_camera = scene_cfg.wrist_camera
    configure_arena_newton_warp_renderer(scene_cfg)
    assert scene_cfg.wrist_camera is arena_wrist_camera

    scene_cfg.wrist_camera.data_types = ["rgb", "motion_vectors"]
    with pytest.raises(AssertionError, match="motion_vectors.*wrist_camera.*Isaac RTX"):
        configure_arena_newton_warp_renderer(scene_cfg)
    # An output that a tensor processor produces needs only the processor's inputs from Newton Warp.
    scene_cfg.wrist_camera.tensor_processors = [
        TensorProcessorCfg(func=tensor_processors.scale, inputs=["rgb"], outputs=["motion_vectors"])
    ]
    configure_arena_newton_warp_renderer(scene_cfg)
    return True


def test_newton_warp_cameras_render_with_arena_lighting():
    """Render every Newton Warp camera of a scene, including one an environment callback adds, with Arena's lighting,
    and leave Isaac RTX cameras alone."""
    assert run_function_with_persistent_simulation_app(_test_newton_warp_cameras_render_with_arena_lighting)


def test_newton_warp_loads_encoded_udim_tiles(tmp_path):
    """The shared mesh keeps its UV mapping and both tiles of the original texture."""
    import numpy as np
    from types import SimpleNamespace

    from newton import Mesh
    from PIL import Image

    from isaaclab_arena.utils.isaaclab_utils.newton_warp_renderer import _load_encoded_udim_textures

    red, blue = (240, 0, 0), (0, 0, 240)
    Image.new("RGB", (4, 4), red).save(tmp_path / "albedo.1001.png")
    Image.new("RGB", (4, 4), blue).save(tmp_path / "albedo.1002.png")
    vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    mesh = Mesh(
        vertices,
        [0, 1, 2],
        uvs=[[0.1, 0.1], [1.9, 0.1], [0.1, 0.9]],
        texture=str(tmp_path / "albedo.%3CUDIM%3E.png"),
        compute_inertia=False,
    )
    model = SimpleNamespace(shape_source=[None, mesh, mesh])
    _load_encoded_udim_textures(model)
    _load_encoded_udim_textures(model)
    np.testing.assert_array_equal(mesh.texture[0, 0, :3], red)
    np.testing.assert_array_equal(mesh.texture[0, -1, :3], blue)
    np.testing.assert_allclose(mesh.texture_transform, ((0.5, 0, 0), (0, 1, 0)))
