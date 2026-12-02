# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Test the renderer selection of camera rigs."""

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app
from isaaclab_arena.utils.camera_renderer import CameraRenderer

# What to change once test_physx_mounted_newton_warp_camera_still_misses_motion fails. Printed with the failure.
PHYSX_NEWTON_WARP_ENABLE_STEPS = """
A Newton Warp camera mounted on a PhysX body now follows the body, so the pinned Isaac Lab includes
https://github.com/isaac-sim/IsaacLab/pull/8780. Allow Newton Warp with PhysX:

1. isaaclab_arena/environments/arena_env_builder.py: in ArenaEnvBuilder._apply_camera_renderer(), delete the assert
   that requires the Newton physics backend for camera_renderer 'newton_warp', with its comment and TODO.
2. isaaclab_arena/tests/test_arena_env_builder_cfg.py: in _test_builder_applies_camera_renderer(), expect PhysX to
   accept Newton Warp instead of raising.
3. docs/pages/concepts/environment/physics_backend_selection.rst: say that Newton Warp renders with either backend.
4. Delete test_physx_mounted_newton_warp_camera_still_misses_motion, its inner function, and this constant.

Then run test_camera_renderer.py, test_arena_env_builder_cfg.py and test_gear_insertion_environment.py, and render the
DROID wrist camera with PhysX and Newton Warp while the arm moves.
"""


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


# TODO(xyao, 2026-11-30): Delete this test (both functions) and PHYSX_NEWTON_WARP_ENABLE_STEPS once Arena pins an
# Isaac Lab release with #8780 (release/3.1.0 has it; the current pin e3f7d9ff1f does not).
def _test_physx_mounted_newton_warp_camera_still_misses_motion(simulation_app):
    """Guards the Newton-only assert for Newton Warp: fails once a Warp camera on a PhysX body follows the body.

    On failure, follow PHYSX_NEWTON_WARP_ENABLE_STEPS at the top of this file.
    """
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
    assert camera_motion.abs().max() < 1e-4, PHYSX_NEWTON_WARP_ENABLE_STEPS
    return True


@pytest.mark.with_cameras
def test_physx_mounted_newton_warp_camera_still_misses_motion():
    """Keep Newton Warp Newton-only while a Warp camera on a PhysX body stays at its start pose."""
    assert run_function_with_persistent_simulation_app(
        _test_physx_mounted_newton_warp_camera_still_misses_motion, enable_cameras=True
    )
