# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Test the renderer selection of camera rigs."""

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_camera_rig_renders_every_camera_with_newton_warp(simulation_app):
    from isaaclab_newton.renderers import NewtonWarpRendererCfg

    from isaaclab_arena.embodiments.droid.droid import DroidCameraCfg

    source_rig = DroidCameraCfg()
    # Use nondefault output settings to verify they carry over.
    source_rig.wrist_camera.renderer_cfg.depth_clipping_behavior = "max"
    source_rig.wrist_camera.renderer_cfg.semantic_filter = "class:*"
    rig = source_rig.get_cfg()

    for camera_name in rig.camera_names():
        camera_cfg = getattr(rig, camera_name)
        assert isinstance(camera_cfg.renderer_cfg, NewtonWarpRendererCfg)
        assert camera_cfg.update_latest_camera_pose
        assert not getattr(source_rig, camera_name).update_latest_camera_pose
    assert rig.wrist_camera.renderer_cfg.depth_clipping_behavior == "max"
    assert rig.wrist_camera.renderer_cfg.semantic_filter == "class:*"
    return True


def test_camera_rig_renders_every_camera_with_newton_warp():
    """Render every camera with Newton Warp, following its link, keep its output settings, and leave the source rig
    reusable."""
    assert run_function_with_persistent_simulation_app(_test_camera_rig_renders_every_camera_with_newton_warp)


def _test_camera_rig_rejects_untiled_cameras(simulation_app):
    from isaaclab_arena.embodiments.droid.droid import DroidCameraCfg

    rig = DroidCameraCfg()
    rig.set_use_tiled_camera(False)

    with pytest.raises(AssertionError, match="Newton Warp renders tiled cameras only"):
        rig.get_cfg()
    return True


def test_camera_rig_rejects_untiled_cameras():
    """Reject untiled cameras, which only the Isaac RTX renderer that Isaac Lab removed rendered."""
    assert run_function_with_persistent_simulation_app(_test_camera_rig_rejects_untiled_cameras)


def _test_camera_rig_rejects_other_renderers(simulation_app):
    from isaaclab_ov.renderers import OVRTXRendererCfg

    from isaaclab_arena.embodiments.droid.droid import DroidCameraCfg

    rig = DroidCameraCfg()
    rig.wrist_camera.renderer_cfg = OVRTXRendererCfg()

    with pytest.raises(AssertionError, match="Arena renders cameras with Newton Warp"):
        rig.get_cfg()
    return True


def test_camera_rig_rejects_other_renderers():
    """Reject a camera that another renderer draws, such as OVRTX, which cannot run with Kit."""
    assert run_function_with_persistent_simulation_app(_test_camera_rig_rejects_other_renderers)


def _test_camera_rig_rejects_renderer_strings(simulation_app):
    from isaaclab_arena.embodiments.droid.droid import DroidCameraCfg

    with pytest.raises(AssertionError, match="Expected a CameraRenderer"):
        DroidCameraCfg().set_renderer("newton_warp")
    return True


def test_camera_rig_rejects_renderer_strings():
    """Reject a plain string for the renderer."""
    assert run_function_with_persistent_simulation_app(_test_camera_rig_rejects_renderer_strings)


def _test_newton_warp_cameras_render_with_arena_lighting(simulation_app):
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab_ov.renderers import OVRTXRendererCfg

    from isaaclab_arena.embodiments.droid.droid import DroidCameraCfg
    from isaaclab_arena.utils.isaaclab_utils.newton_warp_renderer import (
        ArenaNewtonWarpRenderer,
        render_newton_warp_cameras_with_arena_lighting,
    )

    rig = DroidCameraCfg().get_cfg()
    rig.wrist_camera.renderer_cfg.depth_clipping_behavior = "max"
    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=1.0)
    # An environment callback adds cameras as attributes, which the scene renders too.
    scene_cfg.wrist_camera = rig.wrist_camera
    scene_cfg.ovrtx_camera = rig.external_camera.replace(renderer_cfg=OVRTXRendererCfg())
    render_newton_warp_cameras_with_arena_lighting(scene_cfg)

    assert scene_cfg.wrist_camera.renderer_cfg.class_type is ArenaNewtonWarpRenderer
    assert scene_cfg.wrist_camera.renderer_cfg.depth_clipping_behavior == "max"
    # The camera config the scene held before is unchanged.
    assert rig.wrist_camera.renderer_cfg.class_type is not ArenaNewtonWarpRenderer
    assert isinstance(scene_cfg.ovrtx_camera.renderer_cfg, OVRTXRendererCfg)
    return True


def test_newton_warp_cameras_render_with_arena_lighting():
    """Render every Newton Warp camera of a scene, including one an environment callback adds, with Arena's lighting,
    and leave cameras of other renderers alone."""
    assert run_function_with_persistent_simulation_app(_test_newton_warp_cameras_render_with_arena_lighting)
