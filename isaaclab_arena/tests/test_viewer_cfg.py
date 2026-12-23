# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch
from unittest.mock import Mock

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app
from isaaclab_arena.utils.pose import Pose, PosePerEnv


class _StubLookatObject:
    def __init__(self, initial_pose):
        self.name = "stub_object"
        self.initial_pose = initial_pose

    def get_initial_pose(self):
        return self.initial_pose


def test_get_viewer_cfg_look_at_object_pose_per_env():
    """Relation-placed objects store PosePerEnv; viewer cfg uses env 0."""
    from isaaclab_arena.utils.cameras import get_viewer_cfg_look_at_object

    obj = _StubLookatObject(PosePerEnv(poses=[Pose(position_xyz=(1.0, 2.0, 3.0))]))
    viewer_cfg = get_viewer_cfg_look_at_object(obj, offset=np.array([-1.0, -1.0, 1.0]))
    assert viewer_cfg.origin_type == "env" and viewer_cfg.env_index == 0
    assert viewer_cfg.lookat == (1.0, 2.0, 3.0)
    assert viewer_cfg.eye == (0.0, 1.0, 4.0)


def _test_arena_preserves_scene_authored_visualizer_background(simulation_app):
    """Arena environments show scene-authored HDR backgrounds by default."""
    from isaaclab.envs import ViewerCfg
    from isaaclab.envs.common import _apply_deprecated_viewer_cfg
    from isaaclab.visualizers import VisualizerCfg
    from isaaclab_visualizers.kit import KitBackendCfg

    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import IsaacLabArenaManagerBasedRLEnvCfg
    from isaaclab_arena.utils.cameras import set_newton_viewer_origin
    from isaaclab_arena.video.video_recording import add_viewport_visualizer

    cfg = IsaacLabArenaManagerBasedRLEnvCfg()
    cfg.viewer = ViewerCfg(
        eye=(1.0, -2.0, 3.0), lookat=(0.1, 0.2, 0.3), origin_type="env", env_index=2, resolution=(640, 480)
    )
    add_viewport_visualizer(cfg)
    # ManagerBasedEnv forwards the task's ViewerCfg to the active backend at startup.
    _apply_deprecated_viewer_cfg(cfg)
    (view,) = cfg.sim.visualizer_cfgs
    assert view.background_color is None
    assert view.eye == cfg.viewer.eye and view.lookat == cfg.viewer.lookat
    assert view.backend.visualizer_type == "newton"
    assert view.window.size == (640, 480)

    origins = torch.tensor([[15, -15, 0], [15, 15, 0], [-15, -15, 0], [-15, 15, 0]])
    newton = Mock(cfg=view)
    set_newton_viewer_origin(cfg.viewer, [newton], origins)
    newton.set_camera_view.assert_called_once_with((-14.0, -17.0, 3.0), (-14.9, -14.8, 0.3))

    view = VisualizerCfg(backend=KitBackendCfg(), eye=(3.0, -3.0, 2.0), background_color=(0.1, 0.2, 0.3))
    cfg.sim.visualizer_cfgs = [view]
    add_viewport_visualizer(cfg)
    _apply_deprecated_viewer_cfg(cfg)
    assert view.eye == (3.0, -3.0, 2.0)
    assert view.background_color == (0.1, 0.2, 0.3)
    kit = Mock(cfg=VisualizerCfg(backend=KitBackendCfg(), eye=cfg.viewer.eye, lookat=cfg.viewer.lookat))
    set_newton_viewer_origin(cfg.viewer, [kit], origins)
    kit.set_camera_view.assert_not_called()
    return True


def test_arena_preserves_scene_authored_visualizer_background():
    assert run_function_with_persistent_simulation_app(_test_arena_preserves_scene_authored_visualizer_background)
