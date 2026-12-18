# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the viewport video setup. No Isaac Sim or GPU required."""

import gymnasium as gym
import numpy as np
from types import SimpleNamespace

import imageio.v2 as imageio
import pytest

from isaaclab_arena.video.video_recording import VideoRecordingCfg, add_viewport_visualizer, wrap_env_for_video

FRAME = np.full((48, 64, 3), 120, dtype=np.uint8)


class _StubEnv(gym.Env):
    """Exposes the simulation visualizers and video recorder list that viewport recording uses."""

    def __init__(self, visualizers):
        self.sim = SimpleNamespace(visualizers=visualizers, is_rendering=True)
        self.video_recorders = []
        self.step_dt = 1 / 30


def test_add_viewport_visualizer_adds_a_headless_newton_visualizer_without_viz():
    from isaaclab.visualizers import VisualizerCfg

    eye = (1.0, -2.0, 3.0)
    env_cfg = SimpleNamespace(sim=SimpleNamespace(visualizer_cfgs=VisualizerCfg(eye=eye)))
    add_viewport_visualizer(env_cfg)

    (view,) = env_cfg.sim.visualizer_cfgs
    assert view.backend.visualizer_type == "newton" and view.headless
    assert view.eye == eye


def test_add_viewport_visualizer_keeps_the_selected_visualizers():
    from isaaclab.visualizers import VisualizerCfg
    from isaaclab_visualizers.kit import KitBackendCfg

    views = [VisualizerCfg(backend=KitBackendCfg())]
    env_cfg = SimpleNamespace(sim=SimpleNamespace(visualizer_cfgs=views))
    add_viewport_visualizer(env_cfg)
    assert env_cfg.sim.visualizer_cfgs is views
    assert not views[0].headless


def test_viewport_recording_requires_a_visualizer_that_captures_frames(tmp_path):
    """A recorder without a capturing visualizer would only log the error and write no video."""
    env = _StubEnv([SimpleNamespace(cfg=SimpleNamespace(backend=SimpleNamespace(visualizer_type="rerun")))])
    video_cfg = VideoRecordingCfg(record_viewport_video=True, video_base_dir=str(tmp_path))

    with pytest.raises(AssertionError, match=r"no visualizer that can capture frames \(active: \['rerun'\]\)"):
        wrap_env_for_video(env, video_cfg, num_steps=3, num_episodes=None)


def test_viewport_recording_writes_one_clip_of_the_rollout_length(tmp_path):
    visualizer = SimpleNamespace(
        cfg=SimpleNamespace(backend=SimpleNamespace(visualizer_type="kit")), render_rgb_array=lambda: FRAME
    )
    env = _StubEnv([visualizer])
    video_cfg = VideoRecordingCfg(
        record_viewport_video=True, video_base_dir=str(tmp_path), viewport_name_prefix="viewport-rebuild1"
    )

    wrap_env_for_video(env, video_cfg, num_steps=3, num_episodes=None)
    # The environment advances its video recorders on every step.
    for _ in range(3):
        for recorder in env.video_recorders:
            recorder.step()

    assert [path.name for path in tmp_path.iterdir()] == ["viewport-rebuild1_0000.mp4"]
    with imageio.get_reader(str(tmp_path / "viewport-rebuild1_0000.mp4")) as reader:
        assert reader.count_frames() == 3
