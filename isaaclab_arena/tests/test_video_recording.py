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

from isaaclab_arena.video.video_recording import (
    VideoRecordingCfg,
    add_viewport_visualizer,
    wrap_env_for_video,
    write_viewport_video,
)

FRAME = np.full((48, 64, 3), 120, dtype=np.uint8)


class _StubEnv(gym.Env):
    """Exposes the simulation visualizers and video recorder list that viewport recording uses."""

    def __init__(self, visualizers):
        self.sim = SimpleNamespace(visualizers=visualizers, is_rendering=True)
        self.video_recorders = []
        self.step_dt = 1 / 30


def _use_visualizer_settings(monkeypatch, explicit=False, disable_all=False):
    """Stand in for the visualizer settings that --viz writes at app launch."""
    import isaaclab.app.settings_manager as settings_manager

    settings = {"/isaaclab/visualizer/explicit": explicit, "/isaaclab/visualizer/disable_all": disable_all}
    monkeypatch.setattr(settings_manager, "get_settings_manager", lambda: SimpleNamespace(get=settings.get))


def _env_cfg(visualizer_cfgs=None):
    return SimpleNamespace(sim=SimpleNamespace(visualizer_cfgs=visualizer_cfgs))


def _kit_visualizer(frame):
    """A Kit visualizer whose captures all return ``frame``."""
    return SimpleNamespace(cfg=SimpleNamespace(visualizer_type="kit"), render_rgb_array=lambda: frame)


def _step_video_recorders(env, num_steps):
    """Advance the video recorders as the environment does on every step."""
    for _ in range(num_steps):
        for recorder in env.video_recorders:
            recorder.step()


def test_add_viewport_visualizer_adds_a_headless_kit_visualizer_without_viz(monkeypatch):
    _use_visualizer_settings(monkeypatch)
    env_cfg = _env_cfg()

    add_viewport_visualizer(env_cfg)

    assert [(cfg.visualizer_type, cfg.headless) for cfg in env_cfg.sim.visualizer_cfgs] == [("kit", True)]


@pytest.mark.parametrize(
    ("explicit", "disable_all", "visualizer_cfgs"),
    [
        (True, False, []),
        (True, True, []),
        (False, False, [SimpleNamespace(visualizer_type="newton_gl")]),
    ],
    ids=["viz_passed", "viz_none", "visualizer_configured"],
)
def test_add_viewport_visualizer_keeps_the_selected_visualizers(monkeypatch, explicit, disable_all, visualizer_cfgs):
    _use_visualizer_settings(monkeypatch, explicit=explicit, disable_all=disable_all)
    env_cfg = _env_cfg(visualizer_cfgs)

    add_viewport_visualizer(env_cfg)

    assert env_cfg.sim.visualizer_cfgs is visualizer_cfgs


def test_viewport_recording_requires_a_visualizer_that_captures_frames(tmp_path):
    """A recorder without a capturing visualizer would only log the error and write no video."""
    env = _StubEnv([SimpleNamespace(cfg=SimpleNamespace(visualizer_type="rerun"))])
    video_cfg = VideoRecordingCfg(record_viewport_video=True, video_base_dir=str(tmp_path))

    with pytest.raises(AssertionError, match=r"no visualizer that can capture frames \(active: \['rerun'\]\)"):
        wrap_env_for_video(env, video_cfg, num_steps=3, num_episodes=None)


def test_viewport_recording_writes_one_clip_of_the_rollout_length(tmp_path):
    env = _StubEnv([_kit_visualizer(FRAME)])
    video_cfg = VideoRecordingCfg(
        record_viewport_video=True, video_base_dir=str(tmp_path), viewport_name_prefix="viewport-rebuild1"
    )

    wrap_env_for_video(env, video_cfg, num_steps=3, num_episodes=None)
    _step_video_recorders(env, 3)
    write_viewport_video(env, video_cfg)

    assert [path.name for path in tmp_path.iterdir()] == ["viewport-rebuild1_0000.mp4"]
    with imageio.get_reader(str(tmp_path / "viewport-rebuild1_0000.mp4")) as reader:
        assert reader.count_frames() == 3


def test_write_viewport_video_writes_the_clip_of_a_rollout_shorter_than_the_video(tmp_path):
    """An episode-driven rollout can stop before its video length, while the recorder still holds the clip."""
    env = _StubEnv([_kit_visualizer(FRAME)])
    video_cfg = VideoRecordingCfg(record_viewport_video=True, video_base_dir=str(tmp_path))
    wrap_env_for_video(env, video_cfg, num_steps=5, num_episodes=None)
    _step_video_recorders(env, 2)

    write_viewport_video(env, video_cfg)

    with imageio.get_reader(str(tmp_path / "viewport_0000.mp4")) as reader:
        assert reader.count_frames() == 2


def test_write_viewport_video_fails_when_the_visualizer_captures_no_frames(tmp_path):
    """Isaac Lab's recorder only logs a visualizer that returns no frame, and writes no clip."""
    env = _StubEnv([_kit_visualizer(None)])
    video_cfg = VideoRecordingCfg(record_viewport_video=True, video_base_dir=str(tmp_path))
    wrap_env_for_video(env, video_cfg, num_steps=3, num_episodes=None)
    _step_video_recorders(env, 3)

    with pytest.raises(AssertionError, match=r"wrote no viewport_\*\.mp4"):
        write_viewport_video(env, video_cfg)
