# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the viewport video setup. No Isaac Sim or GPU required."""

import gymnasium as gym
import numpy as np
from types import SimpleNamespace

import pytest

from isaaclab_arena.video.video_recording import (
    VideoRecordingCfg,
    _add_viewport_visualizer,
    make_registered_env_with_viewport_visualizer,
    wrap_env_for_video,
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


def test_add_viewport_visualizer_adds_a_headless_kit_visualizer_without_viz(monkeypatch):
    _use_visualizer_settings(monkeypatch)
    env_cfg = _env_cfg()

    _add_viewport_visualizer(env_cfg)

    assert [(cfg.visualizer_type, cfg.headless) for cfg in env_cfg.sim.visualizer_cfgs] == [("kit", True)]


@pytest.mark.parametrize(
    ("explicit", "visualizer_cfgs"),
    [
        (True, None),
        (False, [SimpleNamespace(visualizer_type="newton_gl")]),
    ],
    ids=["viz_passed", "visualizer_configured"],
)
def test_add_viewport_visualizer_keeps_the_selected_visualizers(monkeypatch, explicit, visualizer_cfgs):
    _use_visualizer_settings(monkeypatch, explicit=explicit)
    env_cfg = _env_cfg(visualizer_cfgs)

    _add_viewport_visualizer(env_cfg)

    assert env_cfg.sim.visualizer_cfgs is visualizer_cfgs


@pytest.mark.parametrize(
    "video_cfg",
    [VideoRecordingCfg(), VideoRecordingCfg(record_camera_video=True)],
    ids=["no_recording", "camera_recording"],
)
def test_make_registered_env_adds_no_visualizer_without_viewport_recording(monkeypatch, video_cfg):
    # Under --viz none, adding a viewport visualizer would fail, so passing shows the step is skipped.
    _use_visualizer_settings(monkeypatch, explicit=True, disable_all=True)
    env_cfg = _env_cfg()
    env_kwargs = {"seed": 0}
    made_with = []
    arena_builder = SimpleNamespace(make_registered=lambda *args: made_with.append(args) or "env")

    env = make_registered_env_with_viewport_visualizer(arena_builder, env_cfg, env_kwargs, video_cfg)

    assert env == "env"
    assert made_with == [(env_cfg, env_kwargs)]
    assert env_cfg.sim.visualizer_cfgs is None


def test_add_viewport_visualizer_rejects_viz_none(monkeypatch):
    _use_visualizer_settings(monkeypatch, explicit=True, disable_all=True)

    with pytest.raises(AssertionError, match="--viz none disables all visualizers"):
        _add_viewport_visualizer(_env_cfg())


def test_viewport_recording_requires_a_visualizer_that_captures_frames(tmp_path):
    """A recorder without a capturing visualizer would only log the error and write no video."""
    env = _StubEnv([SimpleNamespace(cfg=SimpleNamespace(visualizer_type="rerun"))])
    video_cfg = VideoRecordingCfg(record_viewport_video=True, video_base_dir=str(tmp_path))

    with pytest.raises(AssertionError, match=r"no visualizer that can capture frames \(active: \['rerun'\]\)"):
        wrap_env_for_video(env, video_cfg, num_steps=3, num_episodes=None)


def test_viewport_recording_writes_one_clip_of_the_rollout_length(tmp_path):
    visualizer = SimpleNamespace(cfg=SimpleNamespace(visualizer_type="kit"), render_rgb_array=lambda: FRAME)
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
    import imageio.v2 as imageio

    with imageio.get_reader(str(tmp_path / "viewport-rebuild1_0000.mp4")) as reader:
        assert reader.count_frames() == 3
