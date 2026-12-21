# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for CameraObsVideoRecorder.

No Isaac Sim or GPU required. The moviepy encoder is replaced by a stand-in that encodes
nothing and only counts the frames it is handed, so tests run fast and on CPU-only machines.
"""

import contextlib
import gymnasium as gym
import os
import shutil
import torch
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from isaaclab_arena.utils.env_step_timer import EnvStepTimerWrapper
from isaaclab_arena.utils.timer import Timer, get_timer_stats, reset_timer_stats
from isaaclab_arena.video.camera_observation_video_recorder import CAMERA_OBS_GROUP_KEY, CameraObsVideoRecorder
from isaaclab_arena.video.video_recording import VideoRecordingCfg, wrap_env_for_video

# ---------------------------------------------------------------------------
# Minimal gym.Env stub — satisfies gymnasium.Wrapper's isinstance check
# ---------------------------------------------------------------------------

H, W, C = 4, 4, 3
CAMERAS = ["front_rgb", "wrist_rgb"]


@dataclass
class _ObservationTermCfg:
    """Minimal observation term configuration used by the stub environment."""

    params: dict[str, str]


@dataclass
class _CameraObservationCfg:
    """Camera observation terms and their configured sensor data types."""

    front_rgb: _ObservationTermCfg = field(default_factory=lambda: _ObservationTermCfg({"data_type": "rgb"}))
    wrist_rgb: _ObservationTermCfg = field(default_factory=lambda: _ObservationTermCfg({"data_type": "rgb"}))
    exterior_color: _ObservationTermCfg = field(default_factory=lambda: _ObservationTermCfg({"data_type": "rgb"}))
    exterior_rgb: _ObservationTermCfg = field(default_factory=lambda: _ObservationTermCfg({"data_type": "normals"}))
    exterior_depth: _ObservationTermCfg = field(
        default_factory=lambda: _ObservationTermCfg({"data_type": "distance_to_image_plane"})
    )


class _StubEnv(gym.Env):
    metadata = {"render_fps": 30}
    observation_space = gym.spaces.Dict({})
    action_space = gym.spaces.Discrete(1)

    def __init__(self):
        super().__init__()
        camera_obs_cfg = _CameraObservationCfg()
        self.cfg = SimpleNamespace(observations=SimpleNamespace(camera_obs=camera_obs_cfg))
        self._step_return = ({}, None, torch.zeros(1, dtype=torch.bool), torch.zeros(1, dtype=torch.bool), None)
        # Per-env current episode indexes, mirroring the Arena env's centralized episode index.
        self._episode_counts: dict[int, int] = {}
        self.inactive_env_ids: set[int] = set()

    @property
    def active_episode_mask(self):
        active_episode_mask = torch.ones_like(self._step_return[2])
        for env_id in self.inactive_env_ids:
            active_episode_mask[env_id] = False
        return active_episode_mask

    def reset(self, **kwargs):
        return {}, {}

    def step(self, action):
        # Mirror the Arena env: advance the per-env episode index for each env that resets this
        # step (the real env does this within _reset_idx, before step() returns).
        _, _, terminated, truncated, _ = self._step_return
        reset_env_ids = ((terminated | truncated) & self.active_episode_mask).nonzero().flatten().tolist()
        for env_id in reset_env_ids:
            self._episode_counts[env_id] = self._episode_counts.get(env_id, 0) + 1
        return self._step_return

    def get_episode_index(self, env_id: int) -> int:
        """The current or last completed episode index for ``env_id``."""
        return self._episode_counts.get(env_id, 0)

    def render(self):
        pass


def _make_env() -> _StubEnv:
    return _StubEnv()


def _configure_step(
    env: _StubEnv,
    done_envs: list[int] | None = None,
    n_envs: int = 2,
    inactive_envs: list[int] | None = None,
):
    """Set the next step return value with given terminations."""
    terminated = torch.zeros(n_envs, dtype=torch.bool)
    for idx in done_envs or []:
        terminated[idx] = True
    truncated = torch.zeros(n_envs, dtype=torch.bool)
    cam_obs = {cam: torch.zeros(n_envs, H, W, C, dtype=torch.uint8) for cam in CAMERAS}
    obs = {CAMERA_OBS_GROUP_KEY: cam_obs}
    env._step_return = (obs, None, terminated, truncated, None)
    env.inactive_env_ids = set(inactive_envs or [])


class _FakeVideoWriter:
    """Stand-in for moviepy's FFMPEG_VideoWriter that counts frames and touches its file.

    Creating the file mirrors ffmpeg, so tests can assert that a partial episode's file is
    removed rather than left behind.
    """

    def __init__(self, filename, size, fps, **kwargs):
        self.filename = filename
        self.size = size
        self.fps = fps
        self.frames_written = 0
        self.closed = False
        self.close_count = 0
        with open(filename, "wb"):
            pass

    def write_frame(self, frame):
        self.frames_written += 1
        self.last_pixel = int(frame[0, 0, 0])

    def close(self):
        self.closed = True
        self.close_count += 1


@contextlib.contextmanager
def _patched_writers():
    """Replace the encoder with ``_FakeVideoWriter`` and yield the instances created."""
    instances: list[_FakeVideoWriter] = []

    def factory(*args, **kwargs):
        writer = _FakeVideoWriter(*args, **kwargs)
        instances.append(writer)
        return writer

    with patch(
        "isaaclab_arena.video.camera_observation_video_recorder.FFMPEG_VideoWriter",
        side_effect=factory,
    ):
        yield instances


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_video_files_written_on_termination(tmp_path):
    """A file per camera is written when an env terminates."""
    env = _make_env()
    with _patched_writers() as writers:
        recorder = CameraObsVideoRecorder(env, video_folder=str(tmp_path))

        _configure_step(env)
        recorder.step(None)  # stream one frame

        _configure_step(env, done_envs=[0])
        recorder.step(None)  # env 0 terminates → finalise

        finalised = [writer.filename for writer in writers if writer.closed]
        assert len(finalised) == len(CAMERAS)
        for cam in CAMERAS:
            assert os.path.join(str(tmp_path), f"robot-cam-env0-{cam}-episode-0.mp4") in finalised


def test_frames_are_streamed_not_buffered(tmp_path):
    """Every frame reaches the encoder as it arrives, and no frame list is retained."""
    env = _make_env()
    with _patched_writers() as writers:
        recorder = CameraObsVideoRecorder(env, video_folder=str(tmp_path))

        for _ in range(3):
            _configure_step(env)
            recorder.step(None)

        # One open encoder per (env, camera), each already handed all three frames.
        assert len(writers) == len(CAMERAS) * 2
        assert all(writer.frames_written == 3 for writer in writers)


def test_inactive_environments_do_not_open_or_reopen_video_files(tmp_path, capsys):
    env = _make_env()
    with _patched_writers() as writers:
        recorder = CameraObsVideoRecorder(env, video_folder=str(tmp_path))

        _configure_step(env, n_envs=3, inactive_envs=[2])
        recorder.step(None)
        _configure_step(env, done_envs=[0], n_envs=3, inactive_envs=[0, 2])
        recorder.step(None)
        _configure_step(env, n_envs=3, inactive_envs=[0, 2])
        recorder.step(None)
        _configure_step(env, done_envs=[1], n_envs=3, inactive_envs=[0, 1, 2])
        recorder.step(None)
        recorder.close()

    assert len(writers) == 2 * len(CAMERAS)
    assert all(writer.close_count == 1 for writer in writers)
    for writer in writers:
        expected_frames = 1 if "-env0-" in writer.filename else 3
        assert writer.frames_written == expected_frames
        assert os.path.isfile(writer.filename)
        assert writer.filename.endswith("-episode-0.mp4")
    assert len(list(tmp_path.glob("*.mp4"))) == 2 * len(CAMERAS)
    assert "unfinished episodes" not in capsys.readouterr().out


def test_non_rgb_camera_observations_are_not_recorded(tmp_path):
    """Only observations with the RGB modality become video streams."""
    env = _make_env()
    terminated = torch.zeros(1, dtype=torch.bool)
    truncated = torch.zeros(1, dtype=torch.bool)
    env._step_return = (
        {
            CAMERA_OBS_GROUP_KEY: {
                "exterior_color": torch.zeros(1, H, W, 3, dtype=torch.uint8),
                "exterior_rgb": torch.zeros(1, H, W, 3),
                "exterior_depth": torch.zeros(1, H, W, 1),
            }
        },
        None,
        terminated,
        truncated,
        None,
    )

    with _patched_writers() as writers:
        recorder = CameraObsVideoRecorder(env, video_folder=str(tmp_path))
        recorder.step(None)

    assert len(writers) == 1
    assert writers[0].filename.endswith("-exterior_color-episode-0.mp4")


def test_env_without_camera_observation_group_is_rejected(tmp_path):
    """An env with no ``camera_obs`` group, as when its cameras are off, fails with a message naming the setting."""
    env = _make_env()
    env.cfg = SimpleNamespace(observations=SimpleNamespace())

    with pytest.raises(AssertionError, match="environment.enable_cameras: true"):
        CameraObsVideoRecorder(env, video_folder=str(tmp_path))


def test_malformed_rgb_observation_is_rejected(tmp_path):
    """An observation configured as RGB must still contain three-channel frames."""
    env = _make_env()
    env._step_return = (
        {CAMERA_OBS_GROUP_KEY: {"exterior_color": torch.zeros(1, H, W, 1)}},
        None,
        torch.zeros(1, dtype=torch.bool),
        torch.zeros(1, dtype=torch.bool),
        None,
    )
    recorder = CameraObsVideoRecorder(env, video_folder=str(tmp_path))

    with pytest.raises(AssertionError, match="expected.*RGB"):
        recorder.step(None)


def test_episode_counter_increments_per_env(tmp_path):
    """Each env tracks its own episode count independently via the env's centralized index."""
    env = _make_env()
    with _patched_writers():
        recorder = CameraObsVideoRecorder(env, video_folder=str(tmp_path))

        _configure_step(env)
        recorder.step(None)

        _configure_step(env, done_envs=[0])
        recorder.step(None)  # env 0: episode 0 done

        _configure_step(env)
        recorder.step(None)

        _configure_step(env, done_envs=[0])
        recorder.step(None)  # env 0: episode 1 done

        _configure_step(env, done_envs=[1])
        recorder.step(None)  # env 1: episode 0 done

        assert env.get_episode_index(0) == 2
        assert env.get_episode_index(1) == 1


def test_multiple_episodes_produce_sequential_filenames(tmp_path):
    """Consecutive episodes for an env are named episode-0, episode-1, ..."""
    env = _make_env()

    with _patched_writers() as writers:
        recorder = CameraObsVideoRecorder(env, video_folder=str(tmp_path))

        for _ in range(3):
            _configure_step(env, n_envs=1)
            recorder.step(None)
            _configure_step(env, done_envs=[0], n_envs=1)
            recorder.step(None)

    written_paths = [writer.filename for writer in writers]
    for episode in range(3):
        for cam in CAMERAS:
            assert os.path.join(str(tmp_path), f"robot-cam-env0-{cam}-episode-{episode}.mp4") in written_paths


def test_partial_episode_dropped_on_close(tmp_path, capsys):
    """Frames streamed without a termination leave no file behind on close()."""
    env = _make_env()
    with _patched_writers() as writers:
        recorder = CameraObsVideoRecorder(env, video_folder=str(tmp_path))

        _configure_step(env)
        recorder.step(None)  # stream frames, no termination

        recorder.close()

        # Every encoder was shut down and its incomplete file removed.
        assert writers and all(writer.closed for writer in writers)
        assert list(tmp_path.iterdir()) == []
        assert capsys.readouterr().out.count("No camera video was saved for unfinished episodes.") == 1


def test_no_video_written_for_empty_episode(tmp_path):
    """An env terminating with no recorded frames writes no video; its episode index still advances."""
    env = _make_env()
    with _patched_writers() as writers:
        recorder = CameraObsVideoRecorder(env, video_folder=str(tmp_path))

        # Terminate on the very first step — no prior frames were recorded.
        _configure_step(env, done_envs=[0])
        recorder.step(None)

        # No encoder was ever opened for the empty episode, but the env's centralized index still
        # advanced past it (so a later episode's video number stays in lockstep with the
        # per-episode results record).
        assert not any(writer.filename.endswith("env0-front_rgb-episode-0.mp4") for writer in writers)
        assert env.get_episode_index(0) == 1


def test_frame_writing_is_timed_separately_from_finalizing(tmp_path):
    """Frame writes are timed on every recorded step; finalizing is timed only on a reset."""
    reset_timer_stats()
    env = _make_env()
    with _patched_writers():
        recorder = CameraObsVideoRecorder(env, video_folder=str(tmp_path))

        _configure_step(env)
        recorder.step(None)
        recorder.step(None)

        stats = get_timer_stats()
        assert stats["record_camera_frames"].count == 2
        assert "record_camera_finalize" not in stats

        _configure_step(env, done_envs=[0])
        recorder.step(None)

        stats = get_timer_stats()
        assert stats["record_camera_frames"].count == 3
        assert stats["record_camera_finalize"].count == 1


def test_recording_stack_reports_its_costs_under_the_enclosing_step_timer(tmp_path):
    """Stepping the recording stack from inside a step timer reproduces the rollout's breakdown."""
    reset_timer_stats()
    env = _make_env()
    _configure_step(env)

    wrapped = wrap_env_for_video(
        env,
        VideoRecordingCfg(record_camera_video=True, video_base_dir=str(tmp_path)),
        num_steps=1,
        num_episodes=None,
    )

    assert isinstance(wrapped, CameraObsVideoRecorder)
    assert isinstance(wrapped.env, EnvStepTimerWrapper)
    assert wrapped.env.env is env

    with _patched_writers():
        with Timer("env_step"):  # Stands in for the rollout's env step timer.
            wrapped.step(None)

    # The sim step and the recording cost are siblings below the env step, so subtracting them
    # from it is what isolates the recording overhead.
    stats = get_timer_stats()
    assert stats["env_step"].count == 1
    assert stats["env_step/sim_step"].count == 1
    assert stats["env_step/record_camera_frames"].count == 1
    assert stats["env_step"].total >= stats["env_step/sim_step"].total


def test_wrap_env_for_video_adds_no_timer_when_recording_is_disabled(tmp_path):
    """With no recorder requested the env is returned unchanged and nothing is timed."""
    reset_timer_stats()
    env = _make_env()

    wrapped = wrap_env_for_video(env, VideoRecordingCfg(video_base_dir=str(tmp_path)), 1, None)

    assert wrapped is env
    assert get_timer_stats() == {}


def test_no_timing_recorded_without_camera_observations(tmp_path):
    """A step carrying no camera observations does no recording work, so nothing is timed."""
    reset_timer_stats()
    env = _make_env()
    with _patched_writers():
        recorder = CameraObsVideoRecorder(env, video_folder=str(tmp_path))

        recorder.step(None)  # _StubEnv returns an empty obs until _configure_step is called

        assert "record_camera_frames" not in get_timer_stats()


@pytest.mark.parametrize("timeout", [False, True], ids=["terminated", "truncated"])
@pytest.mark.parametrize("source", ["final_obs", "terminal_camera_obs"])
def test_mdp2_uses_terminal_image_and_outgoing_episode_number(tmp_path, timeout, source):
    """One step can finish a clip, even when Lab marks the environment idle on that step."""
    env = _make_env()
    _configure_step(env, n_envs=3)
    obs, _, terminated, truncated, _ = env._step_return
    (truncated if timeout else terminated)[1] = True
    # Env 0 still runs, env 1 just finished, and env 2 was already idle. The regular
    # observation of env 1 shows a reset image. Only the pre-reset capture has its last frame.
    final_frames = torch.full((3, H, W, C), 42, dtype=torch.uint8)
    cameras = {"front_rgb": final_frames}
    extras = {source: {CAMERA_OBS_GROUP_KEY: cameras} if source == "final_obs" else cameras}
    env._step_return = obs, None, terminated, truncated, extras
    with _patched_writers() as writers:
        recorder = CameraObsVideoRecorder(
            env,
            video_folder=str(tmp_path),
            rgb_names={"front_rgb"},
            active_mask=torch.tensor([True, False, False]),
            episode_index=[2, 5, 0].__getitem__,
        )
        recorder.step(None)
        assert len(writers) == 2
        running, finished = sorted(writers, key=lambda writer: writer.filename)
        assert running.filename.endswith("env0-front_rgb-episode-2.mp4")
        assert running.last_pixel == 0 and not running.closed
        assert finished.filename.endswith("env1-front_rgb-episode-5.mp4")
        assert finished.last_pixel == 42 and finished.frames_written == 1 and finished.closed
        recorder.close()


def test_post_reset_frame_not_recorded(tmp_path):
    """The obs on a terminal step (post-reset) is not recorded into either episode."""
    env = _make_env()
    with _patched_writers() as writers:
        recorder = CameraObsVideoRecorder(env, video_folder=str(tmp_path))

        _configure_step(env)
        recorder.step(None)  # 1 frame recorded for both envs

        _configure_step(env, done_envs=[0])
        recorder.step(None)  # env 0 terminates; post-reset frame discarded

        writer_by_filename = {writer.filename: writer for writer in writers}
        for cam in CAMERAS:
            # env 0's episode 0 closed holding only the single pre-termination frame, and no
            # encoder was opened for its next episode.
            env0_episode0 = writer_by_filename[os.path.join(str(tmp_path), f"robot-cam-env0-{cam}-episode-0.mp4")]
            assert env0_episode0.frames_written == 1
            assert env0_episode0.closed
            assert os.path.join(str(tmp_path), f"robot-cam-env0-{cam}-episode-1.mp4") not in writer_by_filename

            # env 1 recorded 2 frames (neither step was terminal for it) and is still open.
            env1_episode0 = writer_by_filename[os.path.join(str(tmp_path), f"robot-cam-env1-{cam}-episode-0.mp4")]
            assert env1_episode0.frames_written == 2
            assert not env1_episode0.closed


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available")
def test_real_video_file_written_on_termination(tmp_path):
    """An actual mp4 file appears on disk when an env terminates (requires ffmpeg)."""
    env = _make_env()
    recorder = CameraObsVideoRecorder(env, video_folder=str(tmp_path))

    _configure_step(env)
    recorder.step(None)

    _configure_step(env, done_envs=[0])
    recorder.step(None)

    for cam in CAMERAS:
        path = os.path.join(str(tmp_path), f"robot-cam-env0-{cam}-episode-0.mp4")
        assert os.path.isfile(path), f"Expected video file not found: {path}"
        assert os.path.getsize(path) > 0
