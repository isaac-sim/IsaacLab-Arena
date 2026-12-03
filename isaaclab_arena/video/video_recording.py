# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import datetime
import os
from pathlib import Path

RUN_DIR_TIMESTAMP_FORMAT = "%Y-%m-%d_%H-%M-%S"
"""strftime format of the timestamp that names a run directory, for example ``2026-06-16_14-42-54``."""


@dataclasses.dataclass
class VideoRecordingCfg:
    """Options describing which rollout video recorders to enable and where to write them."""

    record_viewport_video: bool = False
    """Record the viewport (third-person scene view) from a visualizer with Isaac Lab's ``VideoRecorder``."""

    record_camera_video: bool = False
    """Record RGB embodiment-mounted cameras from ``obs['camera_obs']``."""

    video_base_dir: str = "videos"
    """Base directory the mp4s are written to (a reverse-dated run subdirectory is added per run)."""

    camera_name_prefix: str = "robot-cam"
    """Filename prefix for the per-camera mp4s written by ``CameraObsVideoRecorder``."""

    viewport_name_prefix: str = "viewport"
    """Filename prefix for the viewport mp4s; Isaac Lab appends a clip index, as in ``viewport_0000.mp4``."""

    @property
    def enabled(self) -> bool:
        """Whether any recorder is requested."""
        return self.record_viewport_video or self.record_camera_video


_VIEWPORT_VISUALIZER_HINT = "Omit --viz to record from a headless Kit visualizer, or pass --viz kit."


def assert_viz_allows_viewport_recording(visualizers: list[str] | None) -> None:
    """Fail before Isaac Sim starts when ``--viz none`` leaves viewport recording no visualizer to record from.

    Args:
        visualizers: The parsed ``--viz`` value: ``[]`` for ``--viz none``, or ``None`` when ``--viz`` is omitted.
    """
    assert visualizers != [], (
        "--record_viewport_video records from a visualizer, but --viz none disables all visualizers. "
        f"{_VIEWPORT_VISUALIZER_HINT}"
    )


def add_viewport_visualizer(env_cfg) -> None:
    """Add a headless Kit visualizer to ``env_cfg`` to record the viewport from, unless one is selected already.

    Call it only to record the viewport, before the environment is made: the simulation creates its
    visualizers with the environment. Camera recording needs no visualizer. Does nothing when ``--viz`` picks
    the visualizers or ``env_cfg`` already declares one, as Isaac Lab's ``--video`` does.

    Args:
        env_cfg: Environment config whose ``sim.visualizer_cfgs`` may be set in place.
    """
    from isaaclab.app.settings_manager import get_settings_manager
    from isaaclab_visualizers.kit import KitVisualizerCfg

    # With --viz, the simulation keeps a configured visualizer of a requested type, so a headless Kit config
    # would turn the window of --viz kit headless.
    if get_settings_manager().get("/isaaclab/visualizer/explicit") or env_cfg.sim.visualizer_cfgs:
        return
    env_cfg.sim.visualizer_cfgs = [KitVisualizerCfg(headless=True)]


def _add_viewport_video_recorder(env, video_cfg: VideoRecordingCfg, video_length: int) -> None:
    """Attach an Isaac Lab ``VideoRecorder`` that records one viewport clip from the first frame-capturing visualizer.

    The environment advances the recorder on every step and writes the clip once ``video_length`` steps are
    recorded, or when it closes. Fails when no active visualizer can capture frames, because the recorder
    itself only logs that error and writes no clip.
    """
    from isaaclab.envs.utils.video_recorder import VideoRecorder
    from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg

    unwrapped_env = env.unwrapped
    # 1. Fail now if no active visualizer can capture frames, for example under --viz rerun; the recorder would
    #    only log the error.
    visualizers = unwrapped_env.sim.visualizers
    assert any(hasattr(visualizer, "render_rgb_array") for visualizer in visualizers), (
        "--record_viewport_video found no visualizer that can capture frames"
        f" (active: {[visualizer.cfg.visualizer_type for visualizer in visualizers]}). {_VIEWPORT_VISUALIZER_HINT}"
    )
    # 2. Record one clip as long as the rollout. Isaac Lab's --video declares its recorders on the environment
    #    config instead, but the rollout length is known only after the environment and policy exist. Validate
    #    the config here, as the environment does for a recorder declared on its config.
    recorder_cfg = VideoRecorderCfg(
        source="visualizer",
        output_dir=video_cfg.video_base_dir,
        output_filename_prefix=video_cfg.viewport_name_prefix,
        video_length=video_length,
    )
    recorder_cfg.validate_config()
    # 3. The environment steps every recorder in video_recorders. write_viewport_video writes the clip after the
    #    rollout.
    unwrapped_env.video_recorders.append(VideoRecorder(recorder_cfg, unwrapped_env))


def timestamped_run_dir(base_dir: str) -> str:
    """Append a reverse-dated subdirectory to ``base_dir``, e.g. ``base_dir/2026-06-16_14-42-54``.

    Mirrors Isaac Lab's log layout so repeated runs land in distinct folders. Call once per run and
    share the result across recorders (and, for the Experiment Runner, across jobs).
    """
    timestamp = datetime.datetime.now().strftime(RUN_DIR_TIMESTAMP_FORMAT)
    return os.path.join(base_dir, timestamp)


def _resolve_video_length(env, num_steps: int | None, num_episodes: int | None) -> int:
    """Number of env steps to record: the step budget, or one episode's worth per episode.

    ``max_episode_length`` is in environment steps, which matches the rollout cadence.
    """
    if num_steps is not None:
        return num_steps
    assert num_episodes is not None, "Cannot determine video length: both num_steps and num_episodes are None."
    return num_episodes * env.unwrapped.max_episode_length


def wrap_env_for_video(
    env,
    video_cfg: VideoRecordingCfg,
    num_steps: int | None,
    num_episodes: int | None,
):
    """Attach the recorders enabled in ``video_cfg`` to ``env`` and return the env to step.

    Returns ``env`` unchanged when no recorder is requested. The viewport recorder needs a visualizer
    that can capture frames (see ``add_viewport_visualizer``). ``num_steps`` and ``num_episodes``
    are mutually exclusive and size the viewport video. Call ``write_viewport_video`` after the rollout.

    Args:
        env: The env to wrap.
        video_cfg: The video recording configuration struct.
        num_steps: Step budget for the rollout, or ``None`` when episode-driven.
        num_episodes: Episode budget for the rollout, or ``None`` when step-driven.
    """
    if not video_cfg.enabled:
        return env

    os.makedirs(video_cfg.video_base_dir, exist_ok=True)

    # Time env.step() before the camera recorder wraps it, so sim_step leaves out writing camera videos.
    # Isaac Lab's viewport recorder runs inside env.step(), so sim_step includes viewport frame capture.
    from isaaclab_arena.utils.env_step_timer import EnvStepTimerWrapper

    env = EnvStepTimerWrapper(env, timer_name="sim_step")

    # Record the viewport from a visualizer.
    if video_cfg.record_viewport_video:
        video_length = _resolve_video_length(env, num_steps, num_episodes)
        _add_viewport_video_recorder(env, video_cfg, video_length)
        print(f"Recording {video_length}-step viewport video to: {video_cfg.video_base_dir}")

    # Record the embodiment-mounted cameras (from obs["camera_obs"]),
    # flushed at each episode reset rather than after a fixed number of steps.
    if video_cfg.record_camera_video:
        from isaaclab_arena.video.camera_observation_video_recorder import CameraObsVideoRecorder

        env = CameraObsVideoRecorder(
            env,
            video_folder=video_cfg.video_base_dir,
            name_prefix=video_cfg.camera_name_prefix,
        )
        print(f"Recording per-episode per-camera videos to: {video_cfg.video_base_dir}")

    return env


def write_viewport_video(env, video_cfg: VideoRecordingCfg) -> None:
    """Write the viewport clip still being recorded, and fail when the rollout left no viewport clip on disk.

    Call it after the rollout. Isaac Lab's recorder writes a clip once it holds ``video_length`` steps, which an
    episode-driven rollout can stop short of, and only logs a frame it could not capture or a clip it could not
    write. Does nothing when viewport recording is off.

    Args:
        env: The env returned by ``wrap_env_for_video``.
        video_cfg: The video recording configuration passed to ``wrap_env_for_video``.
    """
    if not video_cfg.record_viewport_video:
        return
    # Closing a recorder writes its buffered frames, so the environment's close finds nothing left to write.
    for recorder in env.unwrapped.video_recorders:
        recorder.close()
    clip_pattern = f"{video_cfg.viewport_name_prefix}_*.mp4"
    assert any(Path(video_cfg.video_base_dir).glob(clip_pattern)), (
        f"--record_viewport_video wrote no {clip_pattern} to {video_cfg.video_base_dir}. The [VideoRecorder] error"
        " logged above says whether no frame was captured or the clip failed to write."
    )
