# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import datetime
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab_experimental.envs import MDP2RLEnvCfg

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


_VIEWPORT_VISUALIZER_HINT = "Omit --viz to record from a headless Newton visualizer, or pass --viz newton."


def assert_viz_allows_viewport_recording(visualizers: list[str] | None) -> None:
    """Fail before Isaac Sim starts when ``--viz none`` leaves viewport recording no visualizer to record from.

    Args:
        visualizers: The parsed ``--viz`` selection, or ``None`` when the option is omitted.
    """
    assert visualizers not in ([], ["none"]), (
        "--record_viewport_video records from a visualizer, but --viz none disables all visualizers. "
        f"{_VIEWPORT_VISUALIZER_HINT}"
    )


def add_viewport_visualizer(env_cfg) -> None:
    """Add a headless Newton visualizer to ``env_cfg`` for viewport recording unless one is already selected.

    Call it only to record the viewport, before the environment is made: the simulation creates its
    visualizers with the environment. Camera recording needs no visualizer. Does nothing when ``--viz`` picks
    the visualizers or ``env_cfg`` already declares one, as Isaac Lab's ``--video`` does.

    Args:
        env_cfg: Environment config whose ``sim.visualizer_cfgs`` may be set in place.
    """
    from isaaclab.visualizers import VisualizerCfg
    from isaaclab_visualizers.newton import NewtonGLBackendCfg

    views = env_cfg.sim.visualizer_cfgs or []
    views = views if isinstance(views, list) else [views]
    if any(view.backend for view in views):
        return
    # A declaration with no backend still carries the task's camera and window settings.
    view = views[0] if views else VisualizerCfg()
    env_cfg.sim.visualizer_cfgs = [view.replace(backend=NewtonGLBackendCfg(), headless=True)]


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
        "--record_viewport_video found no visualizer that can capture frames (active:"
        f" {[visualizer.cfg.backend.visualizer_type for visualizer in visualizers]}). {_VIEWPORT_VISUALIZER_HINT}"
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
    # 3. The environment steps every recorder in video_recorders and writes the clip when it closes.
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


def _record_terminal_rgb_before_reset(cfg: MDP2RLEnvCfg) -> bool:
    """Render raw OVRTX images before reset only on steps where an episode ends."""
    from isaaclab_experimental import mdp2
    from isaaclab_experimental.envs import Stage, Step
    from isaaclab_ov.renderers import OVRTXRendererCfg

    from isaaclab_arena.mdp2.embodiment_terms import camera_rgb

    # Only direct RGB observations can be copied from sensors without applying Lab's
    # observation transforms. Keep graphable renderers on Lab's captured path.
    group = cfg.task.observations.get("camera_obs")
    if not isinstance(group, mdp2.ObservationGroup) or group.concatenate or not group.terms:
        return False
    cameras = {}
    for name, obs in group.terms.items():
        if obs is None or obs.term is not camera_rgb:
            return False
        sensor = obs.inputs["image"].entity
        if obs != mdp2.Observation(camera_rgb, inputs={"image": mdp2.Entity(sensor).rgb}):
            return False
        if not isinstance(getattr(cfg.scene, sensor).renderer_cfg, OVRTXRendererCfg):
            return False
        cameras[name] = sensor

    def capture_terminal_rgb(lab):
        lab.extras.pop("terminal_camera_obs", None)
        if lab.transition.done.torch.any():
            # Use Lab's batch render and copy before the normal post-reset render reuses the buffers.
            lab._render()
            lab.extras["terminal_camera_obs"] = {
                name: lab.scene.sensors[sensor].data.output["rgb"].torch.clone() for name, sensor in cameras.items()
            }

    cfg.step = list(cfg.step)
    cfg.step.insert(cfg.step.index(Step.RESET), Stage(capture_terminal_rgb, capturable=False))
    return True


def add_mdp2_recording_observations(cfg: MDP2RLEnvCfg) -> bool:
    """Request terminal frames and return whether the RGB group is only for recording."""
    from isaaclab.sensors import CameraCfg
    from isaaclab_experimental import mdp2

    from isaaclab_arena.mdp2.embodiment_terms import camera_rgb
    from isaaclab_arena.recording.mdp2_episode_progress import tasks_with_paths

    # Requesting final observations makes Lab render twice on every step.
    if any("camera_obs" in task.observations for _, task in tasks_with_paths(cfg.task)):
        if not cfg.compute_final_obs and not _record_terminal_rgb_before_reset(cfg):
            cfg.compute_final_obs = True
        return False
    cfg.compute_final_obs = True
    cameras = {}
    for name, sensor in vars(cfg.scene).items():
        if isinstance(sensor, CameraCfg) and "rgb" in sensor.data_types:
            cameras[name] = mdp2.Observation(camera_rgb, inputs={"image": mdp2.Entity(name).rgb})
    assert cameras, "Camera recording was requested but the Lab scene declares no RGB cameras."
    group = mdp2.ObservationGroup(terms=cameras, concatenate=False)
    cfg.task = mdp2.compose(cfg.task, mdp2.TaskCfg(observations={"camera_obs": group}))
    return True


def _wrap_camera_recorder(env, video_cfg: VideoRecordingCfg, evaluation):
    """Use Lab's live episode state for MDP2, including the last image of a retired world."""
    from isaaclab_arena.environments.mdp2_evaluation import MDP2Evaluation
    from isaaclab_arena.video.camera_observation_video_recorder import CameraObsVideoRecorder

    if not isinstance(evaluation, MDP2Evaluation):
        return CameraObsVideoRecorder(
            env, video_folder=video_cfg.video_base_dir, name_prefix=video_cfg.camera_name_prefix
        )
    lab = env.unwrapped
    cameras = lab.observations.get("camera_obs", {})
    assert isinstance(cameras, dict), "Camera observations must be named per camera"
    rgb = {name for name, frames in cameras.items() if frames.ndim == 4 and frames.shape[-1] == 3}
    assert rgb, "Camera video requires RGB observations in the camera_obs group"
    return CameraObsVideoRecorder(
        env,
        video_folder=video_cfg.video_base_dir,
        name_prefix=video_cfg.camera_name_prefix,
        rgb_names=rgb,
        active_mask=evaluation.arena_episode_state.active_episode_mask,
        episode_index=evaluation.arena_episode_state.recording_episode_index,
        fps=round(1 / lab.step_dt),
        hide_camera_obs=evaluation.hide_camera_obs,
    )


def wrap_env_for_video(
    env,
    video_cfg: VideoRecordingCfg,
    num_steps: int | None,
    num_episodes: int | None,
):
    """Attach the recorders enabled in ``video_cfg`` to ``env`` and return the env to step.

    Returns ``env`` unchanged when no recorder is requested. The viewport recorder needs a visualizer
    that can capture frames (see ``add_viewport_visualizer``). ``num_steps`` and ``num_episodes``
    are mutually exclusive and size the viewport video.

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

    evaluation = env
    env = EnvStepTimerWrapper(env, timer_name="sim_step")

    # Record the viewport from a visualizer.
    if video_cfg.record_viewport_video:
        video_length = _resolve_video_length(env, num_steps, num_episodes)
        _add_viewport_video_recorder(env, video_cfg, video_length)
        print(f"Recording {video_length}-step viewport video to: {video_cfg.video_base_dir}")

    # Record the embodiment-mounted cameras (from obs["camera_obs"]),
    # flushed at each episode reset rather than after a fixed number of steps.
    if video_cfg.record_camera_video:
        env = _wrap_camera_recorder(env, video_cfg, evaluation)
        print(f"Recording per-episode per-camera videos to: {video_cfg.video_base_dir}")

    return env
