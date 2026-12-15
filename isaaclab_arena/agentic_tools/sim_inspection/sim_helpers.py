# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Helpers for looking at a running Arena simulation through Isaac Sim's Python server.

Send this file once per simulation process with run_in_sim.py; the functions stay defined in the server's default
context. Sending it again keeps the found environment and an armed pause_when(). Send it rather than importing it in
the simulation: an import of Arena code while the app starts breaks the environment build::

    python3 -I isaaclab_arena/agentic_tools/sim_inspection/run_in_sim.py --port PORT \
        --file isaaclab_arena/agentic_tools/sim_inspection/sim_helpers.py

Requests run inside Kit's update loop, so these helpers only schedule work and never call ``app.update()``.
"""

# Keep state when the file is sent again into the same process.
_arena_env = globals().get("_arena_env")


def _find_open_arena_envs():
    """Return the Arena environments in this process that have finished building and are not closed."""
    import gc

    # Match by class name instead of importing the class: Isaac Lab removes its modules from sys.modules while the
    # app starts, and an import from a request in that window loads a second copy that breaks the env build.
    open_arena_envs = []
    for candidate in gc.get_objects():
        # type() of a weakref proxy is the proxy type, so proxies to the env do not match.
        is_arena_env = any(cls.__name__ == "IsaacLabArenaManagerBasedRLEnv" for cls in type(candidate).__mro__)
        # Isaac Lab keeps _is_closed set until the env finishes building and again after close().
        if is_arena_env and not candidate._is_closed:
            open_arena_envs.append(candidate)
    return open_arena_envs


def find_arena_env():
    """Return the Arena environment running in this process (the unwrapped env).

    Follows the newest environment when the runner builds a new one, for example for the next Run of an Experiment.
    """
    global _arena_env
    if _arena_env is None or _arena_env._is_closed:
        open_arena_envs = _find_open_arena_envs()
        assert (
            len(open_arena_envs) == 1
        ), f"Expected one open Arena environment in this process, found {len(open_arena_envs)}."
        _arena_env = open_arena_envs[0]
    return _arena_env


def capture_viewer(output_path, width=640, height=360):
    """Save the viewer camera image as a PNG; the file appears a few frames after this returns.

    Call set_camera() in an earlier request: a capture in the same request still shows the previous view.
    """
    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

    viewport = get_active_viewport()
    assert viewport is not None, "Capturing a viewport requires an active Kit viewport."
    viewport.resolution = (width, height)
    capture_viewport_to_file(viewport, file_path=output_path)
    return output_path


def set_camera(eye, target, env_index=None):
    """Point the viewer camera from eye to target, in meters.

    Args:
        eye: Camera position, in the world frame or, with env_index, relative to that env's origin.
        target: Point the camera looks at, in the same frame as eye.
        env_index: Env whose origin eye and target are relative to.
    """
    from omni.kit.viewport.utility import get_active_viewport
    from omni.kit.viewport.utility.camera_state import ViewportCameraState
    from pxr import Gf

    eye_W, target_W = list(eye), list(target)
    if env_index is not None:
        t_W_E = find_arena_env().scene.env_origins[env_index].tolist()
        eye_W = [eye_coordinate + origin for eye_coordinate, origin in zip(eye, t_W_E)]
        target_W = [target_coordinate + origin for target_coordinate, origin in zip(target, t_W_E)]
    viewport = get_active_viewport()
    assert viewport is not None, "An active Kit viewport is required to set its camera."
    camera = ViewportCameraState("/OmniverseKit_Persp", viewport)
    camera.set_position_world(Gf.Vec3d(*eye_W), False)
    camera.set_target_world(Gf.Vec3d(*target_W), True)


def print_scene_state(env_index=0):
    """Print each rigid object's and articulation's position relative to the env origin, speed, and tilt.

    The tilt is the angle between the object's own z axis and the world z axis, so an upright object shows about 0.
    """
    import math
    import torch

    env = find_arena_env()
    for scene_key in sorted([*env.scene.rigid_objects.keys(), *env.scene.articulations.keys()]):
        T_E_O = env.arena_world.get_pose_e(scene_key)[env_index]
        t_E_O = T_E_O[:3].tolist()
        qx, qy = T_E_O[3].item(), T_E_O[4].item()
        # World z component of the object's z axis for a unit quaternion (qx, qy, qz, qw).
        z_axis_W_z = 1.0 - 2.0 * (qx * qx + qy * qy)
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, z_axis_W_z))))
        speed = torch.linalg.vector_norm(env.arena_world.get_root_linear_velocity_w(scene_key)[env_index]).item()
        position_text = ", ".join(f"{coordinate:.3f}" for coordinate in t_E_O)
        print(f"{scene_key}: position [{position_text}] m, speed {speed:.3f} m/s, tilt {tilt_deg:.1f} deg")


def save_policy_camera_images(output_dir, env_index=0):
    """Save the RGB camera images the policy received at the last env step as PNGs, one per camera term.

    Reads ``obs_buf["camera_obs"]``, which stays fixed while paused; the camera sensors themselves may already hold a newer
    frame. Terms that are not RGB images, such as depth, are skipped. Needs ``enable_cameras: true`` in the Run's
    environment.
    """
    import numpy as np
    import os

    from PIL import Image

    os.makedirs(output_dir, exist_ok=True)
    env = find_arena_env()
    camera_obs = env.obs_buf["camera_obs"]
    for term_name in sorted(camera_obs.keys()):
        image = camera_obs[term_name][env_index].detach().cpu().numpy()
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] not in (3, 4):
            print(f"skipped {term_name}: {image.dtype} {tuple(image.shape)} is not an RGB image")
            continue
        image_path = os.path.join(output_dir, f"{term_name}.png")
        Image.fromarray(image[..., :3]).save(image_path)
        print(image_path)


def move_object(scene_key, t_E_O, env_index=0):
    """Teleport a rigid object to t_E_O (meters, relative to the env origin), keeping its orientation, at rest."""
    import torch

    env = find_arena_env()
    rigid_object = env.scene.rigid_objects[scene_key]
    T_W_O = env.arena_world.get_pose_w(scene_key)[env_index : env_index + 1].clone()
    T_W_O[0, :3] = env.scene.env_origins[env_index] + torch.tensor(t_E_O, device=T_W_O.device)
    rigid_object.write_root_pose_to_sim_index(root_pose=T_W_O, env_ids=[env_index])
    rigid_object.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros((1, 6), device=T_W_O.device), env_ids=[env_index]
    )


def pause_physics():
    """Pause the simulation; the server keeps answering, so the frozen state can be captured from several views.

    Pausing also stops the episode clock. The pause takes effect a step or two later. Requires a playing Kit timeline.
    """
    import omni.timeline

    timeline = omni.timeline.get_timeline_interface()
    # Newton runs without the Kit viewer keep the timeline stopped and step regardless, so pausing would do nothing.
    assert not timeline.is_stopped(), "Pausing requires a playing Kit timeline."
    timeline.pause()


_pause_observer = globals().get("_pause_observer")


def pause_when(condition):
    """Pause the simulation on the first Kit update where condition(env) is true.

    For events faster than a request round trip, such as an object falling. The pause takes effect a step or two later.
    The condition gets the current environment, so it keeps working when the runner builds a new one, and it can be
    armed before the environment exists or while paused. It fires once; a new call replaces the previous condition, so
    watch several things with one condition joined by ``or``. Pausing requires a playing Kit timeline.

    Args:
        condition: Function of the Arena env that returns true when to pause, for example
            ``lambda env: env.arena_world.get_root_linear_velocity_w("dex_cube")[0, 2] < -1.0``.
    """
    global _pause_observer
    import time

    import carb.eventdispatcher
    import omni.kit.app
    import omni.timeline

    timeline = omni.timeline.get_timeline_interface()
    next_env_search_time = 0.0
    # Run the condition once now when an env is open, so a mistake in it shows up in this request's reply.
    if (_arena_env is not None and not _arena_env._is_closed) or _find_open_arena_envs():
        condition(find_arena_env())

    def pause_if_condition_holds(_event):
        global _pause_observer
        nonlocal next_env_search_time
        # Check only while the simulation runs, so a condition that already holds does not fire again while paused.
        if _pause_observer is None or not timeline.is_playing():
            return
        if _arena_env is None or _arena_env._is_closed:
            # No open env while the app starts or the next env builds. Searching scans every Python object, so do it
            # at most once per second.
            if time.monotonic() < next_env_search_time:
                return
            next_env_search_time = time.monotonic() + 1.0
            if not _find_open_arena_envs():
                return
            find_arena_env()
        if condition(_arena_env):
            timeline.pause()
            # Dropping the observer handle unsubscribes it, so resume_physics() is not undone.
            _pause_observer = None

    _pause_observer = carb.eventdispatcher.get_eventdispatcher().observe_event(
        order=omni.kit.app.POST_UPDATE_ORDER_PYTHON_EXEC,
        event_name=omni.kit.app.GLOBAL_EVENT_POST_UPDATE,
        on_event=pause_if_condition_holds,
        observer_name="sim_helpers.pause_when",
    )


def pause_at_next_episode(step=2, env_index=0):
    """Pause when the next episode reaches the given step, whether it starts in this env or in a newly built one.

    Arm it before the environment exists to see the first episode, before end_episode() to see a new one, or after
    resuming to see the start of the next rebuild or Run.
    """
    armed_env = _arena_env if _arena_env is not None and not _arena_env._is_closed else None
    armed_episode = armed_env.get_episode_index(env_index) if armed_env is not None else None

    def next_episode_reached_step(env):
        is_new_episode = env is not armed_env or env.get_episode_index(env_index) != armed_episode
        return is_new_episode and int(env.episode_length_buf[env_index]) >= step

    pause_when(next_episode_reached_step)


def resume_physics():
    """Resume a simulation paused with pause_physics()."""
    import omni.timeline

    omni.timeline.get_timeline_interface().play()


def is_paused():
    """Return whether the simulation is paused, for example because a pause_when() condition fired."""
    import omni.timeline

    timeline = omni.timeline.get_timeline_interface()
    return not timeline.is_playing() and not timeline.is_stopped()


def end_episode():
    """Start a new episode in every env at the next env step, without waiting for the timeout.

    Uses Isaac Lab's reset request (the Kit window's reset button), which env.step() handles through the normal reset
    path, so Arena's episode bookkeeping stays consistent.
    """
    find_arena_env().sim.request_reset()
