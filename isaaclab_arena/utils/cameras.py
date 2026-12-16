# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import inspect
import numpy as np
import torch
from contextlib import suppress
from dataclasses import fields, is_dataclass
from typing import Any, ClassVar

from isaaclab.envs import mdp
from isaaclab.envs.common import ViewerCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationManager
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import Camera, CameraCfg, SensorBase
from isaaclab.utils.images import is_depth_like, is_normals_like, is_rgb_like
from isaaclab.utils.string import ResolvableString
from isaaclab.visualizers import BaseVisualizer

from isaaclab_arena.assets.asset import Asset
from isaaclab_arena.utils.camera_renderer import CameraRenderer
from isaaclab_arena.utils.configclass import make_configclass
from isaaclab_arena.utils.pose import Pose, PosePerEnv, PoseRange


class ArenaCameraCfg:
    """Parent class for camera configs in Arena.

    CameraCfg configclasses declare the camera fields. The get_cfg method returns a copy using
    OVRTX by default. Set ``use_tiled_camera=False`` when the rig requires independent calibration
    in each environment. OVRTX supports this with its native rendering path.
    """

    # Backing flag; tiled by default. Kept as a ClassVar so it is not treated as a camera field; instances shadow it.
    _use_tiled_camera: ClassVar[bool] = True
    _renderer: ClassVar[CameraRenderer] = CameraRenderer.OVRTX

    @property
    def use_tiled_camera(self) -> bool:
        """Whether cameras may share their calibration across environments."""
        return self._use_tiled_camera

    @use_tiled_camera.setter
    def use_tiled_camera(self, use_tiled_camera: bool) -> None:
        self._use_tiled_camera = use_tiled_camera

    def set_use_tiled_camera(self, use_tiled_camera: bool) -> None:
        """Select whether cameras may share their calibration across environments."""
        self._use_tiled_camera = use_tiled_camera

    def set_renderer(self, renderer: CameraRenderer) -> None:
        """Select the renderer of every camera that get_cfg returns."""
        assert isinstance(renderer, CameraRenderer), f"Expected a CameraRenderer, got {renderer!r}"
        self._renderer = renderer

    def camera_names(self) -> list[str]:
        """Return the field name of every camera in this rig."""
        return [f.name for f in fields(self) if isinstance(getattr(self, f.name), CameraCfg)]

    def fit_resolution(self, max_height: int, max_width: int) -> None:
        """Shrink every camera in this rig to fit inside a bounding box, preserving each aspect ratio.

        A 1280x720 camera fitted into a 224x224 box renders at 224x126, the largest 16:9 image that box holds.
        """
        for camera_name in self.camera_names():
            camera_cfg = getattr(self, camera_name)
            native_height, native_width = camera_cfg.height, camera_cfg.width
            camera_cfg.height, camera_cfg.width = fit_image_size(native_height, native_width, max_height, max_width)
            # The lens (focal length and apertures) stays as declared, so a changed aspect ratio would give
            # non-square pixels and therefore different intrinsics.
            assert abs(camera_cfg.height - camera_cfg.width * native_height / native_width) <= 1, (
                f"Fitting {camera_name} to {camera_cfg.height}x{camera_cfg.width} changes the aspect ratio of"
                f" {native_height}x{native_width}"
            )

    def get_cfg(self) -> Any:
        """Return a copy of this rig with the selected renderer on every camera."""
        rig = self.copy()
        for name in rig.camera_names():
            camera_cfg = getattr(rig, name)
            if self._renderer is CameraRenderer.NEWTON_WARP:
                assert self._use_tiled_camera, (
                    f"Camera '{name}' requires independent calibration, but Newton Warp renders tiled cameras only. "
                    "Select OVRTX when using camera intrinsics variations."
                )
                camera_cfg.renderer_cfg = _to_newton_warp_renderer_cfg(camera_cfg)
            else:
                camera_cfg.renderer_cfg = _to_ovrtx_renderer_cfg(camera_cfg.renderer_cfg)
                if not self.use_tiled_camera:
                    camera_cfg.renderer_cfg.class_type = ResolvableString(
                        "isaaclab_arena.utils.untiled_ovrtx_renderer:UntiledOVRTXRenderer"
                    )
            # Both renderers read the world pose from camera data, including for cameras on moving links.
            camera_cfg.update_latest_camera_pose = True
        return rig


def _segmentation_settings(renderer_cfg: Any) -> dict[str, Any]:
    """Read the segmentation settings shared by the OVRTX and Newton Warp renderers."""
    return {
        "colorize_semantic_segmentation": getattr(renderer_cfg, "colorize_semantic_segmentation", True),
        "colorize_instance_segmentation": getattr(renderer_cfg, "colorize_instance_segmentation", True),
        "semantic_segmentation_mapping": getattr(renderer_cfg, "semantic_segmentation_mapping", {}),
    }


def _to_ovrtx_renderer_cfg(renderer_cfg: Any) -> Any:
    """Use the native OVRTX camera config, retaining existing OVRTX settings."""
    from isaaclab_ov.renderers import OVRTXRendererCfg

    if isinstance(renderer_cfg, OVRTXRendererCfg):
        return renderer_cfg
    return OVRTXRendererCfg(**_segmentation_settings(renderer_cfg))


def set_ovrtx_on_default_cameras(scene_cfg: Any) -> None:
    """Assign OVRTX to cameras that use the default renderer, including cameras added by callbacks."""
    for camera_cfg in vars(scene_cfg).values():
        if isinstance(camera_cfg, CameraCfg) and getattr(camera_cfg.renderer_cfg, "renderer_type", "default") in (
            "default",
            "auto_rtx",
            "isaac_rtx",
        ):
            camera_cfg.renderer_cfg = _to_ovrtx_renderer_cfg(camera_cfg.renderer_cfg)


def _to_newton_warp_renderer_cfg(camera_cfg: CameraCfg) -> Any:
    """Preserve the camera's common output settings when selecting Newton Warp."""
    from isaaclab_newton.renderers import NewtonWarpRendererCfg

    renderer_cfg = camera_cfg.renderer_cfg
    if isinstance(renderer_cfg, NewtonWarpRendererCfg):
        return renderer_cfg
    return NewtonWarpRendererCfg(
        semantic_filter=getattr(renderer_cfg, "semantic_filter", camera_cfg.semantic_filter),
        depth_clipping_behavior=getattr(renderer_cfg, "depth_clipping_behavior", camera_cfg.depth_clipping_behavior),
        **_segmentation_settings(renderer_cfg),
    )


def fit_image_size(height: int, width: int, max_height: int, max_width: int) -> tuple[int, int]:
    """Return the largest (height, width) with the same aspect ratio that fits inside the bounding box.

    Both dimensions are divided by the larger axis ratio and truncated to whole pixels, which matches the
    content area of an aspect-preserving resize-with-pad (such as tf.image.resize_with_pad) into that box.
    """
    assert height > 0 and width > 0, "camera dimensions must be greater than zero"
    assert max_height > 0 and max_width > 0, "bounding box dimensions must be greater than zero"
    ratio = max(height / max_height, width / max_width)
    return max(1, int(height / ratio)), max(1, int(width / ratio))


def batch_ovrtx_camera_observations(manager: ObservationManager, scene: InteractiveScene) -> None:
    """Refresh OVRTX cameras declared by active observation terms in one batch before a full observation."""
    cameras = {
        name: sensor
        for name, sensor in scene.sensors.items()
        if isinstance(sensor, Camera)
        and sensor.cfg.renderer_cfg.renderer_type == CameraRenderer.OVRTX
        and sensor.supports_batch_update
    }
    if len(cameras) < 2:
        return

    groups = manager.cfg if isinstance(manager.cfg, dict) else vars(manager.cfg)
    observed = {}
    for group_name, term_names in manager.active_terms.items():
        for term_name in term_names:
            term = getattr(groups[group_name], term_name)
            for param in term.params.values():
                if isinstance(param, SceneEntityCfg) and param.name in cameras:
                    observed[param.name] = cameras[param.name]
    if len(observed) < 2:
        return

    camera_batch = tuple(observed.values())
    compute = manager.compute

    def compute_with_camera_batch(update_history: bool = False):
        # Scene updates already advanced the sensor clocks during physics substeps.
        SensorBase.update_batch(camera_batch, 0.0)
        return compute(update_history=update_history)

    # TODO(qianl, 2026-12-15): Remove this wrapper when Lab's ObservationManager batches observed cameras.
    manager.compute = compute_with_camera_batch


def make_camera_observation_cfg(
    camera_cfg: Any,
    normalize: bool = False,
):
    """
    Build a configclass instance that adds one ObsTerm per selected camera.
    The SceneEntity name equals the camera field name plus the data type used in the Scene.
    For example, if the camera field name is "robot_pov_cam" and the data type is "rgb", the SceneEntity name will be "robot_pov_cam_rgb".
    We create a class which has a member pointing to another class which is based on the ObsGroup class.
    """

    # If they passed the class, instantiate it so we can read values
    if inspect.isclass(camera_cfg):
        camera_cfg = camera_cfg()

    if not is_dataclass(camera_cfg):
        raise TypeError("camera_cfg must be a dataclass/configclass class or instance")

    obs_fields = []
    for f in fields(camera_cfg):
        name = f.name
        cam = getattr(camera_cfg, name)
        # Skip non-camera fields
        if not isinstance(cam, CameraCfg):
            continue

        # Get modalities from the camera cfg (fallback to rgb)
        dtypes = getattr(cam, "data_types", None) or ["rgb"]
        # one ObsTerm per modality
        for dt in dtypes:
            field_name = f"{name}_{dt}"
            params = {"sensor_cfg": SceneEntityCfg(name), "normalize": normalize}
            if is_rgb_like(dt):
                image_func = mdp.image_rgb
                params["data_type"] = dt
            elif is_depth_like(dt):
                image_func = mdp.image_depth
                params["data_type"] = dt
            elif is_normals_like(dt):
                image_func = mdp.image_normals
            elif "segmentation" in dt:
                image_func = mdp.image_segmentation
                params["data_type"] = dt
            elif dt == "motion_vectors":
                image_func = camera_motion_vectors
            else:
                raise ValueError(f"Unsupported camera data type: {dt!r}")
            term = ObsTerm(
                func=image_func,
                params=params,
            )
            # Field name on ObservationsCfg: use the camera name (or add suffix if you like)
            obs_fields.append((field_name, ObsTerm, term))

    if not obs_fields:
        EmptyCameraObsCfg = make_configclass("EmptyCameraObsCfg", [], bases=(ObsGroup,))
        WrappedEmpty = make_configclass(
            "WrappedCameraObsCfg",
            [("camera_obs", EmptyCameraObsCfg, EmptyCameraObsCfg())],
            namespace={"EmptyCameraObsCfg": EmptyCameraObsCfg},
        )
        return WrappedEmpty()

    # Create the post init to be used in the observation class
    def post_init(self):
        self.enable_corruption = False
        self.concatenate_terms = False

    # Has to inherit from ObsGroup
    AutoCameraObsCfg = make_configclass(
        "AutoCameraObsCfg", obs_fields, bases=(ObsGroup,), namespace={"__post_init__": post_init}
    )

    # Now wrap the observation group in an observation class
    WrappedCameraObsCfg = make_configclass(
        "WrappedCameraObsCfg",
        [("camera_obs", AutoCameraObsCfg, AutoCameraObsCfg())],
        namespace={"AutoCameraObsCfg": AutoCameraObsCfg},
    )

    with suppress(Exception):
        AutoCameraObsCfg.__qualname__ = f"{WrappedCameraObsCfg.__name__}.AutoCameraObsCfg"

    return WrappedCameraObsCfg()


def camera_motion_vectors(
    env: Any,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("tiled_camera"),
    normalize: bool = True,  # noqa: ARG001
) -> torch.Tensor:
    """Return the camera's raw motion-vector output.

    Motion vectors have no normalization defined by Isaac Lab. Clone the sensor
    buffer to preserve the behavior of the removed generic ``mdp.image`` term.
    """
    return env.scene.sensors[sensor_cfg.name].data.output["motion_vectors"].clone()


def _resolve_lookat_pose(lookat_object: Asset) -> Pose | None:
    """Return a single world-frame pose for viewer targeting."""
    initial_pose = lookat_object.get_initial_pose()
    if initial_pose is None:
        return None
    if isinstance(initial_pose, PosePerEnv):
        return initial_pose.poses[0] if initial_pose.poses else None
    if isinstance(initial_pose, PoseRange):
        return initial_pose.get_midpoint()
    return initial_pose


def set_newton_viewer_origin(viewer: ViewerCfg, visualizers: list[BaseVisualizer], env_origins: torch.Tensor) -> None:
    """Place the task's environment-relative view in world coordinates for Newton viewports."""
    if viewer.origin_type != "env":
        return
    for visualizer in visualizers:
        cfg = visualizer.cfg
        if cfg.backend.visualizer_type != "newton":
            continue
        # Lab forwards the task view only when the visualizer has no explicit camera pose.
        if cfg.eye != tuple(viewer.eye) or cfg.lookat != tuple(viewer.lookat):
            continue
        t_W_E = env_origins[viewer.env_index].cpu().numpy()
        visualizer.set_camera_view(tuple(t_W_E + viewer.eye), tuple(t_W_E + viewer.lookat))


def get_viewer_cfg_look_at_object(lookat_object: Asset, offset: np.ndarray) -> ViewerCfg:
    """Create a viewer configuration that looks at a specific object with an offset.

    This function positions the viewport camera at a location offset from an object's
    initial position, while keeping the camera focused on the object itself.
    Returns a default ViewerCfg with standard positioning if the object has no initial pose set.

    Args:
        lookat_object: The asset to look at. The camera will target this object's
            initial pose position.
        offset: 3D offset vector (x, y, z) in meters from the object's position
            to place the camera. For example, offset=[1.0, 1.0, 1.0] places the
            camera 1 meter away in each direction from the object.

    Returns:
        ViewerCfg configured with the camera position and target.
        Default ViewerCfg with standard positioning if the object has no initial pose set.
    """
    initial_pose = _resolve_lookat_pose(lookat_object)
    if initial_pose is None:
        print(f"{lookat_object.name} has no initial pose set. Using default ViewerCfg.")
        return ViewerCfg()

    # TODO(cvolk): Add float coercion to Pose.__post_init__ so this conversion is unnecessary.
    # Ensure we only pass primitive Python floats (not NumPy scalars) into ViewerCfg,
    # since downstream config systems like Hydra/OmegaConf don't support np.float64.
    lookat = tuple(float(x) for x in initial_pose.position_xyz)
    camera_vec = np.array(lookat, dtype=float) + np.array(offset, dtype=float)
    camera_position = tuple(float(x) for x in camera_vec.tolist())
    return ViewerCfg(eye=camera_position, lookat=lookat, origin_type="env")
