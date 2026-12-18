# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Embodiment-configured observation selection for VLM policies."""

from __future__ import annotations

import numpy as np
import torch
from abc import ABC, abstractmethod
from scipy.spatial.transform import Rotation
from typing import Any

from isaaclab_arena.evaluation.episode_state import get_arena_world
from isaaclab_arena_vlm_agent.image_utils import extract_rgb_images_from_camera_observations
from isaaclab_arena_vlm_agent.pose_utils import poses_in_robot_roots, read_robot_root_poses_w

POLICY_OBSERVATION_GROUP = "policy"
"""Observation group containing the embodiment's named state terms."""

CAMERA_OBSERVATION_GROUP = "camera_obs"
"""Observation group containing camera images indexed by camera key."""


class VLMObservationAdapter(ABC):
    """Extract camera images and prompt values from environment observations."""

    @abstractmethod
    def extract_vlm_input_from_observation(
        self, env, observation, env_id: int
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Extract camera images and prompt values for one environment.

        Args:
            env: Arena environment, optionally gym-wrapped.
            observation: Current batched state and camera observations.
            env_id: Environment index to prepare the request for.

        Returns:
            HWC RGB images indexed by camera name and JSON-serializable prompt values.
        """


class StateObservationAdapter(VLMObservationAdapter):
    """Include named robot state and command-body poses for one environment."""

    def extract_robot_state(self, env, observation, env_id: int) -> dict:
        """Copy active state terms and command-body poses for one environment.

        Args:
            env: Arena environment, optionally gym-wrapped.
            observation: Named policy observation tensors with environment as the first dimension.
            env_id: Environment index within the batched observations.

        Returns:
            Named policy terms and root-relative command-body poses. The MDP2 joint
            controller supplies no command-body poses, so its pose mapping is empty.
        """
        base = env.unwrapped
        state = {}
        if hasattr(base, "mdp"):
            terms = observation.get(POLICY_OBSERVATION_GROUP)
            assert isinstance(terms, dict), "State modality requires named policy observations"
            return {
                "policy": {name: values[env_id].detach().cpu().tolist() for name, values in terms.items()},
                "command_body_poses": {},
            }
        manager = base.observation_manager
        assert POLICY_OBSERVATION_GROUP in manager.active_terms, "State modality requires policy observations"
        assert not manager.group_obs_concatenate[
            POLICY_OBSERVATION_GROUP
        ], "State modality requires unconcatenated policy observations"
        # Callbacks can change the built environment independently of the embodiment configuration.
        for key in manager.active_terms[POLICY_OBSERVATION_GROUP]:
            batch = observation[POLICY_OBSERVATION_GROUP][key]
            assert batch.ndim >= 1 and batch.shape[0] == base.num_envs, "Expected one state entry per environment"
            state[key] = batch[env_id].detach().cpu().tolist()
        poses = {}
        for name in base.action_manager.active_terms:
            cfg = base.action_manager.get_term(name).cfg
            if not getattr(cfg, "body_name", None):
                continue
            asset_name, body_name = cfg.asset_name, cfg.body_name
            # T_R_E maps the configured command body E into its articulation root frame R.
            T_R_E = base.arena_world.get_body_pose_in_root(asset_name, body_name)
            assert T_R_E.shape == (base.num_envs, 7), "Expected one root-relative body pose per environment"
            pose = T_R_E[env_id].detach().cpu().tolist()
            poses[name] = {
                "asset_name": asset_name,
                "body_name": body_name,
                "position_root_m": pose[:3],
                "quaternion_root_xyzw": pose[3:],
            }
        return {"policy": state, "command_body_poses": poses}

    def extract_vlm_input_from_observation(self, env, observation, env_id: int):
        """Return the selected environment's state as prompt values."""
        return {}, self.extract_robot_state(env, observation, env_id)


class ImageObservationAdapter(VLMObservationAdapter):
    """Include RGB views and calibration from the live environment."""

    def extract_vlm_input_from_observation(self, env, observation, env_id: int):
        """Return RGB views and optical-frame camera calibration for one environment."""
        sensors = _rgb_camera_sensors(env.unwrapped)
        assert sensors, "RGB modality requires at least one configured RGB observation"
        images = extract_rgb_images_from_camera_observations(
            observation[CAMERA_OBSERVATION_GROUP], tuple(sensors), env_id
        )
        return images, {"camera_geometry": _extract_camera_geometry(env, images, env_id)}


class ImageStateObservationAdapter(VLMObservationAdapter):
    """Include robot state followed by current RGB camera views."""

    def __init__(self):
        self.state_adapter = StateObservationAdapter()
        self.image_adapter = ImageObservationAdapter()

    def extract_vlm_input_from_observation(self, env, observation, env_id: int):
        """Return state and RGB views for the selected environment."""
        _, state = self.state_adapter.extract_vlm_input_from_observation(env, observation, env_id)
        images, geometry = self.image_adapter.extract_vlm_input_from_observation(env, observation, env_id)
        return images, {**state, **geometry}


def _rgb_camera_sensors(base) -> dict[str, str]:
    """Find each RGB observation's calibration even when its name differs from the sensor name.

    MDP2 binds the image input to a scene entity. Manager terms identify the sensor
    through their sensor configuration.
    """
    if hasattr(base, "mdp"):
        from isaaclab_experimental import mdp2

        group = base.cfg.task.observations.get(CAMERA_OBSERVATION_GROUP)
        terms = group.terms if isinstance(group, mdp2.ObservationGroup) else group
        sensors = {}
        for name, term in (terms or {}).items():
            image = term.inputs.get("image") if term else None
            if getattr(image, "field", None) == "rgb":
                sensors[name] = image.entity
        return sensors

    camera_cfg = getattr(base.cfg.observations, CAMERA_OBSERVATION_GROUP, None)
    assert camera_cfg is not None, "RGB modality requires camera observations; enable the embodiment's cameras"
    return {
        name: term.params["sensor_cfg"].name
        for name, term in vars(camera_cfg).items()
        if hasattr(term, "func") and term.params.get("data_type") == "rgb"
    }


def _extract_camera_geometry(env, images: dict[str, np.ndarray], env_id: int) -> dict[str, dict[str, Any]]:
    """Read camera intrinsics and optical-frame poses for the selected RGB views.

    Args:
        env: Arena environment, optionally gym-wrapped, with live camera sensors.
        images: HWC RGB images indexed by their observation term names.
        env_id: Environment index whose camera calibration is requested.

    Returns:
        Calibration by observation term, with world and robot-root poses using XYZW quaternions.
    """
    base = env.unwrapped
    sensors = _rgb_camera_sensors(base)
    roots = read_robot_root_poses_w(env, env_id)
    geometry = {}
    for key, image in images.items():
        sensor = base.scene[sensors[key]]
        # C is the optical frame (+X right, +Y down, +Z forward).
        t_W_C, q_W_C = _read_mounted_camera_pose_w(env, sensor.cfg, env_id)
        intrinsics = sensor.data.intrinsic_matrices.torch[env_id]
        geometry[key] = {
            "image_size_px": [image.shape[1], image.shape[0]],
            "intrinsic_matrix": intrinsics.detach().cpu().tolist(),
            "optical_frame": "x_right_y_down_z_forward",
            "position_world_m": t_W_C.tolist(),
            "quaternion_world_xyzw": q_W_C.tolist(),
            "poses_in_robot_roots": poses_in_robot_roots(roots, t_W_C, q_W_C),
        }
    return geometry


def _read_mounted_camera_pose_w(env, camera_cfg, env_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Compose a camera's parent-link pose with its mount offset.

    Camera extrinsics variations perturb the rendered view but not this nominal calibration.

    Args:
        env: Arena evaluation environment.
        camera_cfg: Camera configuration whose prim is a direct child of an articulation link.
        env_id: Environment index whose camera pose is requested.

    Returns:
        World position in meters and XYZW optical-frame (+X right, +Y down, +Z forward) quaternion.
    """
    from isaaclab.utils.math import convert_camera_frame_orientation_convention

    # B is the parent link and C is the optical frame.
    parent_path, _ = camera_cfg.prim_path.rsplit("/", 1)
    asset_names = [
        name
        for name, articulation in env.unwrapped.scene.articulations.items()
        if parent_path.startswith(f"{articulation.cfg.prim_path}/")
    ]
    assert len(asset_names) == 1, f"Expected one articulation mounting camera '{camera_cfg.prim_path}'"
    body_name = parent_path.rsplit("/", 1)[1]
    T_W_B = get_arena_world(env).get_body_pose_w(asset_names[0], body_name)[env_id].detach().cpu().numpy()
    offset = camera_cfg.offset
    q_B_C = convert_camera_frame_orientation_convention(
        torch.tensor(offset.rot, dtype=torch.float64), origin=offset.convention, target="ros"
    )
    rotation_W_B = Rotation.from_quat(T_W_B[3:])
    t_W_C = rotation_W_B.apply(offset.pos) + T_W_B[:3]
    q_W_C = (rotation_W_B * Rotation.from_quat(q_B_C.numpy())).as_quat()
    return t_W_C, q_W_C
