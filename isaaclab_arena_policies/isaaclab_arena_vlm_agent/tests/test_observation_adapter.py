# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Verify embodiment-based state and image selection without robot-specific field names."""

import gymnasium as gym
import numpy as np
import torch
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from isaaclab_arena_vlm_agent.object_pose_adapter import ObjectPoseObservationAdapter
from isaaclab_arena_vlm_agent.observation_adapter import (
    ImageObservationAdapter,
    ImageStateObservationAdapter,
    StateObservationAdapter,
    VLMObservationAdapter,
)
from isaaclab_arena_vlm_agent.tests.fake_scene import FakeScene, make_mounted_camera


def _inputs():
    state_cfg = SimpleNamespace(
        concatenate_terms=False,
        left_joints=SimpleNamespace(func=Mock()),
        right_joints=SimpleNamespace(func=Mock()),
        disabled_term=None,
    )
    camera_cfg = SimpleNamespace(
        head_color=SimpleNamespace(
            func=Mock(), params={"data_type": "rgb", "sensor_cfg": SimpleNamespace(name="camera_sensor")}
        ),
        hand_color=SimpleNamespace(
            func=Mock(), params={"data_type": "rgb", "sensor_cfg": SimpleNamespace(name="camera_sensor")}
        ),
        head_depth=SimpleNamespace(func=Mock(), params={"data_type": "distance_to_image_plane"}),
    )
    action_cfg = SimpleNamespace(
        left_target=SimpleNamespace(asset_name="left_robot", body_name="left_tool"),
        right_target=SimpleNamespace(asset_name="right_robot", body_name="right_tool"),
        joints=SimpleNamespace(asset_name="torso"),
    )
    embodiment = SimpleNamespace(
        get_observation_cfg=Mock(return_value=SimpleNamespace(policy=state_cfg, camera_obs=camera_cfg)),
        get_action_cfg=Mock(return_value=action_cfg),
    )

    def get_pose(asset_name, body_name):
        x = 1.0 if asset_name == "left_robot" else 2.0
        return torch.tensor([[x, 0, 0, 0, 0, 0, 1], [x + 10, 0, 0, 0, 0, 0, 1]])

    world = SimpleNamespace(
        get_body_pose_in_root=Mock(side_effect=get_pose),
        get_pose_w=Mock(return_value=torch.tensor([[0, 0, 0, 0, 0, 0, 1.0], [10, 0, 0, 0, 0, 2**-0.5, 2**-0.5]])),
        # Camera mount link poses; the identity ROS offset places the optical frame at the link.
        get_body_pose_w=Mock(return_value=torch.tensor([[1.0, 2.0, 3.0, 0, 0, 0, 1], [10.0, 2.0, 3.0, 0, 0, 1, 0]])),
    )
    scene = FakeScene(
        camera_sensor=make_mounted_camera(torch.tensor([[[4.0, 0.0, 4.0], [0.0, 4.0, 2.0], [0.0, 0.0, 1.0]]] * 2))
    )
    env = SimpleNamespace(
        unwrapped=SimpleNamespace(
            num_envs=2,
            cfg=SimpleNamespace(observations=embodiment.get_observation_cfg()),
            scene=scene,
            arena_world=world,
            observation_manager=SimpleNamespace(
                active_terms={"policy": ["left_joints", "right_joints"]}, group_obs_concatenate={"policy": False}
            ),
            action_manager=SimpleNamespace(
                active_terms=list(vars(action_cfg)),
                get_term=lambda name: SimpleNamespace(cfg=getattr(action_cfg, name)),
            ),
        )
    )
    observation = {
        "policy": {
            "left_joints": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            "right_joints": torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
            "task_only_term": torch.ones(2, 3),
        },
        "camera_obs": {
            "head_color": torch.zeros(2, 4, 8, 3, dtype=torch.uint8),
            "hand_color": torch.full((2, 8, 4, 3), 255, dtype=torch.uint8),
        },
    }
    return embodiment, env, observation


@pytest.mark.parametrize(
    "adapter_type,include_state,include_images",
    [
        (StateObservationAdapter, True, False),
        (ImageObservationAdapter, False, True),
        (ImageStateObservationAdapter, True, True),
    ],
)
def test_selects_only_requested_modalities_and_configured_terms(adapter_type, include_state, include_images):
    embodiment, env, observation = _inputs()
    if not include_state:
        del observation["policy"]
        embodiment.get_observation_cfg.return_value.policy = None
    if not include_images:
        del observation["camera_obs"]
        embodiment.get_observation_cfg.return_value.camera_obs = None
    adapter = adapter_type()
    images, state = adapter.extract_vlm_input_from_observation(env, observation, 1)
    if include_state:
        assert state["policy"] == {"left_joints": [3.0, 4.0], "right_joints": [7.0, 8.0]}
        assert set(state["command_body_poses"]) == {"left_target", "right_target"}
        assert state["command_body_poses"]["left_target"]["position_root_m"] == [11.0, 0.0, 0.0]
        assert state["command_body_poses"]["right_target"]["position_root_m"] == [12.0, 0.0, 0.0]
        env.unwrapped.arena_world.get_body_pose_in_root.assert_any_call("left_robot", "left_tool")
        env.unwrapped.arena_world.get_body_pose_in_root.assert_any_call("right_robot", "right_tool")
    else:
        embodiment.get_action_cfg.assert_not_called()
        env.unwrapped.arena_world.get_body_pose_in_root.assert_not_called()
    if include_images:
        assert list(images) == ["head_color", "hand_color"]
        assert images["head_color"].shape == (4, 8, 3)
        assert images["hand_color"].shape == (8, 4, 3)
    else:
        assert images == {}
    if include_images:
        assert set(state["camera_geometry"]) == set(images)


def test_mdp2_named_state_and_rgb_calibration_through_wrapper():
    from isaaclab_experimental import mdp2

    _, source, observation = _inputs()
    base = gym.Env()
    base.mdp = SimpleNamespace()
    base.scene = source.unwrapped.scene
    camera = mdp2.Entity("camera_sensor")
    group = mdp2.ObservationGroup(
        terms={
            "head_color": SimpleNamespace(inputs={"image": camera.rgb}),
            "head_depth": SimpleNamespace(inputs={"image": camera.depth}),
        },
        concatenate=False,
    )
    base.cfg = SimpleNamespace(task=mdp2.TaskCfg(observations={"camera_obs": group}))
    evaluation = gym.Wrapper(base)
    evaluation.arena_world = source.unwrapped.arena_world
    env = gym.Wrapper(evaluation)

    images, state = ImageStateObservationAdapter().extract_vlm_input_from_observation(env, observation, 1)
    assert state["policy"] == {key: value[1].tolist() for key, value in observation["policy"].items()}
    assert state["command_body_poses"] == {}
    assert list(images) == ["head_color"]
    geometry = state["camera_geometry"]["head_color"]
    assert geometry["position_world_m"] == [10.0, 2.0, 3.0]
    assert list(geometry["poses_in_robot_roots"]) == ["robot"]
    evaluation.arena_world.get_pose_w.assert_called_once_with("robot")
    with pytest.raises(AssertionError, match="named policy observations"):
        StateObservationAdapter().extract_robot_state(env, {"policy": torch.zeros(2, 3)}, 1)


def test_joint_only_state_does_not_require_command_body_queries():
    embodiment, env, observation = _inputs()
    env.unwrapped.action_manager.active_terms = ["joints"]
    adapter = StateObservationAdapter()
    state = adapter.extract_robot_state(env, observation, 0)
    assert state["command_body_poses"] == {}
    assert state["policy"]["right_joints"] == [5.0, 6.0]
    env.unwrapped.arena_world.get_body_pose_in_root.assert_not_called()


def test_state_modality_requires_named_observation_terms():
    _, env, observation = _inputs()
    env.unwrapped.observation_manager.group_obs_concatenate["policy"] = True
    with pytest.raises(AssertionError, match="unconcatenated"):
        StateObservationAdapter().extract_robot_state(env, observation, 0)


def test_rgb_modality_requires_configured_rgb_views():
    embodiment, env, observation = _inputs()
    camera_cfg = embodiment.get_observation_cfg.return_value.camera_obs
    del camera_cfg.head_color
    del camera_cfg.hand_color
    with pytest.raises(AssertionError, match="configured RGB"):
        ImageObservationAdapter().extract_vlm_input_from_observation(env, observation, 0)


def test_observation_base_requires_a_modality_implementation():
    with pytest.raises(TypeError, match="extract_vlm_input_from_observation"):
        VLMObservationAdapter()


def test_state_uses_live_managers_after_environment_configuration_changes():
    embodiment, env, observation = _inputs()
    adapter = ImageStateObservationAdapter()
    env.unwrapped.observation_manager.active_terms["policy"] = ["task_only_term"]
    env.unwrapped.action_manager.active_terms = ["new_arm"]
    env.unwrapped.action_manager.get_term = lambda name: SimpleNamespace(
        cfg=SimpleNamespace(asset_name="new_robot", body_name="new_tool")
    )
    _, state = adapter.extract_vlm_input_from_observation(env, observation, 0)
    assert state["policy"] == {"task_only_term": [1.0, 1.0, 1.0]}
    assert set(state["command_body_poses"]) == {"new_arm"}
    env.unwrapped.arena_world.get_body_pose_in_root.assert_called_once_with("new_robot", "new_tool")


def test_camera_optical_pose_uses_selected_environment_and_refreshes():
    _, env, observation = _inputs()
    adapter = ImageObservationAdapter()
    _, values = adapter.extract_vlm_input_from_observation(env, observation, 1)
    camera = values["camera_geometry"]["head_color"]
    assert camera["image_size_px"] == [8, 4]
    assert camera["quaternion_world_xyzw"] == [0.0, 0.0, 1.0, 0.0]
    pose = camera["poses_in_robot_roots"]["left_robot"]
    np.testing.assert_allclose(pose["position_root_m"], [2, 0, 3], atol=1e-6)
    np.testing.assert_allclose(pose["quaternion_root_xyzw"], [0, 0, 2**-0.5, 2**-0.5], atol=1e-6)
    env.unwrapped.arena_world.get_body_pose_w.return_value[1, 1] += 1
    _, values = adapter.extract_vlm_input_from_observation(env, observation, 1)
    np.testing.assert_allclose(
        values["camera_geometry"]["head_color"]["poses_in_robot_roots"]["left_robot"]["position_root_m"],
        [3, 0, 3],
        atol=1e-6,
    )
    _, values = adapter.extract_vlm_input_from_observation(env, observation, 0)
    assert values["camera_geometry"]["head_color"]["position_world_m"] == [1.0, 2.0, 3.0]


def test_camera_pose_composes_mount_link_and_offset():
    from scipy.spatial.transform import Rotation

    _, env, observation = _inputs()
    # The mount link sits at (1, 0, 0) and is yawed 90 degrees about world +Z.
    env.unwrapped.arena_world.get_body_pose_w.return_value = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0, 0.0, 2**-0.5, 2**-0.5]] * 2
    )
    env.unwrapped.scene["camera_sensor"].cfg.offset = SimpleNamespace(
        pos=(0.1, 0.0, 0.2), rot=(0.0, 0.0, 0.0, 1.0), convention="opengl"
    )
    _, values = ImageObservationAdapter().extract_vlm_input_from_observation(env, observation, 0)
    camera = values["camera_geometry"]["head_color"]
    env.unwrapped.arena_world.get_body_pose_w.assert_called_with("robot", "mount_link")
    np.testing.assert_allclose(camera["position_world_m"], [1.0, 0.1, 0.2], atol=1e-6)
    # An identity OpenGL camera looks along the link's -Z with image down along the link's -Y.
    rotation_W_C = Rotation.from_quat(camera["quaternion_world_xyzw"])
    np.testing.assert_allclose(rotation_W_C.apply([0, 0, 1]), [0, 0, -1], atol=1e-6)
    np.testing.assert_allclose(rotation_W_C.apply([0, 1, 0]), [1, 0, 0], atol=1e-6)


def test_camera_selection_follows_live_configuration_changes():
    _, env, observation = _inputs()
    adapter = ImageObservationAdapter()
    images, _ = adapter.extract_vlm_input_from_observation(env, observation, 0)
    assert set(images) == {"head_color", "hand_color"}
    cfg = env.unwrapped.cfg.observations.camera_obs
    cfg.new_color = cfg.head_color
    del cfg.head_color
    del cfg.hand_color
    observation["camera_obs"] = {"new_color": observation["camera_obs"]["head_color"]}
    images, values = adapter.extract_vlm_input_from_observation(env, observation, 0)
    assert set(images) == set(values["camera_geometry"]) == {"new_color"}


def test_object_poses_are_added_in_each_robot_root_frame():
    _, env, observation = _inputs()
    T_W_O = torch.tensor([[0.0, 0.0, 0.0, 0, 0, 0, 1], [10.0, 3.0, 1.0, 0, 0, 2**-0.5, 2**-0.5]])
    world_poses = {"gear": T_W_O}
    root_pose_w = env.unwrapped.arena_world.get_pose_w.return_value
    env.unwrapped.arena_world.get_pose_w = Mock(side_effect=lambda key: world_poses.get(key, root_pose_w))
    inner = ImageStateObservationAdapter()
    adapter = ObjectPoseObservationAdapter(inner, ["gear"])
    images, values = adapter.extract_vlm_input_from_observation(env, observation, 1)
    _, inner_values = inner.extract_vlm_input_from_observation(env, observation, 1)
    assert list(images) == ["head_color", "hand_color"]
    assert {key: value for key, value in values.items() if key != "object_poses"} == inner_values
    poses = values["object_poses"]["gear"]["poses_in_robot_roots"]
    assert set(poses) == {"left_robot", "right_robot", "torso"}
    # Root 1 sits at (10, 0, 0) yawed 90 degrees, so a world +Y offset of 3 is a root +X offset of 3.
    np.testing.assert_allclose(poses["left_robot"]["position_root_m"], [3, 0, 1], atol=1e-6)
    np.testing.assert_allclose(poses["left_robot"]["quaternion_root_xyzw"], [0, 0, 0, 1], atol=1e-6)
