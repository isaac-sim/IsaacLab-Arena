# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check registered policy construction, execution strategies, and client ownership."""

import torch
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from isaaclab_arena_vlm_agent import droid_adapter, vlm_agent_policy
from isaaclab_arena_vlm_agent.absolute_action_adapter import AbsoluteChunkActionAdapter
from isaaclab_arena_vlm_agent.command_indices import AbsoluteCommandIndices, GripperCommandIndex, PoseCommandIndices
from isaaclab_arena_vlm_agent.tests.fake_scene import FakeScene, make_mounted_camera
from isaaclab_arena_vlm_agent.vlm_agent_policy import VLMChunkPolicy, VLMChunkPolicyCfg, VLMGoalPolicy, VLMGoalPolicyCfg

POLICIES = [
    (VLMChunkPolicy, VLMChunkPolicyCfg),
    (VLMGoalPolicy, VLMGoalPolicyCfg),
]


@pytest.fixture(autouse=True)
def gripper_measurements(monkeypatch):
    gripper = SimpleNamespace(
        get_closing_error_m=lambda env: torch.zeros(2),
        get_opening_width_m=lambda world: torch.zeros(2),
    )
    monkeypatch.setattr(droid_adapter, "_make_gripper", lambda: gripper)


def _config(cfg_type, modality="image_state"):
    options = {"max_steps_per_goal": 2} if cfg_type is VLMGoalPolicyCfg else {}
    if cfg_type is VLMChunkPolicyCfg:
        options["chunk_size"] = 2
    # Serial requests keep the mocked replies in environment order.
    cfg = cfg_type(
        system_prompt="Return absolute targets.",
        endpoint="internal",
        model="test-model",
        max_concurrent_requests=1,
        **options,
    )
    cfg.observation_modality = modality
    return cfg


@pytest.mark.parametrize("policy_type,cfg_type", POLICIES)
def test_camera_resolution_uses_endpoint_image_limit(policy_type, cfg_type):
    config = _config(cfg_type)
    config.image_max_width_or_height = 512
    assert policy_type.default_image_size(config) == (512, 512)


@pytest.mark.parametrize("policy_type,cfg_type", POLICIES)
@pytest.mark.parametrize("modality", ["image", "state", "image_state"])
def test_configured_execution_and_partial_reset(monkeypatch, policy_type, cfg_type, modality):
    backend = Mock()
    replies = []
    for x in (1.0, 3.0, 5.0, 7.0):
        command = {"values": [x, 0, 0, 0, 0, 0, 1, 0]}
        if policy_type is VLMChunkPolicy:
            command = {"commands": [command, {"values": [x + 1, 0, 0, 0, 0, 0, 1, 0]}]}
        replies.append(command)
    backend.infer.side_effect = replies
    constructor = Mock(return_value=backend)
    monkeypatch.setattr(vlm_agent_policy, "InferenceBackend", constructor)
    indices = AbsoluteCommandIndices(
        8,
        (PoseCommandIndices(slice(0, 7), "robot", "base_link"),),
        (),
        (GripperCommandIndex(7, "gripper_action", 0.0, 1.0),),
    )
    for module in ("absolute_action_adapter", "pose_target_motion_generator"):
        monkeypatch.setattr(f"isaaclab_arena_vlm_agent.{module}.read_absolute_command_indices", lambda env: indices)
    observation_cfg = SimpleNamespace(
        camera_obs=SimpleNamespace(
            live_camera=SimpleNamespace(
                func=Mock(), params={"data_type": "rgb", "sensor_cfg": SimpleNamespace(name="sensor")}
            )
        )
    )
    env = SimpleNamespace(
        unwrapped=SimpleNamespace(
            num_envs=2,
            device="cpu",
            scene=FakeScene(sensor=make_mounted_camera(torch.eye(3).repeat(2, 1, 1))),
            arena_world=SimpleNamespace(
                get_body_pose_in_root=lambda *args: torch.tensor([[0, 0, 0, 0, 0, 0, 1.0]] * 2),
                get_body_pose_w=lambda *args: torch.tensor([[0, 0, 0, 0, 0, 0, 1.0]] * 2),
            ),
            cfg=SimpleNamespace(observations=observation_cfg),
            observation_manager=SimpleNamespace(
                active_terms={"policy": ["joint_pos"]}, group_obs_concatenate={"policy": False}
            ),
            action_manager=SimpleNamespace(active_terms=[], total_action_dim=8, action=torch.zeros(2, 8)),
            episode_length_buf=torch.zeros(2, dtype=torch.long),
            active_episode_mask=torch.ones(2, dtype=torch.bool),
        )
    )
    observations = {
        "policy": {"joint_pos": torch.zeros(2, 1)},
        "camera_obs": {"live_camera": torch.zeros(2, 4, 4, 3, dtype=torch.uint8)},
    }
    policy = policy_type(_config(cfg_type, modality))
    policy.reset()
    policy.set_task_description("Move the robot")
    torch.testing.assert_close(policy.get_action(env, observations)[:, 0], torch.tensor([1.0, 3.0]))
    content = backend.infer.call_args.args[0].messages[1]["content"]
    assert any(item["type"] == "image_url" for item in content) == (modality != "state")
    assert any('"joint_pos"' in item.get("text", "") for item in content) == (modality != "image")
    assert backend.infer.call_args.args[0].messages[0]["content"] == "Return absolute targets."
    policy.reset(torch.tensor([0]))
    expected_second = {VLMChunkPolicy: 4.0, VLMGoalPolicy: 3.0}[policy_type]
    torch.testing.assert_close(policy.get_action(env, observations)[:, 0], torch.tensor([5.0, expected_second]))
    assert backend.infer.call_count == 3
    if policy_type is VLMGoalPolicy:
        # Only env 1 has exhausted the two-step goal budget after the partial reset.
        torch.testing.assert_close(policy.get_action(env, observations)[:, 0], torch.tensor([5.0, 7.0]))
        assert backend.infer.call_count == 4
    # Completed episode slots must not consume requests or commands while other slots run.
    held_actions = torch.stack([policy._last_actions[i] for i in range(2)])
    env.unwrapped.active_episode_mask = torch.tensor([False, True])
    policy.reset(torch.tensor([1]))
    command = {"values": [9.0, 0, 0, 0, 0, 0, 1, 0]}
    reply = {"commands": [command, command]} if policy_type is VLMChunkPolicy else command
    backend.infer.side_effect = [reply]
    calls_before = backend.infer.call_count
    actions = policy.get_action(env, observations)
    torch.testing.assert_close(actions[0], held_actions[0])
    assert actions[1, 0] == 9.0
    assert backend.infer.call_count == calls_before + 1
    held_actions = actions.clone()
    env.unwrapped.active_episode_mask = torch.tensor([False, False])
    calls_before = backend.infer.call_count
    for _ in range(4):
        torch.testing.assert_close(policy.get_action(env, observations), held_actions)
    assert backend.infer.call_count == calls_before
    policy.reset(torch.tensor([0]))
    assert set(policy._last_actions) == {1}
    policy.reset()
    assert not policy._last_actions
    assert constructor.call_args.kwargs["model"] == "test-model"
    policy.close()
    backend.client.close.assert_called_once()


@pytest.mark.parametrize("policy_type,cfg_type", POLICIES)
def test_policy_closes_injected_backend(monkeypatch, policy_type, cfg_type):
    constructor = Mock()
    monkeypatch.setattr(vlm_agent_policy, "InferenceBackend", constructor)
    backend = Mock()
    policy = policy_type(_config(cfg_type), inference_backend=backend)
    policy.close()
    constructor.assert_not_called()
    backend.client.close.assert_called_once()


@pytest.mark.parametrize("policy_type,cfg_type", POLICIES)
def test_invalid_adapter_rejected_before_client_creation(monkeypatch, policy_type, cfg_type):
    constructor = Mock()
    monkeypatch.setattr(vlm_agent_policy, "InferenceBackend", constructor)
    cfg = _config(cfg_type)
    adapter = AbsoluteChunkActionAdapter(1) if policy_type is not VLMChunkPolicy else Mock()
    with pytest.raises(AssertionError):
        policy_type(cfg, action_adapter=adapter)
    constructor.assert_not_called()


def test_invalid_schema_rejected_before_client_creation(monkeypatch):
    constructor = Mock()
    monkeypatch.setattr(vlm_agent_policy, "InferenceBackend", constructor)
    monkeypatch.setattr(vlm_agent_policy, "build_strict_schema", Mock(side_effect=RuntimeError("invalid schema")))
    with pytest.raises(RuntimeError, match="invalid schema"):
        VLMChunkPolicy(_config(VLMChunkPolicyCfg))
    constructor.assert_not_called()


@pytest.mark.parametrize("policy_type,cfg_type", POLICIES)
def test_example_yaml_policy_selectors_and_round_trip(monkeypatch, tmp_path, policy_type, cfg_type):
    from isaaclab_arena.assets import registries
    from isaaclab_arena.evaluation import arena_experiment_config_loader as loader
    from isaaclab_arena.hydra.typed_experiment_serializer import serialize_arena_experiment_to_yaml
    from isaaclab_arena_environments.pick_and_place_maple_table_environment import PickAndPlaceMapleTableEnvironmentCfg

    monkeypatch.setattr(registries, "ensure_assets_registered", lambda: None)
    monkeypatch.setattr(
        loader,
        "_registered_environment_cfg_types",
        lambda: {"pick_and_place_maple_table": PickAndPlaceMapleTableEnvironmentCfg},
    )
    class_path = f"isaaclab_arena_vlm_agent.vlm_agent_policy.{policy_type.__name__}"
    for selector in (policy_type.name, class_path):
        assert loader._resolve_policy_cfg_type_from_name_or_class_path(selector) is cfg_type
    root = Path(__file__).resolve().parents[3]
    run_name = f"droid_pnp_{policy_type.name}"
    overrides = []
    if policy_type is VLMGoalPolicy:
        overrides = [f"runs.{run_name}.policy.max_steps_per_goal=5"]
    elif policy_type is VLMChunkPolicy:
        overrides = [f"runs.{run_name}.policy.chunk_size=2"]
    experiment = loader.load_arena_experiment_from_config_file(
        root / f"isaaclab_arena_environments/experiment_configs/{run_name}_experiment.yaml",
        device="cpu",
        overrides=overrides,
    )
    assert set(experiment.runs) == {run_name}
    run = experiment.runs[run_name]
    assert isinstance(run.policy, cfg_type)
    assert run.policy.endpoint == "internal" and run.policy.model == "openai/openai/gpt-6-astra"
    assert run.environment_builder.device == "cpu"
    assert registries.PolicyRegistry().get_policy_type_for_cfg(run.policy) is policy_type
    if policy_type is VLMGoalPolicy:
        assert run.policy.max_steps_per_goal == 5
    elif policy_type is VLMChunkPolicy:
        assert run.policy.chunk_size == 2
    round_trip_path = tmp_path / "experiment.yaml"
    round_trip_path.write_text(serialize_arena_experiment_to_yaml(experiment))
    restored = loader.load_arena_experiment_from_config_file(round_trip_path, device="cpu")
    assert restored == experiment


def test_example_yaml_without_endpoint_fails_to_load(monkeypatch, tmp_path):
    from isaaclab_arena.assets import registries
    from isaaclab_arena.evaluation import arena_experiment_config_loader as loader
    from isaaclab_arena_environments.pick_and_place_maple_table_environment import PickAndPlaceMapleTableEnvironmentCfg

    monkeypatch.setattr(registries, "ensure_assets_registered", lambda: None)
    monkeypatch.setattr(
        loader,
        "_registered_environment_cfg_types",
        lambda: {"pick_and_place_maple_table": PickAndPlaceMapleTableEnvironmentCfg},
    )
    root = Path(__file__).resolve().parents[3]
    config_text = (
        root / "isaaclab_arena_environments/experiment_configs/droid_pnp_vlm_goal_experiment.yaml"
    ).read_text()
    config_lines = [line for line in config_text.splitlines() if not line.strip().startswith("endpoint:")]
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text("\n".join(config_lines))
    with pytest.raises(ValueError, match="missing mandatory value: endpoint"):
        loader.load_arena_experiment_from_config_file(config_path, device="cpu")


@pytest.mark.parametrize("policy_type,cfg_type", POLICIES)
def test_preset_supplies_prompt_and_strategy(monkeypatch, policy_type, cfg_type):
    monkeypatch.setattr(vlm_agent_policy, "InferenceBackend", Mock())
    cfg = _config(cfg_type)
    cfg.system_prompt = None
    policy = policy_type(cfg)
    assert "base_link" in policy._system_prompt
    if policy_type is VLMChunkPolicy:
        assert "exactly 2 commands" in policy._system_prompt
        assert "keep commanding 1" not in policy._system_prompt
        assert policy.action_adapter.chunk_size == 2
        single_step_prompt = droid_adapter.DroidVLMAdapter().get_system_prompt(
            droid_adapter._DroidChunkActionAdapter(1)
        )
        assert f"{droid_adapter.GRASP_POINT_OFFSET_M} m" in single_step_prompt
        assert "keep commanding 1" in single_step_prompt
    else:
        assert f"{droid_adapter.GRASP_POINT_OFFSET_M} m" in policy._system_prompt
        assert "Return one goal" in policy._system_prompt
        assert "previous_goal" in policy._system_prompt
        assert "gripper_action" in policy.action_adapter.motion_generator.grippers
    policy.close()


@pytest.mark.parametrize(
    "options", [{"vlm_embodiment_adapter": "unknown"}, {"observation_modality": "unknown"}, {"chunk_size": 0}]
)
def test_invalid_flat_settings(options):
    with pytest.raises((AssertionError, ValueError)):
        VLMChunkPolicyCfg(**{"chunk_size": 2, "endpoint": "internal", "model": "test-model", **options})


@pytest.mark.parametrize("class_name", ["VLMChunkPolicy", "VLMGoalPolicy"])
def test_policy_class_path_loads_in_fresh_process(class_name):
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from isaaclab_arena.evaluation.arena_experiment_config_loader "
                "import _resolve_policy_cfg_type_from_name_or_class_path as resolve; "
                "assert 'isaaclab_arena_vlm_agent.vlm_agent_policy' not in sys.modules; "
                f"cfg = resolve('isaaclab_arena_vlm_agent.vlm_agent_policy.{class_name}'); "
                "assert cfg.__module__ == 'isaaclab_arena_vlm_agent.vlm_agent_policy'"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_chunk_size_is_required():
    with pytest.raises(TypeError, match="chunk_size"):
        VLMChunkPolicyCfg()


@pytest.mark.parametrize("policy_type,cfg_type", POLICIES)
@pytest.mark.parametrize("layout", ["joints", "wrong_body", "wrong_asset", "gripper_first", "signed_gripper"])
def test_droid_preset_rejects_incompatible_controller_before_inference(monkeypatch, policy_type, cfg_type, layout):
    from dataclasses import replace

    indices = AbsoluteCommandIndices(
        8,
        (PoseCommandIndices(slice(0, 7), "robot", "base_link"),),
        (),
        (GripperCommandIndex(7, "gripper_action", 0.0, 1.0),),
    )
    if layout == "joints":
        indices = replace(indices, poses=(), joints=(slice(0, 7),))
    elif layout == "wrong_body":
        indices = replace(indices, poses=(replace(indices.poses[0], body_name="tool"),))
    elif layout == "wrong_asset":
        indices = replace(indices, poses=(replace(indices.poses[0], asset_name="other_robot"),))
    elif layout == "gripper_first":
        indices = replace(
            indices,
            poses=(replace(indices.poses[0], indices=slice(1, 8)),),
            grippers=(replace(indices.grippers[0], index=0),),
        )
    else:
        indices = replace(indices, grippers=(replace(indices.grippers[0], open_value=1, close_value=-1),))
    monkeypatch.setattr(
        "isaaclab_arena_vlm_agent.absolute_action_adapter.read_absolute_command_indices", lambda env: indices
    )
    backend = Mock()
    policy = policy_type(_config(cfg_type), inference_backend=backend)
    policy.set_task_description("Move DROID")
    with pytest.raises(AssertionError, match="unsupported"):
        policy.get_action(SimpleNamespace(), {})
    backend.infer.assert_not_called()
