# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import numpy as np
import torch
import types

import pytest

from isaaclab_arena.policy.websocket_client import WebsocketClientPolicy
from isaaclab_arena_cosmos.policy.cosmos_remote_config import CosmosPolicyVariant, CosmosRemotePolicyCfg
from isaaclab_arena_cosmos.policy.cosmos_remote_policy import CosmosRemotePolicy
from isaaclab_arena_cosmos.policy.droid_adapter import CosmosDroidAdapter

# The closed-loop machinery (chunk caching, replay horizon, reconnect, parallel envs) is
# shared with openpi via RemoteChunkReplayPolicy and is exercised by the tests in the
# isaaclab_arena_openpi package. These tests cover only what is specific to Cosmos: the
# DROID observation wire format and the singular "action" response key.


def _fake_env(num_envs: int = 1):
    return types.SimpleNamespace(
        unwrapped=types.SimpleNamespace(num_envs=num_envs, active_episode_mask=torch.ones(num_envs, dtype=torch.bool))
    )


def _fake_observation(num_envs: int = 1) -> dict:
    return {
        "camera_obs": {
            "wrist_camera_rgb": torch.zeros((num_envs, 720, 1280, 3), dtype=torch.uint8),
            "external_camera_rgb": torch.zeros((num_envs, 720, 1280, 3), dtype=torch.uint8),
            "external_camera_2_rgb": torch.zeros((num_envs, 720, 1280, 3), dtype=torch.uint8),
        },
        "policy": {
            "joint_pos": torch.zeros((num_envs, 7), dtype=torch.float32),
            "gripper_pos": torch.zeros((num_envs, 1), dtype=torch.float32),
        },
    }


def test_droid_adapter_composes_cosmos_concat_view():
    """The wire-format contract between CosmosDroidAdapter and the Cosmos server.

    Mirrors RoboLab's cosmos3 client: the three DROID cameras are padded and composed into a
    single ``observation/image`` concat_view (wrist over [left|right]) of size 540x640.
    """
    adapter = CosmosDroidAdapter()
    extracted = adapter.extract(_fake_observation(), env_id=0)
    server_request = adapter.pack_request(extracted, "pick up the banana and place it in the bowl")

    assert set(server_request.keys()) == {
        "observation/image",
        "observation/joint_position",
        "observation/gripper_position",
        "prompt",
    }
    # wrist (360x640) stacked over [left|right] (each 180x320) -> 540x640.
    assert server_request["observation/image"].shape == (540, 640, 3)
    assert server_request["observation/image"].dtype == np.uint8
    assert server_request["observation/joint_position"].shape == (7,)
    assert server_request["observation/gripper_position"].shape == (1,)
    assert server_request["prompt"] == "pick up the banana and place it in the bowl"


def test_policy_reads_singular_action_response_key(monkeypatch):
    """The Cosmos server returns its chunk under "action" (singular), unlike openpi's "actions"."""
    assert CosmosRemotePolicy.server_response_actions_key == "action"

    chunk = np.tile(np.arange(8, dtype=np.float32), (32, 1))
    chunk[0, -1] = 0.123  # mark row 0 so we can assert it is what get_action returns
    monkeypatch.setattr(WebsocketClientPolicy, "_wait_for_server", lambda self: (None, {}))
    monkeypatch.setattr(WebsocketClientPolicy, "infer", lambda self, request: {"action": chunk})

    policy = CosmosRemotePolicy(CosmosRemotePolicyCfg(policy_device="cpu"))
    policy.set_task_description("pick up the banana and place it in the bowl")

    action = policy.get_action(_fake_env(), _fake_observation())

    assert action.shape == (1, 8)
    assert action.dtype == torch.float32
    assert action[0, -1].item() == pytest.approx(0.123)


def test_config_rejects_unknown_policy_variant():
    """Only the released Cosmos3 DROID checkpoints are valid client variants."""
    assert CosmosRemotePolicyCfg().policy_variant is CosmosPolicyVariant.EDGE
    assert CosmosRemotePolicyCfg(policy_variant="cosmos3_nano").policy_variant is CosmosPolicyVariant.NANO
    with pytest.raises(AssertionError, match="policy_variant"):
        CosmosRemotePolicyCfg(policy_variant="cosmos3_super")


def test_config_open_loop_horizon_defaults_per_variant():
    """The open-loop horizon defaults to each variant's chunk length unless set explicitly."""
    edge_cfg = CosmosRemotePolicyCfg(policy_variant="cosmos3_edge")
    assert edge_cfg.open_loop_horizon_or_variant_default() == 16
    assert CosmosRemotePolicyCfg(policy_variant="cosmos3_nano").open_loop_horizon_or_variant_default() == 32
    explicit_cfg = CosmosRemotePolicyCfg(policy_variant="cosmos3_nano", open_loop_horizon=8)
    assert explicit_cfg.open_loop_horizon_or_variant_default() == 8
    # Switching the variant of an already-built config picks up the new variant's default.
    nano_from_edge_cfg = dataclasses.replace(edge_cfg, policy_variant=CosmosPolicyVariant.NANO)
    assert nano_from_edge_cfg.open_loop_horizon_or_variant_default() == 32


def test_experiment_yaml_loads_policy_variant_value_and_override(tmp_path):
    """Typed Experiment YAML accepts the documented variant spelling and Run overrides of it."""
    from isaaclab_arena.evaluation.arena_experiment_config_loader import load_arena_experiment_from_config_file

    experiment_yaml_path = tmp_path / "cosmos_experiment.yaml"
    experiment_yaml_path.write_text(
        "runs:\n"
        "  nano:\n"
        "    environment:\n"
        "      type: isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_pick_and_place.yaml\n"
        "    policy:\n"
        "      type: cosmos_remote\n"
        "      policy_variant: cosmos3_nano\n"
        "  edge_overridden_to_nano:\n"
        "    environment:\n"
        "      type: isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_pick_and_place.yaml\n"
        "    policy:\n"
        "      type: cosmos_remote\n",
        encoding="utf-8",
    )

    experiment_cfg = load_arena_experiment_from_config_file(
        experiment_yaml_path,
        device="cpu",
        overrides=["runs.edge_overridden_to_nano.policy.policy_variant=cosmos3_nano"],
    )

    for run_cfg in experiment_cfg.runs.values():
        assert run_cfg.policy.policy_variant is CosmosPolicyVariant.NANO
        assert run_cfg.policy.open_loop_horizon_or_variant_default() == 32
