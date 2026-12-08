# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import torch
import types

import pytest

from isaaclab_arena.policy.websocket_client import WebsocketClientPolicy
from isaaclab_arena_flux.policy.droid_adapter import FluxDroidAdapter
from isaaclab_arena_flux.policy.flux_remote_config import FluxRemotePolicyCfg
from isaaclab_arena_flux.policy.flux_remote_policy import FluxRemotePolicy

# The closed-loop machinery (chunk caching, replay horizon, reconnect, parallel envs) is
# shared with openpi via RemoteChunkReplayPolicy and is exercised by the tests in the
# isaaclab_arena_openpi package. These tests cover only what is specific to FLUX Action: the
# Cosmos DROID wire format and the 32-step default replay horizon.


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


def test_droid_adapter_builds_robolab_composite_request():
    """FLUX Action's RoboLab server takes a 540x640 composite plus DROID proprio and the prompt."""
    adapter = FluxDroidAdapter()
    extracted = adapter.extract(_fake_observation(), env_id=0)
    server_request = adapter.pack_request(extracted, "pick up the banana and place it in the bowl")

    assert set(server_request.keys()) == {
        "observation/image",
        "observation/joint_position",
        "observation/gripper_position",
        "prompt",
    }
    assert server_request["observation/image"].shape == (540, 640, 3)
    assert server_request["observation/image"].dtype == np.uint8
    assert server_request["observation/joint_position"].shape == (7,)
    assert server_request["observation/gripper_position"].shape == (1,)


def test_policy_replays_full_chunk_from_action_key(monkeypatch):
    """The server returns (32, 8) under "action"; by default all 32 steps replay before refetching."""
    chunk = np.tile(np.arange(32, dtype=np.float32)[:, None], (1, 8))
    calls = []

    def fake_infer(self, request):
        calls.append(request)
        return {"action": chunk}

    monkeypatch.setattr(WebsocketClientPolicy, "_wait_for_server", lambda self: (None, {}))
    monkeypatch.setattr(WebsocketClientPolicy, "infer", fake_infer)

    policy = FluxRemotePolicy(FluxRemotePolicyCfg(policy_device="cpu"))
    policy.set_task_description("pick up the banana and place it in the bowl")

    actions = [policy.get_action(_fake_env(), _fake_observation()) for _ in range(33)]

    assert actions[0].shape == (1, 8)
    assert actions[31][0, 0].item() == pytest.approx(31.0)
    assert actions[32][0, 0].item() == pytest.approx(0.0)
    assert len(calls) == 2


def test_config_rejects_non_positive_open_loop_horizon():
    assert FluxRemotePolicyCfg().open_loop_horizon == 32
    with pytest.raises(AssertionError, match="open_loop_horizon"):
        FluxRemotePolicyCfg(open_loop_horizon=0)
