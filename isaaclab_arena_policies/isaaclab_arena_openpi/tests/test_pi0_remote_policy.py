# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import torch
import types

import pytest
import websockets.exceptions

from isaaclab_arena.assets.registries import PolicyRegistry
from isaaclab_arena.policy.websocket_client import WebsocketClientPolicy
from isaaclab_arena_openpi.policy.droid_adapter import Pi0DroidAdapter
from isaaclab_arena_openpi.policy.pi0_remote_config import Pi0RemotePolicyCfg
from isaaclab_arena_openpi.policy.pi0_remote_policy import Pi0RemotePolicy


def _fake_env(num_envs: int = 1, action_dim: int = 8):
    return types.SimpleNamespace(
        unwrapped=types.SimpleNamespace(
            num_envs=num_envs,
            active_episode_mask=torch.ones(num_envs, dtype=torch.bool),
            action_manager=types.SimpleNamespace(action=torch.zeros(num_envs, action_dim)),
        )
    )


def _fake_observation(num_envs: int = 1) -> dict:
    return {
        "camera_obs": {
            "external_camera_rgb": torch.zeros((num_envs, 720, 1280, 3), dtype=torch.uint8),
            "wrist_camera_rgb": torch.zeros((num_envs, 720, 1280, 3), dtype=torch.uint8),
        },
        "policy": {
            "joint_pos": torch.zeros((num_envs, 7), dtype=torch.float32),
            "gripper_pos": torch.zeros((num_envs, 1), dtype=torch.float32),
        },
    }


def _synthetic_chunk() -> np.ndarray:
    """A horizon=15, action_dim=8 chunk shaped like pi05_droid_jointpos output."""
    actions = np.tile(
        np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], dtype=np.float32),
        (15, 1),
    )
    # Distinguish row 0 from row 1 so chunk advancement is observable.
    actions[0, -1] = 0.2
    actions[1, -1] = 0.7
    return actions


def _patch_websocket_client(monkeypatch, infer_impl=None) -> None:
    monkeypatch.setattr(
        WebsocketClientPolicy,
        "_wait_for_server",
        lambda self: (None, {}),
    )
    if infer_impl is None:
        infer_impl = lambda self, request: {"actions": _synthetic_chunk()}  # noqa: E731
    monkeypatch.setattr(
        WebsocketClientPolicy,
        "infer",
        infer_impl,
    )


@pytest.fixture
def make_policy(monkeypatch):
    _patch_websocket_client(monkeypatch)

    def _factory(policy_variant: str = "pi05"):
        return Pi0RemotePolicy(
            Pi0RemotePolicyCfg(policy_variant=policy_variant, policy_device="cpu"),
        )

    return _factory


def test_droid_adapter_uses_pi0_wire_keys():
    """The wire-format contract between Pi0DroidAdapter and the openpi droid server."""
    adapter = Pi0DroidAdapter()
    extracted = adapter.extract(_fake_observation(), env_id=0)
    server_request = adapter.pack_request(extracted, "pick up the block")

    assert set(server_request.keys()) == {
        "observation/exterior_image_1_left",
        "observation/wrist_image_left",
        "observation/joint_position",
        "observation/gripper_position",
        "prompt",
    }
    assert server_request["observation/exterior_image_1_left"].shape == (224, 224, 3)
    assert server_request["observation/exterior_image_1_left"].dtype == np.uint8
    assert server_request["observation/wrist_image_left"].shape == (224, 224, 3)
    assert server_request["observation/wrist_image_left"].dtype == np.uint8
    assert server_request["observation/joint_position"].shape == (7,)
    assert server_request["observation/gripper_position"].shape == (1,)
    assert server_request["prompt"] == "pick up the block"


def test_registration_builds_typed_config_and_resolves_adapter(monkeypatch):
    """The registered typed config retains embodiment-adapter selection."""
    _patch_websocket_client(monkeypatch)
    assert PolicyRegistry().get_policy_cfg_type(Pi0RemotePolicy) is Pi0RemotePolicyCfg
    policy = Pi0RemotePolicy(
        Pi0RemotePolicyCfg(
            policy_variant="pi05",
            policy_device="cpu",
            remote_host="localhost",
            remote_port=8000,
            openpi_embodiment_adapter="droid",
        )
    )
    assert isinstance(policy._adapter, Pi0DroidAdapter)
    assert policy._open_loop_horizon == 15


def test_close_is_idempotent(make_policy):
    """close() drops the client and tolerates a second call."""
    policy = make_policy()
    assert policy._websocket_client is not None
    policy.close()
    assert policy._websocket_client is None
    policy.close()  # second call must not raise


def test_get_action_caches_chunk_and_advances_index(make_policy):
    """Two consecutive get_action calls replay rows 0 and 1 from one fetched chunk."""
    policy = make_policy()
    policy.set_task_description("pick up the block")
    env = _fake_env(num_envs=1)
    obs = _fake_observation()

    first_action = policy.get_action(env, obs)
    second_action = policy.get_action(env, obs)

    assert first_action.shape == (1, 8) and second_action.shape == (1, 8)
    assert first_action.dtype == torch.float32
    assert first_action[0, -1].item() == pytest.approx(0.2)
    assert second_action[0, -1].item() == pytest.approx(0.7)


def test_get_action_parallel_envs_loops_per_env(monkeypatch):
    """num_envs>1: one infer per env per chunk refill, batched into (num_envs, action_dim)."""
    call_count = {"n": 0}

    def counting_infer(self, request):
        call_count["n"] += 1
        return {"actions": _synthetic_chunk()}

    _patch_websocket_client(monkeypatch, infer_impl=counting_infer)
    policy = Pi0RemotePolicy(Pi0RemotePolicyCfg(policy_device="cpu"))
    policy.set_task_description("pick up the block")

    num_envs = 3
    env = _fake_env(num_envs=num_envs)
    obs = _fake_observation(num_envs=num_envs)

    first_action = policy.get_action(env, obs)
    second_action = policy.get_action(env, obs)

    # One infer call per env on the first get_action (cache miss); none on the
    # second (chunk row 1 is still cached for each env).
    assert call_count["n"] == num_envs
    assert first_action.shape == (num_envs, 8)
    assert second_action.shape == (num_envs, 8)
    for env_id in range(num_envs):
        assert first_action[env_id, -1].item() == pytest.approx(0.2)
        assert second_action[env_id, -1].item() == pytest.approx(0.7)


def test_reset_honors_env_ids(monkeypatch):
    """reset(env_ids) clears only those envs' caches; others keep replaying."""
    _patch_websocket_client(monkeypatch)
    policy = Pi0RemotePolicy(Pi0RemotePolicyCfg(policy_device="cpu"))
    policy.set_task_description("pick up the block")
    env = _fake_env(num_envs=3)
    obs = _fake_observation(num_envs=3)

    policy.get_action(env, obs)  # populates caches for all 3 envs

    policy.reset(env_ids=torch.tensor([0, 2]))

    assert policy._cached_action_chunks[0] is None
    assert policy._cached_action_chunks[1] is not None  # untouched
    assert policy._cached_action_chunks[2] is None
    assert policy._next_chunk_steps == [0, 1, 0]


def test_non_finite_state_holds_last_action_without_querying_server(monkeypatch):
    """An env whose state goes NaN is not sent to the server and repeats its last action."""
    requested_joint_positions = []

    def recording_infer(self, request):
        requested_joint_positions.append(np.array(request["observation/joint_position"], copy=True))
        return {"actions": _synthetic_chunk()}

    _patch_websocket_client(monkeypatch, infer_impl=recording_infer)
    policy = Pi0RemotePolicy(Pi0RemotePolicyCfg(policy_device="cpu"))
    policy._open_loop_horizon = 2  # refetch every other step to keep the test short
    policy.set_task_description("pick up the block")
    env = _fake_env(num_envs=2)
    obs = _fake_observation(num_envs=2)

    policy.get_action(env, obs)
    last_action = policy.get_action(env, obs)
    assert len(requested_joint_positions) == 2

    # Env 1's state diverges; its next refetch must not reach the server.
    obs["policy"]["joint_pos"][1, 3] = float("nan")
    held_actions = [policy.get_action(env, obs) for _ in range(3)]

    assert len(requested_joint_positions) == 4  # env 0 refetched twice; env 1 never
    assert all(np.isfinite(request).all() for request in requested_joint_positions)
    for action in held_actions:
        assert torch.isfinite(action).all()
        assert torch.equal(action[1], last_action[1])


def test_non_finite_state_before_any_action_holds_zeros(make_policy):
    """An env that is non-finite on its first query holds a zero action."""
    policy = make_policy()
    policy.set_task_description("pick up the block")
    obs = _fake_observation()
    obs["policy"]["gripper_pos"][0, 0] = float("inf")

    action = policy.get_action(_fake_env(), obs)

    assert torch.equal(action, torch.zeros((1, 8)))


def test_call_server_with_retry_reconnects_on_drop(monkeypatch):
    """Drop the first connection; second call succeeds and cache is flushed."""
    call_count = {"n": 0}
    successful_response = {"actions": np.zeros((15, 8), dtype=np.float32)}

    def flaky_infer(self, request):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise websockets.exceptions.ConnectionClosedError(None, None)
        return successful_response

    _patch_websocket_client(monkeypatch, infer_impl=flaky_infer)
    policy = Pi0RemotePolicy(Pi0RemotePolicyCfg(policy_device="cpu"))
    policy.set_task_description("pick up the block")
    policy._cached_action_chunks = [np.zeros((15, 8), dtype=np.float32)]
    policy._next_chunk_steps = [5]

    response = policy._call_server_with_retry({"prompt": "x"})

    assert response is successful_response
    assert call_count["n"] == 2
    assert policy._cached_action_chunks == [None]
    assert policy._next_chunk_steps == [0]


def test_get_action_refetches_envs_whose_chunk_a_reconnect_dropped(monkeypatch):
    """A reconnect during one env's fetch drops the other env's chunk too; that env fetches again in the same step."""
    call_count = {"n": 0}
    drop_next_call = {"armed": False}

    def infer_dropping_once(self, request):
        if drop_next_call["armed"]:
            drop_next_call["armed"] = False
            raise websockets.exceptions.ConnectionClosedError(None, None)
        call_count["n"] += 1
        return {"actions": _synthetic_chunk()}

    _patch_websocket_client(monkeypatch, infer_impl=infer_dropping_once)
    policy = Pi0RemotePolicy(Pi0RemotePolicyCfg(policy_device="cpu"))
    policy.set_task_description("pick up the block")
    env = _fake_env(num_envs=2)
    observation = _fake_observation(num_envs=2)
    policy.get_action(env, observation)
    assert call_count["n"] == 2
    # Env 0 has replayed its whole chunk and requests; env 1 is in the middle of its chunk.
    policy._next_chunk_steps = [15, 5]

    drop_next_call["armed"] = True
    action = policy.get_action(env, observation)

    assert call_count["n"] == 4, "env 0 refetches after the reconnect, then env 1 fetches the chunk it lost"
    assert action[:, -1].tolist() == pytest.approx([0.2, 0.2]), "both envs start a fresh chunk"
    assert policy._next_chunk_steps == [1, 1]


def test_call_server_with_retry_gives_up_after_max_attempts(monkeypatch):
    def always_drops(self, request):
        raise websockets.exceptions.ConnectionClosedError(None, None)

    _patch_websocket_client(monkeypatch, infer_impl=always_drops)
    policy = Pi0RemotePolicy(Pi0RemotePolicyCfg(policy_device="cpu"))
    policy.set_task_description("pick up the block")

    with pytest.raises(websockets.exceptions.ConnectionClosedError):
        policy._call_server_with_retry({"prompt": "x"})


def test_pi0_remote_policy_declares_the_adapter_image_size():
    """Report the 224x224 box the DROID adapter resizes camera frames into, for camera_resolution_mode policy_default."""
    assert Pi0RemotePolicy.default_image_size(Pi0RemotePolicyCfg(openpi_embodiment_adapter="droid")) == (224, 224)
    assert Pi0DroidAdapter.target_image_size == (224, 224)


def test_envs_that_finished_their_last_episode_hold_without_inference(monkeypatch):
    """An env outside the Arena env's active episode mask requests no chunk and holds; a reset restarts it."""
    infer_calls: list[int] = []

    def counting_infer(self, request):
        infer_calls.append(1)
        return {"actions": _synthetic_chunk()}

    _patch_websocket_client(monkeypatch, infer_impl=counting_infer)
    policy = Pi0RemotePolicy(Pi0RemotePolicyCfg(policy_device="cpu"))
    policy.set_task_description("pick up the block")
    env = _fake_env(num_envs=2)
    env.unwrapped.active_episode_mask = torch.tensor([True, True])
    env.unwrapped.action_manager.action = torch.full((2, 8), -1.0)  # The env's last processed action.
    obs = _fake_observation(num_envs=2)

    policy.get_action(env, obs)  # Both envs fetch their first chunk.
    assert len(infer_calls) == 2
    env.unwrapped.active_episode_mask[1] = False  # Env 1 finished its last episode; no replacement started.
    for _ in range(15):
        action = policy.get_action(env, obs)  # Env 0 runs out of chunk on step 15 and refetches alone.
    assert len(infer_calls) == 3
    assert action[0, -1].item() == pytest.approx(0.2)
    assert torch.all(action[1] == -1.0)
    assert policy.idle_steps == [0, 15]

    env.unwrapped.active_episode_mask[1] = True
    policy.reset(env_ids=torch.tensor([1]))
    action = policy.get_action(env, obs)
    assert len(infer_calls) == 4
    assert action[1, -1].item() == pytest.approx(0.2)
    assert policy.idle_steps == [0, 15]


OPEN_LOOP_HORIZON = 15


def _patch_batching_server(monkeypatch, max_batch_size: int, calls: list[int]) -> None:
    """Fake a server that advertises batch_inference and answers batched requests, recording each batch size."""
    monkeypatch.setattr(
        WebsocketClientPolicy,
        "_wait_for_server",
        lambda self: (None, {"batch_inference": True, "max_batch_size": max_batch_size}),
    )

    def batched_infer(self, request):
        assert "batch" in request, "a batching server must receive batched requests"
        calls.append(len(request["batch"]))
        responses = []
        for entry in request["batch"]:
            chunk = _synthetic_chunk()
            chunk[:, 0] = entry["observation/joint_position"][0]  # identifies the env
            responses.append({"actions": chunk})
        return {"batch": responses}

    monkeypatch.setattr(WebsocketClientPolicy, "infer", batched_infer)


def test_envs_requesting_on_the_same_step_share_one_request_when_the_server_batches(monkeypatch):
    calls: list[int] = []
    _patch_batching_server(monkeypatch, max_batch_size=32, calls=calls)
    policy = Pi0RemotePolicy(Pi0RemotePolicyCfg(policy_device="cpu"))
    policy.set_task_description("pick up the block")
    env = _fake_env(num_envs=16)
    observation = _fake_observation(num_envs=16)

    assert policy.server_batches_requests()
    actions = policy.get_action(env, observation)
    assert calls == [16]
    assert actions.shape == (16, 8)
    assert actions[:, -1].tolist() == pytest.approx([0.2] * 16)
    for _ in range(OPEN_LOOP_HORIZON - 1):
        policy.get_action(env, observation)
    assert calls == [16], "replaying the chunk sends nothing"
    policy.get_action(env, observation)
    assert calls == [16, 16]
    assert policy.server_calls == 2
    assert policy.chunk_requests == 32


def test_the_whole_step_goes_in_one_request_whatever_the_server_advertises(monkeypatch):
    calls: list[int] = []
    _patch_batching_server(monkeypatch, max_batch_size=8, calls=calls)
    policy = Pi0RemotePolicy(Pi0RemotePolicyCfg(policy_device="cpu"))
    policy.set_task_description("pick up the block")
    policy.get_action(_fake_env(num_envs=20), _fake_observation(num_envs=20))
    assert calls == [20], "the server splits the request into its batch shapes itself"


def test_each_env_gets_the_chunk_computed_from_its_own_observation(monkeypatch):
    calls: list[int] = []
    _patch_batching_server(monkeypatch, max_batch_size=32, calls=calls)
    policy = Pi0RemotePolicy(Pi0RemotePolicyCfg(policy_device="cpu"))
    policy.set_task_description("pick up the block")
    observation = _fake_observation(num_envs=10)
    observation["policy"]["joint_pos"][:, 0] = torch.arange(10, dtype=torch.float32)
    actions = policy.get_action(_fake_env(num_envs=10), observation)
    assert calls == [10]

    assert actions[:, 0].tolist() == pytest.approx(list(range(10)))


def test_only_the_envs_that_request_on_a_step_are_batched(monkeypatch):
    """After a partial reset only the reset envs request, as one batch; the others keep replaying."""
    calls: list[int] = []
    _patch_batching_server(monkeypatch, max_batch_size=32, calls=calls)
    policy = Pi0RemotePolicy(Pi0RemotePolicyCfg(policy_device="cpu"))
    policy.set_task_description("pick up the block")
    env = _fake_env(num_envs=4)
    observation = _fake_observation(num_envs=4)
    policy.get_action(env, observation)
    policy.reset(env_ids=torch.tensor([1, 3]))
    action = policy.get_action(env, observation)
    assert calls == [4, 2]
    assert action[:, -1].tolist() == pytest.approx([0.7, 0.2, 0.7, 0.2])


def test_idle_envs_are_left_out_of_batched_requests(monkeypatch):
    """Envs outside the active episode mask send nothing and repeat the env's last processed action."""
    calls: list[int] = []
    _patch_batching_server(monkeypatch, max_batch_size=32, calls=calls)
    policy = Pi0RemotePolicy(Pi0RemotePolicyCfg(policy_device="cpu"))
    policy.set_task_description("pick up the block")
    env = _fake_env(num_envs=4)
    env.unwrapped.active_episode_mask = torch.tensor([True, False, True, False])
    env.unwrapped.action_manager.action = torch.full((4, 8), -1.0)

    action = policy.get_action(env, _fake_observation(num_envs=4))
    assert calls == [2]
    assert action[[0, 2], -1].tolist() == pytest.approx([0.2, 0.2])
    assert torch.all(action[[1, 3]] == -1.0)
    assert policy.idle_steps == [0, 1, 0, 1]


def test_non_finite_envs_are_left_out_of_batched_requests(monkeypatch):
    """Envs with a non-finite state send nothing and hold zeros; a step with only such envs sends no request."""
    calls: list[int] = []
    _patch_batching_server(monkeypatch, max_batch_size=32, calls=calls)
    policy = Pi0RemotePolicy(Pi0RemotePolicyCfg(policy_device="cpu"))
    policy.set_task_description("pick up the block")
    observation = _fake_observation(num_envs=4)
    observation["policy"]["joint_pos"][[1, 3], 0] = float("nan")

    action = policy.get_action(_fake_env(num_envs=4), observation)
    assert calls == [2]
    assert action[[0, 2], -1].tolist() == pytest.approx([0.2, 0.2])
    assert torch.all(action[[1, 3]] == 0.0)
    assert policy.chunk_requests == 2

    observation["policy"]["joint_pos"][:, 0] = float("nan")
    policy.reset()
    policy.get_action(_fake_env(num_envs=4), observation)
    assert calls == [2], "a step where every env is non-finite sends nothing"


def test_batching_can_be_disabled_in_the_config(monkeypatch):
    monkeypatch.setattr(
        WebsocketClientPolicy, "_wait_for_server", lambda self: (None, {"batch_inference": True, "max_batch_size": 32})
    )
    single_calls = {"n": 0}

    def single_infer(self, request):
        assert "batch" not in request
        single_calls["n"] += 1
        return {"actions": _synthetic_chunk()}

    monkeypatch.setattr(WebsocketClientPolicy, "infer", single_infer)
    policy = Pi0RemotePolicy(Pi0RemotePolicyCfg(policy_device="cpu", batch_chunk_fetches=False))
    policy.set_task_description("pick up the block")
    assert not policy.server_batches_requests()
    policy.get_action(_fake_env(num_envs=3), _fake_observation(num_envs=3))
    assert single_calls["n"] == 3


def test_server_without_batch_metadata_gets_one_request_per_env(make_policy):
    policy = make_policy()
    assert not policy.server_batches_requests()
    policy.set_task_description("pick up the block")
    policy.get_action(_fake_env(num_envs=3), _fake_observation(num_envs=3))
    assert policy.server_calls == 3
    assert policy.chunk_requests == 3
