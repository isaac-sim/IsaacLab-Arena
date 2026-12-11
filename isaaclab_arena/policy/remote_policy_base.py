# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
from abc import ABC, abstractmethod
from typing import Any

import websockets.exceptions
from openpi_client import websocket_client_policy

from isaaclab_arena.policy.idle_envs import idle_env_ids
from isaaclab_arena.policy.remote_policy_config import RemoteChunkReplayPolicyCfg
from isaaclab_arena.policy.websocket_client import WebsocketClientPolicy

MAX_RECONNECT_ATTEMPTS = 3

BATCH_REQUEST_KEY = "batch"
"""Wire key under which a batched request (and its response) carries one entry per environment."""


class EmbodimentAdapter(ABC):
    """Translates between Arena's gym observation dict and an openpi-protocol server's
    wire format for a specific physical embodiment (DROID, ALOHA, ...).

    Subclasses declare the embodiment-specific action layout and observation keys.
    """

    action_dim: int

    @abstractmethod
    def extract(self, observation: dict[str, Any], env_id: int) -> Any:
        """Pull a single env's tensors gym observation dict and pack into a dataclass."""

    @abstractmethod
    def pack_request(self, extracted: Any, language_instruction: str) -> dict[str, Any]:
        """Build the wire-format request payload the server expects."""


class RemoteChunkReplayPolicy:
    """Mixin implementing openpi-protocol closed-loop control, parameterized by an embodiment adapter.

    Action handling is chunk replay: fetch one ``(chunk, action_dim)`` prediction
    per env, keep the first ``open_loop_horizon`` actions, and yield them in order before
    refetching. Envs that finished their last episode and got no replacement (see
    ``idle_env_ids``) fetch nothing until they are reset; the env holds their robots.

    The envs that request a chunk on the same step share one ``{"batch": [obs, ...]}`` request when
    ``config.batch_chunk_fetches`` is set and the server advertises ``batch_inference`` in its connect
    metadata, which the batched openpi server in ``isaaclab_arena_policies/isaaclab_arena_openpi/server`` does; otherwise each
    env gets its own request.

    Concrete policies inherit (RemoteChunkReplayPolicy, PolicyBase[ConcreteCfg]).
    The PolicyBase[ConcreteCfg] is the concrete config class for the policy, parameterized
    by a concrete Cfg class.
    """

    server_response_actions_key: str | None = None
    """Key under which the server returns the action chunk.

    Subclasses override this to match the server's wire format.
    """

    def __init__(self, config: RemoteChunkReplayPolicyCfg, adapter: EmbodimentAdapter, open_loop_horizon: int) -> None:
        super().__init__(config)  # PolicyBase.__init__ via the concrete class's MRO.
        assert self.server_response_actions_key is not None, (
            f"{type(self).__name__} must set server_response_actions_key to the key under which"
            " the remote server returns the action chunk"
        )
        self._adapter = adapter
        self._open_loop_horizon = open_loop_horizon
        self._batch_chunk_fetches = config.batch_chunk_fetches
        self.device = config.policy_device

        self._remote_host = config.remote_host
        self._remote_port = config.remote_port
        self._ping_interval = config.ping_interval
        self._ping_timeout = config.ping_timeout

        name = type(self).__name__
        print(f"[{name}] Connecting to server at {self._remote_host}:{self._remote_port} ...")
        # Use our WebsocketClientPolicy override instead of openpi's, so we can set the
        # keepalive ping interval/timeout (upstream's client does not expose them).
        self._websocket_client = WebsocketClientPolicy(
            host=self._remote_host,
            port=self._remote_port,
            ping_interval=self._ping_interval,
            ping_timeout=self._ping_timeout,
        )
        print(f"[{name}] Connected.")
        if self._batch_chunk_fetches and not self.server_batches_requests():
            print(f"[{name}] Server does not advertise batch_inference; sending one request per environment.")
        self.chunk_requests = 0
        """Chunk requests made so far, one per env and chunk."""
        self.server_calls = 0
        """Server calls made so far; fewer than ``chunk_requests`` when requests are batched."""

        # Per-env action cache. Lazy-allocated on the first get_action call when num_envs
        # is known. Envs request chunks on different steps, so we keep one chunk + one step
        # counter per env.
        self._cached_action_chunks: list[np.ndarray | None] | None = None
        self._next_chunk_steps: list[int] | None = None
        self.idle_steps: list[int] | None = None
        """Steps each env held its pose instead of requesting a chunk after its last episode ended."""
        self._last_actions: list[np.ndarray | None] | None = None
        """Last action sent for each env, repeated while that env's state is not finite."""
        self.task_description: str | None = None

    def get_action(self, env: gym.Env, observation: dict[str, Any]) -> torch.Tensor:
        assert self.task_description, (
            f"{type(self).__name__} requires a non-empty language instruction"
            " (set via --language_instruction or on the task definition)."
        )

        num_envs = env.unwrapped.num_envs
        self._maybe_init_per_env_state(num_envs)

        # Envs that finished their last episode get no more chunks. The env holds their robots and discards
        # their actions, so their rows repeat the last action the env processed.
        idle_ids = set(idle_env_ids(env))
        last_actions = env.unwrapped.action_manager.action.cpu().numpy() if idle_ids else None
        for env_id in idle_ids:
            self._cached_action_chunks[env_id] = None
            self._next_chunk_steps[env_id] = 0
            self.idle_steps[env_id] += 1

        # A reconnect during a fetch drops every env's cached chunk, including envs that were not
        # requesting, so fetch until no env is left without one.
        while requesting_env_ids := self._env_ids_needing_chunk(idle_ids):
            for env_id, chunk in zip(requesting_env_ids, self._fetch_action_chunks(observation, requesting_env_ids)):
                self._cached_action_chunks[env_id] = chunk
                self._next_chunk_steps[env_id] = 0

        actions = []
        for env_id in range(num_envs):
            if env_id in idle_ids:
                actions.append(last_actions[env_id])
                continue
            action = self._cached_action_chunks[env_id][self._next_chunk_steps[env_id]]
            actions.append(action)
            self._last_actions[env_id] = action
            self._next_chunk_steps[env_id] += 1

        batch = np.stack(actions)  # (num_envs, action_dim)
        return torch.from_numpy(batch).to(dtype=torch.float32, device=self.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if self._cached_action_chunks is None:
            return  # not yet initialized; nothing to clear
        ids = range(len(self._cached_action_chunks)) if env_ids is None else env_ids.reshape(-1).tolist()
        for env_id in ids:
            self._cached_action_chunks[env_id] = None
            self._next_chunk_steps[env_id] = 0

    def close(self) -> None:
        """Release the local websocket connection to the server.

        Does NOT stop the server process that runs in a separate container (or machine)
        and outlives this client.
        """
        if self._websocket_client is not None and self.server_batches_requests() and self.chunk_requests:
            print(
                f"[{type(self).__name__}] {self.chunk_requests} chunk requests sent in {self.server_calls} batched"
                f" server calls ({self.chunk_requests / max(self.server_calls, 1):.1f} environments per call)"
            )
        _close_websocket_best_effort(self._websocket_client)
        self._websocket_client = None
        if self.idle_steps is not None and sum(self.idle_steps) > 0:
            print(
                f"[{type(self).__name__}] {sum(self.idle_steps)} env-steps held without inference after the"
                " envs' last episode ended"
            )

    def server_batches_requests(self) -> bool:
        """Return whether chunk requests of several envs go to the server as one batched request.

        True when ``config.batch_chunk_fetches`` is set and the connected server advertises
        ``batch_inference`` in its connect metadata.
        """
        if not self._batch_chunk_fetches or self._websocket_client is None:
            return False
        return bool(self._websocket_client.get_server_metadata().get("batch_inference", False))

    def _maybe_init_per_env_state(self, num_envs: int) -> None:
        if self._cached_action_chunks is None:
            self._cached_action_chunks = [None] * num_envs
            self._next_chunk_steps = [0] * num_envs
            self.idle_steps = [0] * num_envs
            self._last_actions = [None] * num_envs
            return
        assert len(self._cached_action_chunks) == num_envs, (
            f"{type(self).__name__} num_envs changed from {len(self._cached_action_chunks)}"
            f" to {num_envs} mid-rollout; recreate the policy for the new num_envs."
        )

    def _env_ids_needing_chunk(self, idle_ids: set[int]) -> list[int]:
        """Return the envs outside ``idle_ids`` that have no cached chunk or have replayed all of it."""
        env_ids = []
        for env_id, chunk in enumerate(self._cached_action_chunks):
            if env_id in idle_ids:
                continue
            if chunk is None or self._next_chunk_steps[env_id] >= self._open_loop_horizon:
                env_ids.append(env_id)
        return env_ids

    def _fetch_action_chunks(self, observation: dict[str, Any], env_ids: list[int]) -> list[np.ndarray]:
        """Fetch the given envs' chunks, in env order.

        With a batching server all envs share one request, which the server splits into its compiled batch
        shapes; otherwise each env gets its own request. An env whose request holds a NaN or infinite value
        (its simulation state has diverged) is not sent to the server. It repeats its last action instead,
        or zeros if it has none yet, until the env is reset.
        """
        chunks: dict[int, np.ndarray] = {}
        sent_env_ids = []
        requests = []
        for env_id in env_ids:
            request = self._adapter.pack_request(self._adapter.extract(observation, env_id), self.task_description)
            if _request_has_non_finite_value(request):
                print(f"[{type(self).__name__}] env {env_id} has a non-finite state; holding its last action.")
                chunks[env_id] = self._held_action_chunk(env_id)
                continue
            sent_env_ids.append(env_id)
            requests.append(request)
        self.chunk_requests += len(requests)
        if not requests:
            responses = []
        elif not self.server_batches_requests():
            responses = [self._call_server_with_retry(request) for request in requests]
        else:
            responses = self._call_server_with_retry({BATCH_REQUEST_KEY: requests})[BATCH_REQUEST_KEY]
            assert len(responses) == len(
                requests
            ), f"server returned {len(responses)} chunks for a batched request of {len(requests)} environments"
        for env_id, response in zip(sent_env_ids, responses):
            chunks[env_id] = self._chunk_from_response(response)
        return [chunks[env_id] for env_id in env_ids]

    def _held_action_chunk(self, env_id: int) -> np.ndarray:
        """Return a chunk that repeats ``env_id``'s last action, or zeros if it has none yet."""
        hold_action = self._last_actions[env_id]
        if hold_action is None:
            hold_action = np.zeros(self._adapter.action_dim, dtype=np.float32)
        return np.tile(hold_action, (self._open_loop_horizon, 1))

    def _chunk_from_response(self, response: dict[str, Any]) -> np.ndarray:
        """Return the ``(open_loop_horizon, action_dim)`` float32 chunk of one env's server response."""
        chunk = np.asarray(response[self.server_response_actions_key])
        assert (
            chunk.ndim == 2 and chunk.shape[1] == self._adapter.action_dim
        ), f"Expected actions of shape (H, {self._adapter.action_dim}); got {chunk.shape}"
        assert (
            chunk.shape[0] >= self._open_loop_horizon
        ), f"Server returned horizon {chunk.shape[0]} < configured open_loop_horizon {self._open_loop_horizon}"
        return chunk[: self._open_loop_horizon].astype(np.float32, copy=True)

    def _call_server_with_retry(self, server_request: dict[str, Any]) -> dict[str, Any]:
        """Send the request, reconnecting up to ``MAX_RECONNECT_ATTEMPTS`` times.

        On any reconnect the cached chunk is flushed so the caller's next ``get_action``
        re-queries with a fresh observation rather than replaying a potentially-stale chunk
        against the new server state.
        """
        self.server_calls += 1
        for attempt_index in range(MAX_RECONNECT_ATTEMPTS):
            try:
                return self._websocket_client.infer(server_request)
            except (
                websockets.exceptions.ConnectionClosedError,
                websockets.exceptions.ConnectionClosedOK,
                OSError,
            ) as exc:
                is_last_attempt = (attempt_index + 1) >= MAX_RECONNECT_ATTEMPTS
                if is_last_attempt:
                    raise
                print(
                    f"[{type(self).__name__}] Connection lost ({exc}); reconnecting"
                    f" (attempt {attempt_index + 1}/{MAX_RECONNECT_ATTEMPTS - 1}) ..."
                )
                _close_websocket_best_effort(self._websocket_client)
                self._websocket_client = WebsocketClientPolicy(
                    host=self._remote_host,
                    port=self._remote_port,
                    ping_interval=self._ping_interval,
                    ping_timeout=self._ping_timeout,
                )
                # Flush every env's cache: the reconnected server may have lost state, so we
                # force a fresh observation on the next get_action for each env rather than
                # replay cached actions.
                if self._cached_action_chunks is not None:
                    for i in range(len(self._cached_action_chunks)):
                        self._cached_action_chunks[i] = None
                        self._next_chunk_steps[i] = 0
        raise RuntimeError("unreachable")


def _request_has_non_finite_value(server_request: dict[str, Any]) -> bool:
    """Return True if any floating-point array in the request holds a NaN or infinite value."""
    for value in server_request.values():
        array = np.asarray(value)
        if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
            return True
    return False


def _close_websocket_best_effort(client: websocket_client_policy.WebsocketClientPolicy | None) -> None:
    """Best-effort close of the websocket inside ``client``.

    Swallows the typical "peer already gone" errors so the teardown and reconnect paths can
    call this without crashing.
    """
    if client is None:
        return
    try:
        ws = getattr(client, "_ws", None)
        if ws is not None:
            ws.close()
    except (websockets.exceptions.ConnectionClosed, OSError):
        pass
