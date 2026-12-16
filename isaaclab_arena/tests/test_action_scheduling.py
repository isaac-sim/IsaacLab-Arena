# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the ActionChunkScheduler and SyncedBatchActionScheduler.

Pure torch — no Isaac Sim, no remote server. Verifies the per-env stepping,
reset semantics, and (for the synced variant) the hold-on-wait behavior.
"""

from __future__ import annotations

import torch

NUM_ENVS = 2
ACTION_CHUNK_LENGTH = 4
ACTION_HORIZON = 4
ACTION_DIM = 3


def _make_chunk() -> torch.Tensor:
    """Deterministic (NUM_ENVS, ACTION_HORIZON, ACTION_DIM) tensor with unique values per slot."""
    return torch.arange(NUM_ENVS * ACTION_HORIZON * ACTION_DIM, dtype=torch.float).reshape(
        NUM_ENVS, ACTION_HORIZON, ACTION_DIM
    )


# ----------------------------- ActionChunkScheduler ------------------------------


def test_action_chunk_scheduler_steps_through_chunk_and_refetches_when_exhausted():
    from isaaclab_arena.policy.action_scheduling import ActionChunkScheduler

    scheduler = ActionChunkScheduler(NUM_ENVS, ACTION_CHUNK_LENGTH, ACTION_HORIZON, ACTION_DIM, device="cpu")
    chunk = _make_chunk()

    fetch_calls = 0

    def fetch(env_ids: torch.Tensor) -> torch.Tensor:
        nonlocal fetch_calls
        fetch_calls += 1
        return chunk[env_ids]

    # First call: every env needs a chunk → exactly one fetch, action is slot 0.
    a0 = scheduler.get_action(fetch)
    assert fetch_calls == 1
    assert a0.shape == (NUM_ENVS, ACTION_DIM)
    torch.testing.assert_close(a0, chunk[:, 0])

    # Subsequent calls within the chunk step without re-fetching.
    for k in range(1, ACTION_CHUNK_LENGTH):
        action = scheduler.get_action(fetch)
        torch.testing.assert_close(action, chunk[:, k])
    assert fetch_calls == 1

    # After draining the chunk, every env should be flagged as needing a new one.
    assert scheduler.env_requires_new_chunk.all()

    # Next call triggers a new fetch.
    scheduler.get_action(fetch)
    assert fetch_calls == 2


def test_action_chunk_scheduler_reset_marks_all_envs_for_refetch():
    from isaaclab_arena.policy.action_scheduling import ActionChunkScheduler

    scheduler = ActionChunkScheduler(NUM_ENVS, ACTION_CHUNK_LENGTH, ACTION_HORIZON, ACTION_DIM, device="cpu")
    chunk = _make_chunk()

    fetch_calls = 0

    def fetch(env_ids: torch.Tensor) -> torch.Tensor:
        nonlocal fetch_calls
        fetch_calls += 1
        return chunk[env_ids]

    # Drive one step so the buffer is populated and indices have advanced.
    scheduler.get_action(fetch)
    assert fetch_calls == 1
    assert not scheduler.env_requires_new_chunk.any()

    scheduler.reset()

    assert scheduler.env_requires_new_chunk.all()
    assert (scheduler.current_action_index == -1).all()
    assert (scheduler.current_action_chunk == 0.0).all()

    # Next get_action must trigger a refetch.
    scheduler.get_action(fetch)
    assert fetch_calls == 2


def test_action_chunk_scheduler_reset_per_env_only_touches_selected_envs():
    from isaaclab_arena.policy.action_scheduling import ActionChunkScheduler

    scheduler = ActionChunkScheduler(NUM_ENVS, ACTION_CHUNK_LENGTH, ACTION_HORIZON, ACTION_DIM, device="cpu")
    chunk = _make_chunk()

    fetch_calls = 0

    def fetch(env_ids: torch.Tensor) -> torch.Tensor:
        nonlocal fetch_calls
        fetch_calls += 1
        return chunk[env_ids]

    # Populate both envs through a normal fetch+step.
    scheduler.get_action(fetch)
    assert fetch_calls == 1

    scheduler.reset(torch.tensor([1]))

    # env 0 keeps its (advanced) state; env 1 is flagged for refetch.
    assert scheduler.env_requires_new_chunk.tolist() == [False, True]
    assert scheduler.current_action_index.tolist() == [1, -1]

    # Next call refetches because env 1 needs a chunk; env 0 must not be overwritten.
    env0_buffer_before = scheduler.current_action_chunk[0].clone()
    scheduler.get_action(fetch)
    assert fetch_calls == 2
    torch.testing.assert_close(scheduler.current_action_chunk[0], env0_buffer_before)


def test_action_chunk_scheduler_requests_only_envs_that_need_a_chunk():
    from isaaclab_arena.policy.action_scheduling import ActionChunkScheduler

    scheduler = ActionChunkScheduler(NUM_ENVS, ACTION_CHUNK_LENGTH, ACTION_HORIZON, ACTION_DIM, device="cpu")
    first_chunk = _make_chunk()
    refill_chunk = first_chunk + 100.0
    requested_batches: list[list[int]] = []

    def fetch(env_ids: torch.Tensor) -> torch.Tensor:
        requested_batches.append(env_ids.tolist())
        source = first_chunk if len(requested_batches) == 1 else refill_chunk
        return source[env_ids]

    # Initial step fetches all envs.
    a0 = scheduler.get_action(fetch)
    assert requested_batches == [[0, 1]]
    torch.testing.assert_close(a0, first_chunk[:, 0])

    # Reset env 1 only: only env 1 is requested on the next step.
    scheduler.reset(torch.tensor([1]))
    a1 = scheduler.get_action(fetch)
    assert requested_batches == [[0, 1], [1]]
    torch.testing.assert_close(a1[0], first_chunk[0, 1])
    torch.testing.assert_close(a1[1], refill_chunk[1, 0])

    # Advance until env 0 exhausts its initial chunk while env 1 still has one step left.
    scheduler.get_action(fetch)  # env 0 slot 2, env 1 slot 1
    scheduler.get_action(fetch)  # env 0 slot 3 (exhausts), env 1 slot 2
    assert len(requested_batches) == 2

    # Next step requests only env 0; env 1 plays its final cached step.
    a4 = scheduler.get_action(fetch)
    assert requested_batches == [[0, 1], [1], [0]]
    torch.testing.assert_close(a4[0], refill_chunk[0, 0])
    torch.testing.assert_close(a4[1], refill_chunk[1, 3])


def test_action_chunk_scheduler_skips_inactive_envs_and_handles_all_idle():
    from isaaclab_arena.policy.action_scheduling import ActionChunkScheduler

    scheduler = ActionChunkScheduler(NUM_ENVS, ACTION_CHUNK_LENGTH, ACTION_HORIZON, ACTION_DIM, device="cpu")
    chunk = _make_chunk()
    hold = torch.full((NUM_ENVS, ACTION_DIM), -5.0)
    requested_batches: list[list[int]] = []

    def fetch(env_ids: torch.Tensor) -> torch.Tensor:
        requested_batches.append(env_ids.tolist())
        return chunk[env_ids]

    # Step 0 with both active populates both envs.
    scheduler.get_action(fetch, active_env_mask=torch.tensor([True, True]))
    assert requested_batches == [[0, 1]]

    # Env 1 becomes idle after finishing its last episode; run through env 0's remaining steps and refill.
    active_mask = torch.tensor([True, False])
    for _ in range(ACTION_CHUNK_LENGTH):
        action = scheduler.get_action(fetch, hold_action=hold, active_env_mask=active_mask)
        torch.testing.assert_close(action[1], hold[1])

    # Only env 0 refetched once its chunk ran out.
    assert requested_batches == [[0, 1], [0]]
    assert scheduler.idle_steps.tolist() == [0, ACTION_CHUNK_LENGTH]

    # When all envs are idle, no fetch is issued and omitted hold_action yields zeros.
    all_idle_action = scheduler.get_action(fetch, active_env_mask=torch.tensor([False, False]))
    assert requested_batches == [[0, 1], [0]]
    torch.testing.assert_close(all_idle_action, torch.zeros((NUM_ENVS, ACTION_DIM)))
    assert scheduler.idle_steps.tolist() == [1, ACTION_CHUNK_LENGTH + 1]

    # Reactivating both envs fetches fresh chunks for both.
    scheduler.get_action(fetch, active_env_mask=torch.tensor([True, True]))
    assert requested_batches == [[0, 1], [0], [0, 1]]


# --------------------------- SyncedBatchActionScheduler --------------------------


def test_synced_batch_scheduler_fetches_only_when_all_envs_need_a_chunk():
    from isaaclab_arena.policy.action_scheduling import SyncedBatchActionScheduler

    scheduler = SyncedBatchActionScheduler(NUM_ENVS, ACTION_CHUNK_LENGTH, ACTION_HORIZON, ACTION_DIM, device="cpu")
    chunk = _make_chunk()
    hold = torch.full((NUM_ENVS, ACTION_DIM), -1.0)

    fetch_calls = 0

    def fetch(env_ids: torch.Tensor) -> torch.Tensor:
        nonlocal fetch_calls
        fetch_calls += 1
        return chunk[env_ids]

    # First call: every env needs a chunk → exactly one fetch.
    a0 = scheduler.get_action(fetch, hold)
    assert fetch_calls == 1
    torch.testing.assert_close(a0, chunk[:, 0])

    # Subsequent calls within the chunk: no further fetches, just stepping.
    for k in range(1, ACTION_CHUNK_LENGTH):
        a = scheduler.get_action(fetch, hold)
        torch.testing.assert_close(a, chunk[:, k])
    assert fetch_calls == 1

    # Chunk exhausted → next call triggers a new fetch.
    scheduler.get_action(fetch, hold)
    assert fetch_calls == 2


def test_synced_batch_scheduler_holds_waiting_envs_after_partial_reset():
    from isaaclab_arena.policy.action_scheduling import SyncedBatchActionScheduler

    scheduler = SyncedBatchActionScheduler(NUM_ENVS, ACTION_CHUNK_LENGTH, ACTION_HORIZON, ACTION_DIM, device="cpu")
    chunk = _make_chunk()
    hold = torch.tensor([[10.0, 11.0, 12.0], [20.0, 21.0, 22.0]])

    fetch_calls = 0

    def fetch(env_ids: torch.Tensor) -> torch.Tensor:
        nonlocal fetch_calls
        fetch_calls += 1
        return chunk[env_ids]

    # Bring everyone in sync, take one step.
    scheduler.get_action(fetch, hold)  # fetch happens here
    assert fetch_calls == 1

    # Reset env 1; env 0 still has chunk to play.
    scheduler.reset(torch.tensor([1]))

    a = scheduler.get_action(fetch, hold)
    # No new fetch — env 0 is not yet exhausted, so .all() is False.
    assert fetch_calls == 1
    # env 0 advances to chunk[0, 1]; env 1 is waiting and gets the hold action.
    torch.testing.assert_close(a[0], chunk[0, 1])
    torch.testing.assert_close(a[1], hold[1])


def test_synced_batch_scheduler_fetches_only_active_envs_and_handles_all_idle():
    from isaaclab_arena.policy.action_scheduling import SyncedBatchActionScheduler

    scheduler = SyncedBatchActionScheduler(NUM_ENVS, ACTION_CHUNK_LENGTH, ACTION_HORIZON, ACTION_DIM, device="cpu")
    chunk = _make_chunk()
    hold = torch.tensor([[10.0, 11.0, 12.0], [20.0, 21.0, 22.0]])
    requested_batches: list[list[int]] = []

    def fetch(env_ids: torch.Tensor) -> torch.Tensor:
        requested_batches.append(env_ids.tolist())
        return chunk[env_ids]

    # Step 0 with both active fetches both envs.
    scheduler.get_action(fetch, hold, active_env_mask=torch.tensor([True, True]))
    assert requested_batches == [[0, 1]]

    # Env 1 becomes idle; once env 0 exhausts its chunk, only env 0 is requested.
    active_mask = torch.tensor([True, False])
    for _ in range(ACTION_CHUNK_LENGTH):
        action = scheduler.get_action(fetch, hold, active_env_mask=active_mask)
        torch.testing.assert_close(action[1], hold[1])

    assert requested_batches == [[0, 1], [0]]
    assert scheduler.idle_steps.tolist() == [0, ACTION_CHUNK_LENGTH]

    # When every env is idle, no server fetch is triggered.
    all_idle_action = scheduler.get_action(fetch, hold, active_env_mask=torch.tensor([False, False]))
    assert requested_batches == [[0, 1], [0]]
    torch.testing.assert_close(all_idle_action, hold)
    assert scheduler.idle_steps.tolist() == [1, ACTION_CHUNK_LENGTH + 1]
