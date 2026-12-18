# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for standalone MDP2 episode export."""

import torch

import pytest

from isaaclab_arena.recording.episode_results import read_episode_records, write_mdp2_episode_records
from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def test_failed_export_preserves_previous_recording(tmp_path):
    path = tmp_path / "episodes.jsonl"
    previous = '{"world": 7}\n'
    path.write_text(previous)
    records = {"world": torch.tensor([0, 1]), "metric": torch.tensor([1.0, float("nan")])}
    with pytest.raises(ValueError, match="JSON"):
        write_mdp2_episode_records(records, path)
    assert path.read_text() == previous
    assert list(tmp_path.iterdir()) == [path]


def test_export_preserves_order_across_batches(tmp_path):
    path = tmp_path / "episodes.jsonl"
    episodes = torch.arange(2051)
    write_mdp2_episode_records({"world": episodes % 2, "episode_number": episodes}, path)
    rows = read_episode_records(path)
    assert [row["episode_number"] for row in rows] == episodes.tolist()
    assert all("variations" not in row for row in rows)


def _test_independent_build_samples(simulation_app, path):
    from isaaclab_arena.variations.mdp2_variation import MDP2VariationRecorder

    samples = {"light.intensity": [777.0]}
    recorder = MDP2VariationRecorder(samples, replay_row_count=0)
    samples["light.intensity"][0] = -1.0
    first = recorder.episode_fields({})
    assert first["variations"]["light.intensity"] == [777.0]
    first["variations"]["light.intensity"][0] = -2.0
    assert recorder.episode_fields({})["variations"]["light.intensity"] == [777.0]

    write_mdp2_episode_records({"world": torch.tensor([1, 0])}, path, recorder)
    rows = read_episode_records(path)
    assert [row["variations"]["light.intensity"] for row in rows] == [[777.0], [777.0]]
    return True


def test_independent_build_samples(tmp_path):
    assert run_function_with_persistent_simulation_app(
        _test_independent_build_samples, path=tmp_path / "episodes.jsonl"
    )
