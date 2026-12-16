# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import torch
from types import SimpleNamespace

import pytest
from isaaclab_experimental import mdp2

from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
from isaaclab_arena.mdp2.env_builder import _assert_terms_capturable, assert_mdp2_buildable
from isaaclab_arena.mdp2.placement import LAYOUT_EVENT_NAME
from isaaclab_arena.utils.physics_backend import PhysicsBackend


def _builder(**cfg_options) -> SimpleNamespace:
    """Return a stand-in builder of a Newton environment with an embodiment and a task, and the given options."""
    return SimpleNamespace(
        resolved_physics_backend=PhysicsBackend.NEWTON,
        arena_env=SimpleNamespace(embodiment=object(), task=object()),
        hydra_overrides=[],
        get_all_variations=lambda: {},
        cfg=ArenaEnvBuilderCfg(**cfg_options),
    )


def test_assert_mdp2_buildable_accepts_default_options():
    assert_mdp2_buildable(_builder())


@pytest.mark.parametrize(
    "cfg_options, message",
    [
        ({"recorded_variation_samples_path": "samples.jsonl"}, "replay recorded variations"),
        ({"env_cfg_override": {"decimation": 2}}, "env_cfg_override"),
        ({"record_trajectories": True}, "record trajectories"),
        ({"recorder_dataset_filename": "dataset"}, "record trajectories"),
        ({"recorder_dataset_export_dir_path": "/tmp"}, "record trajectories"),
        ({"language_instruction": "Insert the gear."}, "task description"),
    ],
)
def test_assert_mdp2_buildable_rejects_unsupported_options(cfg_options, message):
    with pytest.raises(AssertionError, match=message):
        assert_mdp2_buildable(_builder(**cfg_options))


def test_assert_mdp2_buildable_rejects_unsupported_environments():
    builder = _builder()
    builder.resolved_physics_backend = PhysicsBackend.PHYSX
    with pytest.raises(AssertionError, match="Newton only"):
        assert_mdp2_buildable(builder)
    builder = _builder()
    builder.arena_env.task = None
    with pytest.raises(AssertionError, match="an embodiment and a task"):
        assert_mdp2_buildable(builder)
    builder = _builder()
    builder.hydra_overrides = ["object.color=red"]
    with pytest.raises(AssertionError, match="variation overrides"):
        assert_mdp2_buildable(builder)
    builder = _builder()
    builder.get_all_variations = lambda: {"object": [SimpleNamespace(enabled=True, name="color")]}
    with pytest.raises(AssertionError, match="run variations"):
        assert_mdp2_buildable(builder)


def _zeros(value: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(value)


_CAPTURABLE = mdp2.Term(torch=_zeros)
_NOT_CAPTURABLE = mdp2.Term(torch=_zeros, capturable=False)


def _quantity(term: mdp2.Term) -> mdp2.Quantity:
    return mdp2.Quantity(term, inputs={"value": mdp2.Entity("robot").joint_pos})


def test_assert_terms_capturable_accepts_capturable_terms_and_the_layout_event():
    task_cfg = mdp2.TaskCfg(
        quantities={"zeros": _quantity(_CAPTURABLE), "removed": None},
        terminations={"time_out": mdp2.TimeLimit(episode_length_s=1.0)},
        events={LAYOUT_EVENT_NAME: mdp2.Event(_NOT_CAPTURABLE)},
    )
    _assert_terms_capturable(task_cfg)


@pytest.mark.parametrize(
    "task_cfg",
    [
        mdp2.TaskCfg(quantities={"host_zeros": _quantity(_NOT_CAPTURABLE)}),
        mdp2.TaskCfg(events={"host_event": mdp2.Event(_NOT_CAPTURABLE)}),
        mdp2.TaskCfg(observations={"policy": {"host_zeros": mdp2.Observation(_NOT_CAPTURABLE)}}),
        mdp2.TaskCfg(subtasks={"lift": mdp2.TaskCfg(quantities={"host_zeros": _quantity(_NOT_CAPTURABLE)})}),
    ],
)
def test_assert_terms_capturable_rejects_terms_that_run_on_the_host(task_cfg):
    with pytest.raises(AssertionError, match="on the host"):
        _assert_terms_capturable(task_cfg)


def test_assert_terms_capturable_rejects_a_host_quantity_named_like_the_layout_event():
    task_cfg = mdp2.TaskCfg(quantities={LAYOUT_EVENT_NAME: _quantity(_NOT_CAPTURABLE)})
    with pytest.raises(AssertionError, match="on the host"):
        _assert_terms_capturable(task_cfg)
