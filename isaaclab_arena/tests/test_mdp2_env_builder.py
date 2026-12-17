# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
from isaaclab_arena.mdp2.env_builder import assert_mdp2_buildable
from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app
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


def _test_assert_terms_capturable(simulation_app) -> bool:
    import torch

    from isaaclab_experimental import mdp2

    from isaaclab_arena.mdp2.env_builder import _assert_terms_capturable
    from isaaclab_arena.mdp2.placement import LAYOUT_EVENT_NAME

    def zeros(value: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(value)

    capturable = mdp2.Term(torch=zeros)
    not_capturable = mdp2.Term(torch=zeros, capturable=False)

    def quantity(term: mdp2.Term) -> mdp2.Quantity:
        return mdp2.Quantity(term, inputs={"value": mdp2.Entity("robot").joint_pos})

    # Capturable terms pass, and so does relation placement's event, the one term allowed to run on the host.
    _assert_terms_capturable(
        mdp2.TaskCfg(
            quantities={"zeros": quantity(capturable), "removed": None},
            terminations={"time_out": mdp2.TimeLimit(episode_length_s=1.0)},
            events={LAYOUT_EVENT_NAME: mdp2.Event(not_capturable)},
        )
    )
    rejected_task_cfgs = [
        mdp2.TaskCfg(quantities={"host_zeros": quantity(not_capturable)}),
        mdp2.TaskCfg(events={"host_event": mdp2.Event(not_capturable)}),
        mdp2.TaskCfg(observations={"policy": {"host_zeros": mdp2.Observation(not_capturable)}}),
        mdp2.TaskCfg(subtasks={"lift": mdp2.TaskCfg(quantities={"host_zeros": quantity(not_capturable)})}),
        # The exception covers the layout event only, not other terms with its name.
        mdp2.TaskCfg(quantities={LAYOUT_EVENT_NAME: quantity(not_capturable)}),
    ]
    for task_cfg in rejected_task_cfgs:
        with pytest.raises(AssertionError, match="on the host"):
            _assert_terms_capturable(task_cfg)
    return True


def test_assert_terms_capturable():
    # Isaac Lab's MDP2 module loads USD, which must not be imported before the SimulationApp starts.
    assert run_function_with_persistent_simulation_app(_test_assert_terms_capturable)


def _test_mdp2_episode_terminations(simulation_app) -> bool:
    from isaaclab.assets import ArticulationCfg
    from isaaclab_experimental import mdp2

    from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
    from isaaclab_arena.mdp2.env_builder import build_mdp2_task_cfg

    class TestEmbodiment(EmbodimentBase):
        registry_name = "test_embodiment"

        def get_mdp2_task_cfg(self):
            return mdp2.TaskCfg()

    embodiment = TestEmbodiment()

    def build(part):
        task = SimpleNamespace(get_mdp2_task_cfg=lambda: part, get_episode_length_s=lambda: 12.5)
        return build_mdp2_task_cfg(embodiment, task, placement_sampler=None, runtime_variations=[])

    timeout_only = build(mdp2.TaskCfg())
    assert timeout_only.terminations == {"time_out": mdp2.TimeLimit(episode_length_s=12.5)}
    tracked = mdp2.Milestone(mdp2.quantities.drop, tracked=True)
    assert "success" not in build(mdp2.compose(drop=tracked)).terminations
    goal = mdp2.Milestone(mdp2.quantities.seated)
    for part in (goal, mdp2.compose(insert=goal, drop=tracked)):
        terms = build(part).terminations
        assert terms["success"].inputs == {"value": mdp2.progress.done}
        assert terms["time_out"].episode_length_s == 12.5
    with pytest.raises(ValueError, match="terminations.time_out"):
        build(timeout_only)

    # The builder checks every articulation even when the embodiment supplies no terminations.
    embodiment.scene_config = SimpleNamespace(left=ArticulationCfg(), right=ArticulationCfg(), camera=None)
    terms = build(goal).terminations
    assert set(terms) == {"time_out", "success", "left_state_non_finite", "right_state_non_finite"}
    for name in ("left", "right"):
        assert terms[f"{name}_state_non_finite"].inputs["joint_pos"] == mdp2.Entity(name).joint_pos
    return True


def test_mdp2_episode_terminations():
    assert run_function_with_persistent_simulation_app(_test_mdp2_episode_terminations)
