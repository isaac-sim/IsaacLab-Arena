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


def _test_mdp2_physics_presets(simulation_app) -> bool:
    from isaaclab_newton.physics import NewtonCfg
    from isaaclab_ov.physics import OvPhysxCfg

    from isaaclab_arena.mdp2.env_builder import build_mdp2_sim_cfg

    assert isinstance(build_mdp2_sim_cfg(PhysicsBackend.PHYSX).physics, OvPhysxCfg)
    assert isinstance(build_mdp2_sim_cfg(PhysicsBackend.NEWTON).physics, NewtonCfg)
    return True


def test_mdp2_physics_presets():
    assert run_function_with_persistent_simulation_app(_test_mdp2_physics_presets)


def test_assert_mdp2_buildable_rejects_unsupported_environments():
    builder = SimpleNamespace(arena_env=SimpleNamespace(embodiment=object(), task=None))
    with pytest.raises(AssertionError, match="an embodiment and a task"):
        assert_mdp2_buildable(builder)


def _test_assert_terms_capturable(simulation_app) -> bool:
    import torch

    from isaaclab_experimental import mdp2

    from isaaclab_arena.mdp2.env_builder import _assert_terms_capturable
    from isaaclab_arena.mdp2.placement import LAYOUT_EVENT_NAME
    from isaaclab_arena.mdp2.scene_events import background_physics_event
    from isaaclab_arena.scene.scene import Scene

    def zeros(value: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(value)

    capturable = mdp2.Term(torch=zeros)
    not_capturable = mdp2.Term(torch=zeros, capturable=False)

    def quantity(term: mdp2.Term) -> mdp2.Quantity:
        return mdp2.Quantity(term, inputs={"value": mdp2.Entity("robot").joint_pos})

    # Only known reset callbacks may run outside the CUDA graph.
    _assert_terms_capturable(
        mdp2.TaskCfg(
            quantities={"zeros": quantity(capturable), "removed": None},
            terminations={"time_out": mdp2.TimeLimit(episode_length_s=1.0)},
            events={
                LAYOUT_EVENT_NAME: mdp2.Event(not_capturable),
                "reset_background_physics": background_physics_event(Scene()),
            },
        )
    )
    rejected_task_cfgs = [
        mdp2.TaskCfg(quantities={"host_zeros": quantity(not_capturable)}),
        mdp2.TaskCfg(events={"host_event": mdp2.Event(not_capturable)}),
        mdp2.TaskCfg(events={"randomize_asset_positions": mdp2.Event(not_capturable)}),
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
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.tasks.no_task import NoTask
    from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg

    class TestEmbodiment(EmbodimentBase):
        registry_name = "test_embodiment"

        def get_mdp2_task_cfg(self):
            return mdp2.TaskCfg()

    embodiment = TestEmbodiment()

    def build(part):
        task = SimpleNamespace(
            get_mdp2_task_cfg=lambda: part,
            get_termination_cfg=lambda: TaskTerminationCfg(timeout_s=12.5),
            get_tracked_events=list,
        )
        return build_mdp2_task_cfg(
            Scene(), embodiment, task, placement_sampler=None, runtime_variations_cfg=mdp2.TaskCfg()
        )

    for interval in (None, 2.5):
        scene_only = NoTask(episode_length_s=interval)
        cfg = build_mdp2_task_cfg(
            Scene(), embodiment, scene_only, placement_sampler=None, runtime_variations_cfg=mdp2.TaskCfg()
        )
        expected = {} if interval is None else {"time_out": mdp2.TimeLimit(episode_length_s=interval)}
        assert cfg.terminations == expected
        assert scene_only.get_termination_cfg().timeout_s == interval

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


def _test_mdp2_build_time_variation_replay(simulation_app) -> bool:
    """A recorded dome intensity overrides the seed for the entire build, while gear mass stays live."""
    import json
    import tempfile
    from pathlib import Path

    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.variations.variation_base import get_enabled_variations_by_key
    from isaaclab_arena.video.video_recording import add_viewport_visualizer
    from isaaclab_arena_environments.gear_insertion_environment import (
        GearInsertionEnvironment,
        GearInsertionEnvironmentCfg,
    )

    def make_builder(seed: int, env_type: str = "mdp2") -> ArenaEnvBuilder:
        arena = GearInsertionEnvironment().build(
            GearInsertionEnvironmentCfg(embodiment="droid_abs_joint_pos", enable_cameras=False, hdr=None)
        )
        return ArenaEnvBuilder(
            arena,
            ArenaEnvBuilderCfg(env_type=env_type, num_envs=2, seed=seed, solve_relations=False),
            hydra_overrides=["light.intensity.enabled=true", "gear_insertion_medium_gear.mass.enabled=true"],
        )

    def build(builder: ArenaEnvBuilder) -> dict:
        cfg, kwargs = builder.build_env_cfg()
        if builder.cfg.env_type == "mdp2":
            assert not kwargs
            viewer = builder.arena_env.task.get_viewer_cfg()
            add_viewport_visualizer(cfg)
            (view,) = cfg.sim.visualizer_cfgs
            assert (view.eye, view.lookat, view.window.size) == (viewer.eye, viewer.lookat, viewer.resolution)
            assert "gear_insertion_medium_gear_mass_variation" in cfg.task.events
        else:
            recorder = kwargs["variation_recorder"]
            assert "gear_insertion_medium_gear.mass" in recorder
            assert recorder["light.intensity"].sample_for_episode(1, 2).tolist() == [cfg.scene.light.spawn.intensity]
        snapshot = builder.build_time_variation_samples
        assert snapshot == {"light.intensity": [cfg.scene.light.spawn.intensity]}
        snapshot["light.intensity"][0] = -1.0
        assert builder.build_time_variation_samples["light.intensity"] == [cfg.scene.light.spawn.intensity]
        return builder.build_time_variation_samples

    direct = make_builder(seed=42)
    direct.cfg.record_trajectories = True
    with pytest.raises(AssertionError, match="Experiment Runner"):
        direct.make_registered()

    custom = make_builder(seed=42)
    custom.arena_env.episode_recorder_terms["custom_speed"] = custom.arena_env.task.get_episode_recorder_terms()[
        "object_peak_speed"
    ]
    with pytest.raises(AssertionError, match="record=True.*custom_speed"):
        custom.build_env_cfg()

    samples = build(make_builder(seed=42))
    assert build(make_builder(seed=42, env_type="manager_based")) == samples
    assert build(make_builder(seed=7)) != samples
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "samples.jsonl"
        path.write_text(json.dumps({"variations": samples}) + "\n")
        builder = make_builder(seed=7)
        builder.cfg.recorded_variation_samples_path = str(path)
        assert build(builder) == samples

        # Reject mixed input before any variation changes the scene.
        path.write_text(json.dumps({"variations": samples, "placement": {"layout_id": "layout_0"}}) + "\n")
        builder = make_builder(seed=7)
        builder.cfg.recorded_variation_samples_path = str(path)
        intensity = get_enabled_variations_by_key(builder.get_variations_with_overrides())["light.intensity"]
        observed = []
        intensity.add_sample_listener(lambda sample, _env_ids: observed.append(sample))
        with pytest.raises(AssertionError, match="cannot replay recorded placement"):
            builder.build_env_cfg()
        assert builder.build_time_variation_samples == {}
        assert not observed
    return True


@pytest.mark.with_newton
def test_mdp2_build_time_variation_replay():
    assert run_function_with_persistent_simulation_app(_test_mdp2_build_time_variation_replay)


def _test_mdp2_replay_reset_stage(simulation_app) -> bool:
    from isaaclab_experimental import mdp2
    from isaaclab_experimental.envs import MDP2RLEnvCfg, Stage

    from isaaclab_arena.mdp2.embodiment_terms import reset_joint_targets_to_default_event
    from isaaclab_arena.mdp2.episode_replay import REPLAY_EVENT, EpisodeReplay, bind_episode_numbers
    from isaaclab_arena.variations.mdp2_variation import build_runtime_variations_task_cfg
    from isaaclab_arena.variations.object_mass_variation import ObjectMassVariation
    from isaaclab_arena.variations.recorded_variation_samples import EpisodeVariationRecord

    variations = {"gear.mass": ObjectMassVariation("gear")}
    live = EpisodeReplay([])
    task = build_runtime_variations_task_cfg(variations, live)
    assert task.events["gear_mass_variation"].term.random
    # A live task can use the same event name without needing replay's episode-number binding.
    task.events[REPLAY_EVENT] = reset_joint_targets_to_default_event(mdp2.Entity("robot"))
    cfg = MDP2RLEnvCfg(task=task, episode_streams=False)
    steps = list(cfg.reset_step)
    live.configure_reset(cfg)
    assert cfg.reset_step == steps

    replay = EpisodeReplay([EpisodeVariationRecord(runtime_samples={"gear.mass": [0.1]})])
    task = build_runtime_variations_task_cfg(variations, replay)
    assert list(task.events) == [REPLAY_EVENT, "gear_mass_variation"]
    # The replay event provides the sample, so the mass event needs no random stream.
    assert not task.events["gear_mass_variation"].term.random
    cfg = MDP2RLEnvCfg(task=task, episode_streams=True)
    steps = list(cfg.reset_step)
    replay.configure_reset(cfg)
    assert cfg.reset_step == [Stage(bind_episode_numbers), *steps]
    cfg.task.events.pop(REPLAY_EVENT)
    with pytest.raises(AssertionError, match="Missing MDP2 replay event"):
        replay.configure_reset(cfg)
    return True


def test_mdp2_replay_reset_stage():
    assert run_function_with_persistent_simulation_app(_test_mdp2_replay_reset_stage)
