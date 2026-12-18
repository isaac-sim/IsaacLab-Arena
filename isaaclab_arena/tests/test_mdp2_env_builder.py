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
        return build_mdp2_task_cfg(embodiment, task, placement_sampler=None, runtime_variations_cfg=mdp2.TaskCfg())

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
    """Recorded light settings override the seed for the entire build, while gear mass stays live."""
    import json
    import tempfile
    from pathlib import Path

    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.variations.light_direction_variation import quat_xyzw_from_azimuth_elevation
    from isaaclab_arena.variations.variation_base import get_enabled_variations_by_key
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
            hydra_overrides=[
                "light.intensity.enabled=true",
                "light.color.enabled=true",
                "light.color_temperature.enabled=true",
                "directional_light.direction.enabled=true",
                "gear_insertion_medium_gear.mass.enabled=true",
            ],
        )

    def build(builder: ArenaEnvBuilder) -> dict:
        cfg, kwargs = builder.build_env_cfg()
        if builder.cfg.env_type == "mdp2":
            assert not kwargs
            assert "gear_insertion_medium_gear_mass_variation" in cfg.task.events
        else:
            recorder = kwargs["variation_recorder"]
            assert "gear_insertion_medium_gear.mass" in recorder
            assert recorder["light.intensity"].sample_for_episode(1, 2).tolist() == [cfg.scene.light.spawn.intensity]
        snapshot = builder.build_time_variation_samples
        light = cfg.scene.light.spawn
        assert light.enable_color_temperature
        assert snapshot["light.intensity"] == [light.intensity]
        assert snapshot["light.color"] == list(light.color)
        assert snapshot["light.color_temperature"] == [light.color_temperature]
        assert cfg.scene.directional_light.init_state.rot == quat_xyzw_from_azimuth_elevation(
            *snapshot["directional_light.direction"]
        )
        assert "gear_insertion_medium_gear.mass" not in snapshot
        snapshot["light.intensity"][0] = -1.0
        assert builder.build_time_variation_samples["light.intensity"] == [cfg.scene.light.spawn.intensity]
        return builder.build_time_variation_samples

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
    from isaaclab_arena.variations.mdp2_variation import build_runtime_variation_tasks
    from isaaclab_arena.variations.object_mass_variation import ObjectMassVariation
    from isaaclab_arena.variations.recorded_variation_samples import EpisodeVariationRecord

    variations = {"gear.mass": ObjectMassVariation("gear")}
    live = EpisodeReplay([])
    parts = build_runtime_variation_tasks(variations, live)
    task = mdp2.compose(live.build_sample_selection_task_cfg(), *parts.values())
    assert task.events["gear_mass_variation"].term.random
    # A live task can use the same event name without needing replay's episode-number binding.
    task.events[REPLAY_EVENT] = reset_joint_targets_to_default_event(mdp2.Entity("robot"))
    cfg = MDP2RLEnvCfg(task=task, episode_streams=False)
    steps = list(cfg.reset_step)
    live.configure_reset(cfg)
    assert cfg.reset_step == steps

    replay = EpisodeReplay([EpisodeVariationRecord(runtime_samples={"gear.mass": [0.1]})])
    parts = build_runtime_variation_tasks(variations, replay)
    task = mdp2.compose(replay.build_sample_selection_task_cfg(), *parts.values())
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


def _test_mdp2_variation_override(simulation_app, tmp_path, variation, override, replay, message):
    from isaaclab.utils.dict import update_class_from_dict

    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena_environments.gear_insertion_environment import (
        GearInsertionEnvironment,
        GearInsertionEnvironmentCfg,
    )

    arena = GearInsertionEnvironment().build(
        GearInsertionEnvironmentCfg(embodiment="droid_abs_joint_pos", enable_cameras=False, hdr=None)
    )
    original = arena.env_cfg_callback

    def override_settings(cfg):
        cfg = original(cfg)
        update_class_from_dict(cfg, override)
        return cfg

    arena.env_cfg_callback = override_settings
    options = ArenaEnvBuilderCfg(env_type="mdp2", seed=42, solve_relations=False)
    if replay:
        source = tmp_path / "samples.jsonl"
        source.write_text('{"variations":{"light.intensity":[777.0]}}\n')
        options.recorded_variation_samples_path = str(source)
    builder = ArenaEnvBuilder(arena, options, hydra_overrides=[f"{variation}.enabled=true"])
    with pytest.raises(AssertionError, match=message):
        builder.build_env_cfg()
    assert builder.mdp2_variation_recorder is None
    assert builder.build_time_variation_samples == {}
    return True


@pytest.mark.with_newton
@pytest.mark.parametrize(
    "variation, override, replay, message",
    [
        ("light.intensity", {"scene": {"light": {"spawn": {"intensity": 1234.0}}}}, False, "light.intensity.*sampled"),
        ("light.color", {"scene": {"light": {"spawn": {"color": [1.0, 0.0, 0.0]}}}}, False, "light.color.*sampled"),
        (
            "light.color_temperature",
            {"scene": {"light": {"spawn": {"color_temperature": 5500.0}}}},
            False,
            "light.color_temperature.*sampled",
        ),
        (
            "light.color_temperature",
            {"scene": {"light": {"spawn": {"enable_color_temperature": False}}}},
            False,
            "light.color_temperature.*sampled",
        ),
        (
            "directional_light.direction",
            {"scene": {"directional_light": {"init_state": {"rot": [0.0, 0.0, 0.0, 1.0]}}}},
            False,
            "directional_light.direction.*sampled",
        ),
        ("light.intensity", {"episode_streams": False}, True, "episode_streams=True"),
        (
            "gear_insertion_medium_gear.mass",
            {"task": {"quantities": {"gear_insertion_medium_gear_mass_variation": {"record": False}}}},
            False,
            "gear_insertion_medium_gear.mass.*gear_insertion_medium_gear_mass_variation.*record=True",
        ),
    ],
    ids=[
        "overridden-intensity",
        "overridden-color",
        "overridden-temperature",
        "disabled-temperature",
        "overridden-direction",
        "replay-without-episode-streams",
        "disabled-mass-recording",
    ],
)
def test_mdp2_rejects_overrides_that_break_variation_recording(tmp_path, variation, override, replay, message):
    assert run_function_with_persistent_simulation_app(
        _test_mdp2_variation_override,
        tmp_path=tmp_path,
        variation=variation,
        override=override,
        replay=replay,
        message=message,
    )


def _test_mdp2_variation_source(simulation_app, redirect, message) -> bool:
    from isaaclab_experimental import mdp2

    from isaaclab_arena.assets.object_library import GearInsertionBase
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import EmbodimentCamerasCfg
    from isaaclab_arena_environments.gear_insertion_environment import (
        GearInsertionEnvironment,
        GearInsertionEnvironmentCfg,
    )

    arena = GearInsertionEnvironment().build(
        GearInsertionEnvironmentCfg(embodiment="droid_abs_joint_pos", enable_cameras=redirect == "camera", hdr=None)
    )
    original = arena.env_cfg_callback

    def redirect_sample(cfg):
        cfg = original(cfg)
        name = "gear_insertion_medium_gear_mass_variation"
        if redirect == "quantity":
            quantities = cfg.task.quantities
            quantities[name].inputs["value"] = quantities["gear_insertion_base_disappear"].inputs["value"]
        elif redirect == "event":
            base = mdp2.Entity("gear_insertion_base")
            cfg.task.events[name].inputs["body_ids"] = base.bodies(".*")
            cfg.task.events[name].outputs["asset"] = base
        elif redirect == "camera":
            cfg.task.events["wrist_camera_extrinsics_variation"].params["camera_name"] = "external_camera"
        else:
            cfg.scene.gear_insertion_medium_gear.spawn.usd_path = GearInsertionBase.usd_path
        return cfg

    arena.env_cfg_callback = redirect_sample
    builder = ArenaEnvBuilder(
        arena,
        ArenaEnvBuilderCfg(
            env_type="mdp2", seed=42, solve_relations=False, cameras=EmbodimentCamerasCfg(renderer="newton_warp")
        ),
        hydra_overrides=[
            "gear_insertion_medium_gear.mass.enabled=true",
            "gear_insertion_base.disappear.enabled=true",
            "gear_insertion_medium_gear.asset_selection.enabled=true",
            "gear_insertion_medium_gear.asset_selection.sampler_cfg.choices=[gear_insertion_medium_gear]",
        ]
        + (["droid_abs_joint_pos.camera_extrinsics_wrist_camera.enabled=true"] if redirect == "camera" else []),
    )
    with pytest.raises(AssertionError, match=message):
        builder.build_env_cfg()
    assert builder.mdp2_variation_recorder is None
    return True


@pytest.mark.with_newton
@pytest.mark.parametrize(
    "redirect, message",
    [
        ("quantity", "gear_insertion_medium_gear.mass.*source"),
        ("event", "gear_insertion_medium_gear_mass_variation.*changed"),
        ("camera", "wrist_camera_extrinsics_variation.*changed"),
        ("asset", "gear_insertion_medium_gear.asset_selection.*different asset"),
    ],
)
def test_mdp2_rejects_redirected_variation(redirect, message):
    assert run_function_with_persistent_simulation_app(_test_mdp2_variation_source, redirect=redirect, message=message)
