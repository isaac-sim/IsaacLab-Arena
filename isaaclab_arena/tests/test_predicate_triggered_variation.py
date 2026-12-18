# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

HEADLESS = True
TRIGGER_STEP = 3
JERK_VELOCITY_X = 1.5


def _condition(env):
    return env.conditions.clone()


def _fake_env(num_envs):
    import torch

    return SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        conditions=torch.zeros(num_envs, dtype=torch.bool),
    )


def _make_term(env, trigger_predicate, sample_values):
    """Return the trigger term, the applied (env id, sample) pairs, and its event params."""
    import torch

    from isaaclab.managers import EventTermCfg

    from isaaclab_arena.variations.predicate_triggered_variation import (
        PREDICATE_TRIGGERED_EVENT_MODE,
        ApplySampleWhenPredicateHolds,
    )
    from isaaclab_arena.variations.sampler_base import SamplerBase

    class InOrderSampler(SamplerBase):
        """Return ``sample_values`` in order, one per drawn row."""

        def __init__(self):
            super().__init__()
            self._remaining_values = iter(sample_values)

        def sample(self, num_samples, env_ids=None):
            result = [next(self._remaining_values) for _ in range(num_samples)]
            self._notify(result, env_ids)
            return result

    sampler = InOrderSampler()
    applied: list[tuple[int, object]] = []

    def apply_sample(_env, env_ids, samples):
        assert len(env_ids) == len(samples), "Each triggered env must receive exactly one sample."
        applied.extend(zip(env_ids.tolist(), samples))

    params = {"trigger_predicate": trigger_predicate, "sampler": sampler, "apply_sample": apply_sample}
    cfg = EventTermCfg(func=ApplySampleWhenPredicateHolds, mode=PREDICATE_TRIGGERED_EVENT_MODE, params=params)
    term = ApplySampleWhenPredicateHolds(cfg, env)
    all_env_ids = torch.arange(env.num_envs)
    return term, applied, params, all_env_ids


def _test_trigger_fires_once_per_episode(simulation_app):
    import torch

    env = _fake_env(num_envs=2)
    term, applied, params, all_env_ids = _make_term(env, _condition, sample_values=["a", "b", "c"])
    term.reset(all_env_ids)

    term(env, all_env_ids, **params)
    assert applied == [], "No trigger may fire while the predicate is false."

    env.conditions[:] = torch.tensor([True, False])
    term(env, all_env_ids, **params)
    assert applied == [(0, "a")], f"Env 0 must apply its own episode sample when its trigger holds; got {applied}."

    env.conditions[:] = True
    term(env, all_env_ids, **params)
    term(env, all_env_ids, **params)
    assert applied == [(0, "a"), (1, "b")], f"Each trigger must fire once per episode; got {applied}."

    # A new episode draws a fresh sample and re-arms the trigger.
    term.reset(torch.tensor([0]))
    term(env, all_env_ids, **params)
    assert applied[-1] == (0, "c"), f"Reset must re-arm env 0 with a new sample; got {applied}."
    return True


def _test_trigger_skips_non_candidate_envs(simulation_app):
    import torch

    env = _fake_env(num_envs=2)
    term, applied, params, all_env_ids = _make_term(env, _condition, sample_values=["a", "b"])
    term.reset(all_env_ids)
    env.conditions[:] = True

    term(env, torch.tensor([1]), **params)
    assert applied == [(1, "b")], f"Only candidate envs may fire; got {applied}."

    # A skipped env stays armed until it is a candidate.
    term(env, all_env_ids, **params)
    assert applied == [(1, "b"), (0, "a")], f"Env 0 must fire once it is a candidate; got {applied}."
    return True


def _test_trigger_requires_consecutive_steps(simulation_app):
    from isaaclab_arena.tasks.predicates.temporal import TrueForConsecutiveStepsCfg

    env = _fake_env(num_envs=1)
    trigger_predicate = TrueForConsecutiveStepsCfg(predicate=_condition, required_steps=3)
    term, applied, params, all_env_ids = _make_term(env, trigger_predicate, sample_values=["a"])
    term.reset(all_env_ids)

    for condition in (True, True, False, True, True):
        env.conditions[0] = condition
        term(env, all_env_ids, **params)
    assert applied == [], f"A broken streak must not fire the trigger; got {applied}."

    env.conditions[0] = True
    term(env, all_env_ids, **params)
    assert applied == [(0, "a")], f"Three consecutive true steps must fire the trigger; got {applied}."
    return True


def _past_trigger_step(env):
    return env.episode_length_buf >= TRIGGER_STEP


def _get_jerk_test_environment(*, enabled: bool):
    """Build a scene-only env with a sphere dropped from 2 m and a jerk fired at ``TRIGGER_STEP``."""
    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.utils.pose import Pose
    from isaaclab_arena.variations.object_jerk_variation import ObjectJerkVariation, ObjectJerkVariationCfg
    from isaaclab_arena.variations.uniform_sampler import UniformSamplerCfg

    sphere = AssetRegistry().get_asset_by_name("sphere")()
    sphere.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 2.0)))
    jerk_velocity = [JERK_VELOCITY_X, 0.0, 0.0, 0.0, 0.0, 0.0]
    sphere.add_variation(
        ObjectJerkVariation(
            sphere.name,
            trigger_predicate=_past_trigger_step,
            cfg=ObjectJerkVariationCfg(
                enabled=enabled,
                sampler_cfg=UniformSamplerCfg(low=jerk_velocity, high=jerk_velocity),
            ),
        )
    )
    return IsaacLabArenaEnvironment(name="test_object_jerk_variation", scene=Scene(assets=[sphere]))


def _get_sphere_velocity_x(env):
    return float(env.unwrapped.scene["sphere"].data.root_lin_vel_w.torch[0, 0])


def _test_object_jerk_variation_fires_on_predicate(simulation_app):
    import torch

    from isaaclab_arena.cli.isaaclab_arena_cli import arena_env_builder_cfg_from_argparse, get_isaaclab_arena_cli_parser
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.variations.predicate_triggered_variation import PREDICATE_TRIGGERED_EVENT_MODE

    args_cli = get_isaaclab_arena_cli_parser().parse_args(["--num_envs", "1"])
    builder_cfg = arena_env_builder_cfg_from_argparse(args_cli)

    env_cfg, _ = ArenaEnvBuilder(_get_jerk_test_environment(enabled=False), builder_cfg).build_env_cfg()
    assert not hasattr(env_cfg.events, "sphere_jerk"), "A disabled jerk variation must not add an event term."

    env = ArenaEnvBuilder(_get_jerk_test_environment(enabled=True), builder_cfg).make_registered()
    try:
        assert PREDICATE_TRIGGERED_EVENT_MODE in env.unwrapped.event_manager.available_modes
        env.reset()
        actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        velocities_x = []
        with torch.inference_mode():
            for _ in range(TRIGGER_STEP + 3):
                env.step(actions)
                velocities_x.append(_get_sphere_velocity_x(env))

        # The predicate first holds after step TRIGGER_STEP, so the jerk shows from the next step on.
        before_jerk = velocities_x[: TRIGGER_STEP - 1]
        after_jerk = velocities_x[TRIGGER_STEP:]
        assert all(abs(v) < 1e-3 for v in before_jerk), f"The sphere moved sideways before the jerk: {velocities_x}."
        assert all(
            abs(v - JERK_VELOCITY_X) < 1e-2 for v in after_jerk
        ), f"The sphere must keep exactly one jerk of {JERK_VELOCITY_X} m/s while airborne: {velocities_x}."

        record = env.unwrapped.variation_recorder["sphere.jerk"]
        sample = record.sample_for_episode(0, env.unwrapped.get_episode_index(0))
        assert sample is not None and float(sample[0]) == JERK_VELOCITY_X, f"Unexpected recorded sample {sample}."
    finally:
        env.close()
    return True


def test_trigger_fires_once_per_episode():
    assert run_function_with_persistent_simulation_app(_test_trigger_fires_once_per_episode, headless=HEADLESS)


def test_trigger_skips_non_candidate_envs():
    assert run_function_with_persistent_simulation_app(_test_trigger_skips_non_candidate_envs, headless=HEADLESS)


def test_trigger_requires_consecutive_steps():
    assert run_function_with_persistent_simulation_app(_test_trigger_requires_consecutive_steps, headless=HEADLESS)


def test_object_jerk_variation_fires_on_predicate():
    assert run_function_with_persistent_simulation_app(
        _test_object_jerk_variation_fires_on_predicate,
        headless=HEADLESS,
    )
