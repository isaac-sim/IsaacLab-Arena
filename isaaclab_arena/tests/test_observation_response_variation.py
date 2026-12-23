# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from types import SimpleNamespace

import pytest
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import GaussianNoiseCfg

from isaaclab_arena.variations.observation_response_variation import (
    OBSERVATION_RESPONSE_DIM,
    ApplyObservationResponseFromSampler,
    ObservationResponseNoiseModel,
    ObservationResponseNoiseModelCfg,
    ObservationResponseParam,
    ObservationResponseVariation,
    ObservationResponseVariationCfg,
    apply_observation_response,
)
from isaaclab_arena.variations.uniform_sampler import UniformSamplerCfg


def _const_obs(env: SimpleNamespace, value: float = 100.0) -> torch.Tensor:
    return torch.full((env.num_envs, 5, 4, 3), value, device=env.device, dtype=torch.float32)


def _signed_obs(env: SimpleNamespace) -> torch.Tensor:
    row = torch.tensor([-5.0, 0.0, 300.0], device=env.device, dtype=torch.float32)
    return row.unsqueeze(0).expand(env.num_envs, -1).clone()


def _make_obs_cfg(*, include_left: bool = False, include_dormant_noisy_sibling: bool = False):
    @configclass
    class SingleGroupCfg(ObservationGroupCfg):
        right: ObservationTermCfg = ObservationTermCfg(func=_const_obs, params={"value": 100.0})

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class BimanualGroupCfg(ObservationGroupCfg):
        right: ObservationTermCfg = ObservationTermCfg(func=_const_obs, params={"value": 100.0})
        left: ObservationTermCfg = ObservationTermCfg(func=_const_obs, params={"value": 50.0})

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class DormantNoisySiblingGroupCfg(ObservationGroupCfg):
        right: ObservationTermCfg = ObservationTermCfg(func=_const_obs, params={"value": 100.0})
        joint_pos: ObservationTermCfg = ObservationTermCfg(
            func=_const_obs,
            params={"value": 1.0},
            noise=GaussianNoiseCfg(std=0.5),
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    if include_dormant_noisy_sibling:
        group = DormantNoisySiblingGroupCfg()
    elif include_left:
        group = BimanualGroupCfg()
    else:
        group = SingleGroupCfg()

    @configclass
    class ObservationsCfg:
        tactile: ObservationGroupCfg = group

    return ObservationsCfg()


def _make_env_with_obs_manager(obs_cfg, num_envs: int = 4) -> SimpleNamespace:
    # ObservationManager imports isaaclab.sensors, which loads pxr. Keep it out of pytest collection.
    from isaaclab.managers import ObservationManager

    env = SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        sim=SimpleNamespace(is_playing=lambda: True),
        scene={},
    )
    env.observation_manager = ObservationManager(obs_cfg, env)
    return env


def test_observation_response_variation_end_to_end_and_config_validate() -> None:
    obs_cfg = _make_obs_cfg()
    cfg = ObservationResponseVariationCfg(
        enabled=True,
        sampler_cfg=UniformSamplerCfg(
            low=[0.8, 0.0, 0.0, -2.0],
            high=[1.2, 0.0, 0.0, 2.0],
        ),
    )
    variation = ObservationResponseVariation(obs_cfg, group_name="tactile", term_name="right", cfg=cfg)
    drawn_samples: list[torch.Tensor] = []
    variation.add_sample_listener(lambda sample, _env_ids: drawn_samples.append(sample.detach().cpu().clone()))
    variation.configure_at_build_time(seed=42, variation_key="robot.observation_response_tactile_right")

    # Verify configclass .validate() succeeds (same pre-manager check run by ManagerBasedEnv.__init__),
    # and rejects missing ObservationResponseNoiseModelCfg.seed or ObservationResponseVariationCfg.sampler_cfg.
    obs_cfg.validate()
    with pytest.raises(TypeError):
        ObservationResponseNoiseModelCfg().validate()
    with pytest.raises(TypeError):
        ObservationResponseVariationCfg().validate()

    assert obs_cfg.tactile.enable_corruption is True
    event_name, event_cfg = variation.build_event_cfg()
    assert event_name == "tactile_right_observation_response_tactile_right_variation"
    assert event_cfg.mode == "reset"

    env = _make_env_with_obs_manager(obs_cfg, num_envs=4)
    term = ApplyObservationResponseFromSampler(event_cfg, env)

    # Before reset, the NoiseModel defaults to identity [1, 0, 0, 0].
    obs_identity = env.observation_manager.compute()["tactile"]["right"]
    assert torch.allclose(obs_identity, torch.full((4, 5, 4, 3), 100.0))

    # Full reset draws per-env parameters and ObservationManager.compute() applies them.
    term(env, None, **event_cfg.params)
    noise_model = env.observation_manager.cfg.tactile.right.noise.func
    assert isinstance(noise_model, ObservationResponseNoiseModel)
    assert len(drawn_samples) == 1
    first_params = drawn_samples[0]
    assert first_params.shape == (4, OBSERVATION_RESPONSE_DIM)
    gain_col = first_params[:, ObservationResponseParam.GAIN_SCALE]
    offset_col = first_params[:, ObservationResponseParam.BASELINE_OFFSET]
    assert torch.all((gain_col >= 0.8) & (gain_col <= 1.2))
    assert torch.all((offset_col >= -2.0) & (offset_col <= 2.0))

    obs_after_full = env.observation_manager.compute()["tactile"]["right"]
    expected_full = (100.0 * gain_col + offset_col).view(4, 1, 1, 1).expand_as(obs_after_full)
    assert torch.allclose(obs_after_full, expected_full, atol=1e-5)

    # Partial reset mutates only env_ids [1, 3] and leaves [0, 2] untouched.
    term(env, torch.tensor([1, 3]), **event_cfg.params)
    assert len(drawn_samples) == 2
    assert drawn_samples[1].shape == (2, OBSERVATION_RESPONSE_DIM)
    assert not torch.equal(drawn_samples[1][0], first_params[1])

    obs_after_partial = env.observation_manager.compute()["tactile"]["right"]
    assert torch.equal(obs_after_partial[0], obs_after_full[0])
    assert torch.equal(obs_after_partial[2], obs_after_full[2])
    assert not torch.equal(obs_after_partial[1], obs_after_full[1])


def test_identity_preserves_signed_and_large_values_without_clamp() -> None:
    @configclass
    class SignedGroupCfg(ObservationGroupCfg):
        force: ObservationTermCfg = ObservationTermCfg(func=_signed_obs)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class SignedObsCfg:
        sensors: ObservationGroupCfg = SignedGroupCfg()

    obs_cfg = SignedObsCfg()
    variation = ObservationResponseVariation(
        obs_cfg,
        group_name="sensors",
        term_name="force",
        cfg=ObservationResponseVariationCfg(
            sampler_cfg=UniformSamplerCfg(low=[0.9, 0.0, 0.0, -1.0], high=[1.1, 0.0, 0.0, 1.0])
        ),
    )
    variation.configure_at_build_time(seed=7, variation_key="robot.force_response")
    obs_cfg.validate()

    env = _make_env_with_obs_manager(obs_cfg, num_envs=2)
    obs = env.observation_manager.compute()["sensors"]["force"]
    expected = torch.tensor([[-5.0, 0.0, 300.0], [-5.0, 0.0, 300.0]])
    assert torch.equal(obs, expected)


def test_variation_seeded_noise_is_isolated_from_global_torch_rng() -> None:
    cfg = ObservationResponseVariationCfg(
        enabled=True,
        sampler_cfg=UniformSamplerCfg(
            low=[1.0, 0.2, 2.5, 0.0],
            high=[1.0, 0.2, 2.5, 0.0],
        ),
    )

    obs_cfg_a = _make_obs_cfg()
    var_a = ObservationResponseVariation(obs_cfg_a, group_name="tactile", term_name="right", cfg=cfg)
    var_a.configure_at_build_time(seed=123, variation_key="robot.tactile_right")
    _, event_a = var_a.build_event_cfg()
    env_a = _make_env_with_obs_manager(obs_cfg_a, num_envs=3)
    ApplyObservationResponseFromSampler(event_a, env_a)(env_a, None, **event_a.params)
    out_a1 = env_a.observation_manager.compute()["tactile"]["right"].clone()
    out_a2 = env_a.observation_manager.compute()["tactile"]["right"].clone()

    # Advance global PyTorch RNG arbitrarily between construction, reset, and compute calls.
    torch.manual_seed(99999)
    _ = torch.randn(1024)
    obs_cfg_b = _make_obs_cfg()
    var_b = ObservationResponseVariation(obs_cfg_b, group_name="tactile", term_name="right", cfg=cfg)
    var_b.configure_at_build_time(seed=123, variation_key="robot.tactile_right")
    _, event_b = var_b.build_event_cfg()
    env_b = _make_env_with_obs_manager(obs_cfg_b, num_envs=3)
    _ = torch.rand(2048)
    ApplyObservationResponseFromSampler(event_b, env_b)(env_b, None, **event_b.params)
    _ = torch.randn(4096)
    out_b1 = env_b.observation_manager.compute()["tactile"]["right"].clone()
    _ = torch.rand(512)
    out_b2 = env_b.observation_manager.compute()["tactile"]["right"].clone()

    assert torch.equal(out_a1, out_b1)
    assert torch.equal(out_a2, out_b2)
    assert not torch.equal(out_a1, out_a2)

    # A different environment seed gives a different noise stream even when sampled parameters are identical.
    obs_cfg_c = _make_obs_cfg()
    var_c = ObservationResponseVariation(obs_cfg_c, group_name="tactile", term_name="right", cfg=cfg)
    var_c.configure_at_build_time(seed=124, variation_key="robot.tactile_right")
    _, event_c = var_c.build_event_cfg()
    env_c = _make_env_with_obs_manager(obs_cfg_c, num_envs=3)
    ApplyObservationResponseFromSampler(event_c, env_c)(env_c, None, **event_c.params)
    assert not torch.equal(env_c.observation_manager.compute()["tactile"]["right"], out_a1)

    # Another variation key under the same environment seed also gives a different noise stream.
    obs_cfg_d = _make_obs_cfg()
    var_d = ObservationResponseVariation(obs_cfg_d, group_name="tactile", term_name="right", cfg=cfg)
    var_d.configure_at_build_time(seed=123, variation_key="robot.tactile_left")
    _, event_d = var_d.build_event_cfg()
    env_d = _make_env_with_obs_manager(obs_cfg_d, num_envs=3)
    ApplyObservationResponseFromSampler(event_d, env_d)(env_d, None, **event_d.params)
    assert not torch.equal(env_d.observation_manager.compute()["tactile"]["right"], out_a1)


def test_multiple_variations_isolated_and_conflicts_rejected() -> None:
    unit_cfg = ObservationResponseVariationCfg(
        enabled=True,
        sampler_cfg=UniformSamplerCfg(low=[1.0, 0.0, 0.0, 0.0], high=[1.0, 0.0, 0.0, 0.0]),
    )
    # Fail fast if enabling corruption on a group with enable_corruption=False would activate sibling term noise.
    noisy_sibling_cfg = _make_obs_cfg(include_dormant_noisy_sibling=True)
    sibling_var = ObservationResponseVariation(noisy_sibling_cfg, group_name="tactile", term_name="right", cfg=unit_cfg)
    with pytest.raises(AssertionError, match="would also turn on noise for"):
        sibling_var.configure_at_build_time(seed=1, variation_key="robot.right_tactile")

    # Two variations on distinct terms in a clean group stay isolated; duplicate attachment to one term fails fast.
    obs_cfg = _make_obs_cfg(include_left=True)
    right_var = ObservationResponseVariation(
        obs_cfg,
        group_name="tactile",
        term_name="right",
        cfg=ObservationResponseVariationCfg(
            enabled=True,
            sampler_cfg=UniformSamplerCfg(low=[1.5, 0.0, 0.0, 0.0], high=[1.5, 0.0, 0.0, 0.0]),
        ),
    )
    left_var = ObservationResponseVariation(
        obs_cfg,
        group_name="tactile",
        term_name="left",
        cfg=ObservationResponseVariationCfg(
            enabled=True,
            sampler_cfg=UniformSamplerCfg(low=[0.5, 0.0, 0.0, 0.0], high=[0.5, 0.0, 0.0, 0.0]),
        ),
    )
    right_var.configure_at_build_time(seed=1, variation_key="robot.right_tactile")
    left_var.configure_at_build_time(seed=2, variation_key="robot.left_tactile")
    first_right_noise_cfg = obs_cfg.tactile.right.noise
    assert isinstance(first_right_noise_cfg, ObservationResponseNoiseModelCfg)

    # Reconfiguring the same variation on a second build replaces its own attached noise config with a fresh seed.
    right_var.configure_at_build_time(seed=10, variation_key="robot.right_tactile")
    second_right_noise_cfg = obs_cfg.tactile.right.noise
    assert isinstance(second_right_noise_cfg, ObservationResponseNoiseModelCfg)
    assert second_right_noise_cfg is not first_right_noise_cfg
    assert second_right_noise_cfg.seed != first_right_noise_cfg.seed
    obs_cfg.validate()

    dup_var = ObservationResponseVariation(
        obs_cfg,
        group_name="tactile",
        term_name="right",
        cfg=unit_cfg,
        name="duplicate_right",
    )
    with pytest.raises(AssertionError, match="already has a noise configuration"):
        dup_var.configure_at_build_time(seed=3, variation_key="robot.duplicate_right")

    env = _make_env_with_obs_manager(obs_cfg, num_envs=2)
    _, right_event = right_var.build_event_cfg()
    _, left_event = left_var.build_event_cfg()
    ApplyObservationResponseFromSampler(right_event, env)(env, None, **right_event.params)
    ApplyObservationResponseFromSampler(left_event, env)(env, None, **left_event.params)

    obs = env.observation_manager.compute()["tactile"]
    assert torch.allclose(obs["right"], torch.full_like(obs["right"], 150.0))
    assert torch.allclose(obs["left"], torch.full_like(obs["left"], 25.0))


@pytest.mark.parametrize(
    "bad_low,bad_high",
    [
        ([-0.1, 0.0, 0.0, 0.0], [1.2, 0.0, 0.0, 0.0]),  # crosses negative gain_scale
        ([1.0, 0.0, 0.0, 0.0], [1.0, 1.01, 0.0, 0.0]),  # crosses dropout_prob > 1
        ([1.0, -0.05, 0.0, 0.0], [1.0, 0.2, 0.0, 0.0]),  # crosses dropout_prob < 0
        ([1.0, 0.0, -0.01, 0.0], [1.0, 0.0, 1.0, 0.0]),  # crosses negative noise_std
    ],
)
def test_observation_response_variation_eagerly_rejects_invalid_bounds(
    bad_low: list[float],
    bad_high: list[float],
) -> None:
    obs_cfg = _make_obs_cfg()
    cfg = ObservationResponseVariationCfg(
        enabled=True,
        sampler_cfg=UniformSamplerCfg(low=bad_low, high=bad_high),
    )
    with pytest.raises(AssertionError):
        ObservationResponseVariation(obs_cfg, group_name="tactile", term_name="right", cfg=cfg)


def test_apply_observation_response_scaling_dropout_and_determinism() -> None:
    raw = torch.full((2, 5, 4, 3), 100.0, dtype=torch.float32)

    # Env 0: pure gain=1.5, offset=+10 -> 160; Env 1: dropout_prob=1.0 -> all zeros.
    params = torch.tensor(
        [
            [1.5, 0.0, 0.0, 10.0],
            [1.0, 1.0, 0.0, 5.0],
        ],
        dtype=torch.float32,
    )
    out = apply_observation_response(raw, params, generator=torch.Generator().manual_seed(0))
    assert out.shape == raw.shape
    assert torch.allclose(out[0], torch.full((5, 4, 3), 160.0))
    assert torch.all(out[1] == 0.0)

    # Noise and partial dropout are reproducible under an explicit generator and measurably perturb readings.
    noisy_params = torch.tensor(
        [
            [1.0, 0.25, 5.0, 0.0],
            [1.2, 0.10, 2.0, -3.0],
        ],
        dtype=torch.float32,
    )
    gen_a = torch.Generator().manual_seed(1234)
    gen_b = torch.Generator().manual_seed(1234)
    out_a = apply_observation_response(raw, noisy_params, generator=gen_a)
    out_b = apply_observation_response(raw, noisy_params, generator=gen_b)
    assert torch.equal(out_a, out_b)
    # Env 0 drops some, but not all, elements, and noise moves the kept readings off the noise-free 100.
    kept_env0 = out_a[0][out_a[0] != 0.0]
    assert 0 < kept_env0.numel() < out_a[0].numel()
    assert not torch.allclose(kept_env0, torch.full_like(kept_env0, 100.0))


def test_observation_response_variation_replay_exact_match() -> None:
    obs_cfg_rec = _make_obs_cfg()
    cfg = ObservationResponseVariationCfg(
        enabled=True,
        sampler_cfg=UniformSamplerCfg(
            low=[0.7, 0.0, 0.0, -4.0],
            high=[1.3, 0.0, 0.0, 4.0],
        ),
    )
    variation = ObservationResponseVariation(obs_cfg_rec, group_name="tactile", term_name="right", cfg=cfg)
    variation.configure_at_build_time(seed=77, variation_key="robot.observation_response")

    recorded: list[list[float]] = []

    def _record_listener(sample: torch.Tensor, _env_ids: torch.Tensor | None) -> None:
        recorded.extend(sample.detach().cpu().tolist())

    variation.add_sample_listener(_record_listener)
    _, event_cfg = variation.build_event_cfg()

    env_rec = _make_env_with_obs_manager(obs_cfg_rec, num_envs=3)
    ApplyObservationResponseFromSampler(event_cfg, env_rec)(env_rec, None, **event_cfg.params)
    expected_obs = env_rec.observation_manager.compute()["tactile"]["right"].clone()
    assert len(recorded) == 3

    # Replay rejects out-of-range recorded samples eagerly.
    obs_cfg_rep = _make_obs_cfg()
    variation_replay = ObservationResponseVariation(obs_cfg_rep, group_name="tactile", term_name="right", cfg=cfg)
    with pytest.raises(AssertionError):
        variation_replay.validate_replay_samples([[1.0, 1.2, 0.0, 0.0]])

    # Replay valid recorded samples into a fresh ObservationManager under a different seed
    # and verify identical observations driven by the replayed rows.
    variation_replay.validate_replay_samples(recorded)
    variation_replay.configure_at_build_time(seed=78, variation_key="robot.observation_response")
    cursor = {"idx": 0}

    def _replay_sampler(num_samples: int, _env_ids: torch.Tensor | None) -> list[list[float]]:
        start = cursor["idx"]
        cursor["idx"] += num_samples
        return recorded[start : start + num_samples]

    variation_replay.set_replay_sampler(_replay_sampler)
    _, replay_event_cfg = variation_replay.build_event_cfg()
    env_rep = _make_env_with_obs_manager(obs_cfg_rep, num_envs=3)
    ApplyObservationResponseFromSampler(replay_event_cfg, env_rep)(env_rep, None, **replay_event_cfg.params)
    replayed_obs = env_rep.observation_manager.compute()["tactile"]["right"]
    assert cursor["idx"] == len(recorded)
    assert torch.allclose(replayed_obs, expected_obs, atol=1e-6)
