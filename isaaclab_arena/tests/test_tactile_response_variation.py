# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from types import SimpleNamespace

import pytest
from isaaclab.managers import ObservationGroupCfg, ObservationManager, ObservationTermCfg
from isaaclab.utils.configclass import configclass

from isaaclab_arena.variations.tactile_response_variation import (
    TACTILE_RESPONSE_DIM,
    ApplyTactileResponseFromSampler,
    TactileResponseNoiseModel,
    TactileResponseVariation,
    TactileResponseVariationCfg,
    apply_tactile_response,
)
from isaaclab_arena.variations.uniform_sampler import UniformSamplerCfg


def _const_tactile(env: SimpleNamespace, value: float = 100.0) -> torch.Tensor:
    return torch.full((env.num_envs, 5, 4, 3), value, device=env.device, dtype=torch.float32)


def _make_obs_cfg(*, include_left: bool = False):
    @configclass
    class TactileGroupCfg(ObservationGroupCfg):
        right: ObservationTermCfg = ObservationTermCfg(func=_const_tactile, params={"value": 100.0})

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class BimanualTactileGroupCfg(ObservationGroupCfg):
        right: ObservationTermCfg = ObservationTermCfg(func=_const_tactile, params={"value": 100.0})
        left: ObservationTermCfg = ObservationTermCfg(func=_const_tactile, params={"value": 50.0})

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = False

    @configclass
    class ObservationsCfg:
        tactile: ObservationGroupCfg = BimanualTactileGroupCfg() if include_left else TactileGroupCfg()

    return ObservationsCfg()


def _make_env_with_obs_manager(obs_cfg, num_envs: int = 4) -> SimpleNamespace:
    env = SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        sim=SimpleNamespace(is_playing=lambda: True),
        scene={},
    )
    env.observation_manager = ObservationManager(obs_cfg, env)
    return env


def test_tactile_response_variation_end_to_end_with_observation_manager() -> None:
    obs_cfg = _make_obs_cfg()
    cfg = TactileResponseVariationCfg(
        enabled=True,
        sampler_cfg=UniformSamplerCfg(
            low=[0.8, 0.0, 0.0, -2.0],
            high=[1.2, 0.0, 0.0, 2.0],
        ),
    )
    variation = TactileResponseVariation(obs_cfg, group_name="tactile", term_name="right", cfg=cfg)
    variation.configure_at_build_time(seed=42, variation_key="robot.tactile_response_tactile_right")

    assert obs_cfg.tactile.enable_corruption is True
    event_name, event_cfg = variation.build_event_cfg()
    assert event_name == "tactile_right_tactile_response_tactile_right_variation"
    assert event_cfg.mode == "reset"

    env = _make_env_with_obs_manager(obs_cfg, num_envs=4)
    term = ApplyTactileResponseFromSampler(event_cfg, env)

    # Before reset, the NoiseModel defaults to identity [1, 0, 0, 0].
    obs_identity = env.observation_manager.compute()["tactile"]["right"]
    assert torch.allclose(obs_identity, torch.full((4, 5, 4, 3), 100.0))

    # Full reset draws per-env parameters and ObservationManager.compute() applies them.
    term(env, None, **event_cfg.params)
    noise_model = env.observation_manager.cfg.tactile.right.noise.func
    assert isinstance(noise_model, TactileResponseNoiseModel)
    first_params = noise_model.params.clone()
    assert first_params.shape == (4, TACTILE_RESPONSE_DIM)
    assert torch.all((first_params[:, 0] >= 0.8) & (first_params[:, 0] <= 1.2))
    assert torch.all((first_params[:, 3] >= -2.0) & (first_params[:, 3] <= 2.0))

    obs_after_full = env.observation_manager.compute()["tactile"]["right"]
    expected_full = (100.0 * first_params[:, 0] + first_params[:, 3]).view(4, 1, 1, 1).expand_as(obs_after_full)
    assert torch.allclose(obs_after_full, expected_full, atol=1e-5)

    # Partial reset mutates only env_ids [1, 3] and leaves [0, 2] untouched.
    term(env, torch.tensor([1, 3]), **event_cfg.params)
    assert torch.equal(noise_model.params[0], first_params[0])
    assert torch.equal(noise_model.params[2], first_params[2])
    assert not torch.equal(noise_model.params[1], first_params[1])

    obs_after_partial = env.observation_manager.compute()["tactile"]["right"]
    assert torch.equal(obs_after_partial[0], obs_after_full[0])
    assert torch.equal(obs_after_partial[2], obs_after_full[2])
    assert not torch.equal(obs_after_partial[1], obs_after_full[1])


def test_multiple_tactile_variations_isolated_and_duplicate_term_rejected() -> None:
    obs_cfg = _make_obs_cfg(include_left=True)
    right_var = TactileResponseVariation(
        obs_cfg,
        group_name="tactile",
        term_name="right",
        cfg=TactileResponseVariationCfg(
            enabled=True,
            sampler_cfg=UniformSamplerCfg(low=[1.5, 0.0, 0.0, 0.0], high=[1.5, 0.0, 0.0, 0.0]),
        ),
    )
    left_var = TactileResponseVariation(
        obs_cfg,
        group_name="tactile",
        term_name="left",
        cfg=TactileResponseVariationCfg(
            enabled=True,
            sampler_cfg=UniformSamplerCfg(low=[0.5, 0.0, 0.0, 0.0], high=[0.5, 0.0, 0.0, 0.0]),
        ),
    )
    right_var.configure_at_build_time(seed=1, variation_key="robot.right_tactile")
    left_var.configure_at_build_time(seed=2, variation_key="robot.left_tactile")

    # Attaching a second variation to an observation term that already owns a noise model fails fast.
    dup_var = TactileResponseVariation(
        obs_cfg,
        group_name="tactile",
        term_name="right",
        cfg=TactileResponseVariationCfg(enabled=True),
        name="duplicate_right",
    )
    with pytest.raises(AssertionError, match="already has a noise configuration"):
        dup_var.configure_at_build_time(seed=3, variation_key="robot.duplicate_right")

    env = _make_env_with_obs_manager(obs_cfg, num_envs=2)
    _, right_event = right_var.build_event_cfg()
    _, left_event = left_var.build_event_cfg()
    ApplyTactileResponseFromSampler(right_event, env)(env, None, **right_event.params)
    ApplyTactileResponseFromSampler(left_event, env)(env, None, **left_event.params)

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
def test_tactile_response_variation_eagerly_rejects_invalid_bounds(
    bad_low: list[float],
    bad_high: list[float],
) -> None:
    obs_cfg = _make_obs_cfg()
    cfg = TactileResponseVariationCfg(
        enabled=True,
        sampler_cfg=UniformSamplerCfg(low=bad_low, high=bad_high),
    )
    with pytest.raises(AssertionError):
        TactileResponseVariation(obs_cfg, group_name="tactile", term_name="right", cfg=cfg)


def test_apply_tactile_response_scaling_dropout_and_determinism() -> None:
    raw = torch.full((2, 5, 4, 3), 100.0, dtype=torch.float32)

    # Env 0: pure gain=1.5, offset=+10 -> 160; Env 1: dropout_prob=1.0 -> all zeros.
    params = torch.tensor(
        [
            [1.5, 0.0, 0.0, 10.0],
            [1.0, 1.0, 0.0, 5.0],
        ],
        dtype=torch.float32,
    )
    out = apply_tactile_response(raw, params, max_value=255.0)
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
    out_a = apply_tactile_response(raw, noisy_params, max_value=255.0, generator=gen_a)
    out_b = apply_tactile_response(raw, noisy_params, max_value=255.0, generator=gen_b)
    assert torch.equal(out_a, out_b)
    assert float(out_a.min()) >= 0.0
    assert float(out_a.max()) <= 255.0
    # Env 0 drops some, but not all, taxels, and noise moves the kept readings off the noise-free 100.
    kept_env0 = out_a[0][out_a[0] != 0.0]
    assert 0 < kept_env0.numel() < out_a[0].numel()
    assert not torch.allclose(kept_env0, torch.full_like(kept_env0, 100.0))


def test_tactile_response_variation_replay_exact_match() -> None:
    obs_cfg_rec = _make_obs_cfg()
    cfg = TactileResponseVariationCfg(
        enabled=True,
        sampler_cfg=UniformSamplerCfg(
            low=[0.7, 0.0, 0.0, -4.0],
            high=[1.3, 0.0, 0.0, 4.0],
        ),
    )
    variation = TactileResponseVariation(obs_cfg_rec, group_name="tactile", term_name="right", cfg=cfg)
    variation.configure_at_build_time(seed=77, variation_key="robot.tactile_response")

    recorded: list[list[float]] = []

    def _record_listener(sample: torch.Tensor, _env_ids: torch.Tensor | None) -> None:
        recorded.extend(sample.detach().cpu().tolist())

    variation.add_sample_listener(_record_listener)
    _, event_cfg = variation.build_event_cfg()

    env_rec = _make_env_with_obs_manager(obs_cfg_rec, num_envs=3)
    ApplyTactileResponseFromSampler(event_cfg, env_rec)(env_rec, None, **event_cfg.params)
    expected_obs = env_rec.observation_manager.compute()["tactile"]["right"].clone()
    assert len(recorded) == 3

    # Replay rejects out-of-range recorded samples eagerly.
    obs_cfg_rep = _make_obs_cfg()
    variation_replay = TactileResponseVariation(obs_cfg_rep, group_name="tactile", term_name="right", cfg=cfg)
    with pytest.raises(AssertionError):
        variation_replay.validate_replay_samples([[1.0, 1.2, 0.0, 0.0]])

    # Replay valid recorded samples into a fresh ObservationManager and verify identical observations.
    variation_replay.validate_replay_samples(recorded)
    variation_replay.configure_at_build_time(seed=999, variation_key="robot.tactile_response")
    cursor = {"idx": 0}

    def _replay_sampler(num_samples: int, _env_ids: torch.Tensor | None) -> list[list[float]]:
        start = cursor["idx"]
        cursor["idx"] += num_samples
        return recorded[start : start + num_samples]

    variation_replay.set_replay_sampler(_replay_sampler)
    _, replay_event_cfg = variation_replay.build_event_cfg()
    env_rep = _make_env_with_obs_manager(obs_cfg_rep, num_envs=3)
    ApplyTactileResponseFromSampler(replay_event_cfg, env_rep)(env_rep, None, **replay_event_cfg.params)
    replayed_obs = env_rep.observation_manager.compute()["tactile"]["right"]
    assert torch.allclose(replayed_obs, expected_obs, atol=1e-6)
