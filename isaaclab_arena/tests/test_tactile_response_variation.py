# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from types import SimpleNamespace

import pytest

from isaaclab_arena.variations.tactile_response_variation import (
    DEFAULT_TACTILE_RESPONSE_ATTR,
    TACTILE_RESPONSE_DIM,
    ApplyTactileResponseFromSampler,
    TactileResponseVariation,
    TactileResponseVariationCfg,
    apply_tactile_response,
)
from isaaclab_arena.variations.uniform_sampler import UniformSamplerCfg


def _make_dummy_env(num_envs: int = 4) -> SimpleNamespace:
    return SimpleNamespace(num_envs=num_envs, device=torch.device("cpu"))


def test_tactile_response_variation_partial_and_full_reset() -> None:
    cfg = TactileResponseVariationCfg(
        enabled=True,
        sampler_cfg=UniformSamplerCfg(
            low=[0.8, 0.05, 0.5, -2.0],
            high=[1.2, 0.25, 2.0, 2.0],
        ),
    )
    variation = TactileResponseVariation(asset_name="robot", cfg=cfg)
    variation.configure_at_build_time(seed=42, variation_key="robot.tactile_response")

    event_name, event_cfg = variation.build_event_cfg()
    assert event_name == "robot_tactile_response_variation"
    assert event_cfg.mode == "reset"

    env = _make_dummy_env(num_envs=4)
    term = ApplyTactileResponseFromSampler(event_cfg, env)

    buf = getattr(env, DEFAULT_TACTILE_RESPONSE_ATTR)
    assert buf.shape == (4, TACTILE_RESPONSE_DIM)
    assert torch.allclose(buf[:, 0], torch.ones(4))

    # Full reset populates all environments within bounds.
    term(env, None, **event_cfg.params)
    first_snapshot = buf.clone()
    assert torch.all((first_snapshot[:, 0] >= 0.8) & (first_snapshot[:, 0] <= 1.2))
    assert torch.all((first_snapshot[:, 1] >= 0.05) & (first_snapshot[:, 1] <= 0.25))
    assert torch.all((first_snapshot[:, 2] >= 0.5) & (first_snapshot[:, 2] <= 2.0))
    assert torch.all((first_snapshot[:, 3] >= -2.0) & (first_snapshot[:, 3] <= 2.0))

    # Partial reset mutates only the requested env_ids.
    term(env, torch.tensor([1, 3]), **event_cfg.params)
    assert torch.equal(buf[0], first_snapshot[0])
    assert torch.equal(buf[2], first_snapshot[2])
    assert not torch.equal(buf[1], first_snapshot[1])


@pytest.mark.parametrize(
    "bad_low,bad_high",
    [
        ([-0.5, 0.0, 0.0, 0.0], [-0.1, 0.0, 0.0, 0.0]),  # negative gain
        ([1.0, 1.1, 0.0, 0.0], [1.0, 1.5, 0.0, 0.0]),  # dropout_prob > 1
        ([1.0, 0.0, -1.0, 0.0], [1.0, 0.0, -0.2, 0.0]),  # negative noise_std
    ],
)
def test_tactile_response_variation_rejects_invalid_bounds(
    bad_low: list[float],
    bad_high: list[float],
) -> None:
    cfg = TactileResponseVariationCfg(
        enabled=True,
        sampler_cfg=UniformSamplerCfg(low=bad_low, high=bad_high),
    )
    variation = TactileResponseVariation(asset_name="robot", cfg=cfg)
    _, event_cfg = variation.build_event_cfg()
    env = _make_dummy_env(num_envs=2)
    term = ApplyTactileResponseFromSampler(event_cfg, env)
    with pytest.raises(AssertionError):
        term(env, None, **event_cfg.params)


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

    # Noise and partial dropout are reproducible under an explicit generator.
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


def test_tactile_response_variation_replay_exact_match() -> None:
    cfg = TactileResponseVariationCfg(
        enabled=True,
        sampler_cfg=UniformSamplerCfg(
            low=[0.7, 0.0, 0.0, -4.0],
            high=[1.3, 0.15, 3.0, 4.0],
        ),
    )
    variation = TactileResponseVariation(asset_name="robot", cfg=cfg)
    variation.configure_at_build_time(seed=77, variation_key="robot.tactile_response")

    recorded: list[list[float]] = []

    def _record_listener(sample: torch.Tensor, _env_ids: torch.Tensor | None) -> None:
        recorded.extend(sample.detach().cpu().tolist())

    variation.add_sample_listener(_record_listener)
    _, event_cfg = variation.build_event_cfg()

    env_rec = _make_dummy_env(num_envs=3)
    term_rec = ApplyTactileResponseFromSampler(event_cfg, env_rec)
    term_rec(env_rec, None, **event_cfg.params)
    expected = getattr(env_rec, DEFAULT_TACTILE_RESPONSE_ATTR).clone()
    assert len(recorded) == 3

    # Replay the exact recorded samples into a fresh variation instance.
    variation_replay = TactileResponseVariation(asset_name="robot", cfg=cfg)
    variation_replay.validate_replay_samples(recorded)
    cursor = {"idx": 0}

    def _replay_sampler(num_samples: int, _env_ids: torch.Tensor | None) -> list[list[float]]:
        start = cursor["idx"]
        cursor["idx"] += num_samples
        return recorded[start : start + num_samples]

    variation_replay.set_replay_sampler(_replay_sampler)
    _, replay_event_cfg = variation_replay.build_event_cfg()
    env_rep = _make_dummy_env(num_envs=3)
    term_rep = ApplyTactileResponseFromSampler(replay_event_cfg, env_rep)
    term_rep(env_rep, None, **replay_event_cfg.params)
    replayed = getattr(env_rep, DEFAULT_TACTILE_RESPONSE_ATTR)
    assert torch.allclose(replayed, expected, atol=1e-6)
