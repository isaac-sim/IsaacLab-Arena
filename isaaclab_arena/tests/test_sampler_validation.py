# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Sample validation must agree with replay sampling without consuming sampler state."""

import torch
from copy import deepcopy
from unittest.mock import Mock

import pytest

from isaaclab_arena.variations.bernoulli_sampler import BernoulliSamplerCfg
from isaaclab_arena.variations.choice_sampler import ChoiceSamplerCfg
from isaaclab_arena.variations.sequential_sampler import SequentialSampler, SequentialSamplerCfg
from isaaclab_arena.variations.uniform_sampler import UniformSamplerCfg


@pytest.mark.parametrize(
    ("sampler_cfg", "valid_samples", "invalid_samples", "message"),
    [
        (ChoiceSamplerCfg(choices=["a", "b"]), ["b"], ["outside"], "must belong"),
        (SequentialSamplerCfg(choices=["a", "b"]), ["b"], ["outside"], "must belong"),
        (BernoulliSamplerCfg(), [True, False], [1], "must be booleans"),
        (UniformSamplerCfg(low=[0.0], high=[1.0]), [[0.5]], [[2.0]], "within the configured bounds"),
    ],
)
def test_validation_preserves_sampler_state(sampler_cfg, valid_samples, invalid_samples, message):
    sampler = sampler_cfg.build()
    generator = torch.Generator().manual_seed(123)
    sampler.set_generator(generator)
    listener = Mock()
    sampler.add_listener(listener)
    replay_callback = Mock(return_value=valid_samples)
    sampler.set_replay_sampler(replay_callback)
    generator_state = generator.get_state()
    global_state = torch.random.get_rng_state()
    original_samples = deepcopy(valid_samples)
    original_cfg = deepcopy(sampler_cfg)

    sampler.validate_samples(valid_samples)
    with pytest.raises(AssertionError, match=message):
        sampler.validate_samples(invalid_samples)

    listener.assert_not_called()
    replay_callback.assert_not_called()
    assert torch.equal(generator.get_state(), generator_state)
    assert torch.equal(torch.random.get_rng_state(), global_state)
    assert valid_samples == original_samples
    assert sampler_cfg == original_cfg

    # Replay sampling applies the same checks before notifying listeners.
    replay_callback.return_value = invalid_samples
    sampling_kwargs = {"start_index": 0} if isinstance(sampler, SequentialSampler) else {}
    with pytest.raises(AssertionError, match=message):
        sampler.sample(len(invalid_samples), **sampling_kwargs)
    listener.assert_not_called()

    replay_callback.return_value = valid_samples
    sampler.sample(len(valid_samples), **sampling_kwargs)
    listener.assert_called_once()


@pytest.mark.parametrize("via_replay", [False, True])
@pytest.mark.parametrize(
    "samples",
    [
        [[-1.01, 15.0]],
        [[0.0, 20.01]],
        [[0.0, 9.99]],
        [[1.01, 15.0]],
        [[0.0, 15.0], [0.0, 20.01]],
        [[float("nan"), 15.0]],
        [[float("inf"), 15.0]],
        [[float("-inf"), 15.0]],
    ],
)
def test_uniform_validation_rejects_out_of_range_samples(samples, via_replay):
    sampler = UniformSamplerCfg(low=[-1.0, 10.0], high=[1.0, 20.0]).build()

    with pytest.raises(AssertionError, match="within the configured bounds"):
        if via_replay:
            sampler.set_replay_sampler(lambda _count, _env_ids: samples)
            sampler.sample(len(samples))
        else:
            sampler.validate_samples(samples)


@pytest.mark.parametrize(
    ("low", "high", "samples"),
    [
        ([-1.0, 10.0], [1.0, 20.0], [[-1.0, 10.0], [1.0, 20.0], [0.0, 15.0]]),
        ([2.0], [2.0], [[2.0]]),
        ([0.0], [1.0], []),
    ],
)
def test_uniform_validation_accepts_boundaries_and_empty_samples(low, high, samples):
    sampler = UniformSamplerCfg(low=low, high=high).build()
    sampler.validate_samples(samples)
    sampler.set_replay_sampler(lambda _count, _env_ids: samples)

    expected = torch.tensor(samples, dtype=torch.float32).reshape(len(samples), len(low))
    torch.testing.assert_close(sampler.sample(len(samples)), expected)


@pytest.mark.parametrize("sampler_cfg", [ChoiceSamplerCfg(), SequentialSamplerCfg()])
def test_categorical_validation_requires_choices(sampler_cfg):
    with pytest.raises(AssertionError, match="non-empty"):
        sampler_cfg.build().validate_samples(["a"])


@pytest.mark.parametrize("sampler_cfg_type", [ChoiceSamplerCfg, SequentialSamplerCfg])
def test_categorical_sampler_owns_choice_pool(sampler_cfg_type):
    cfg = sampler_cfg_type(choices=["a", "b", "a"])
    sampler = cfg.build()
    cfg.choices.append("outside")

    assert sampler.choices == ("a", "b", "a")
    with pytest.raises(AssertionError, match="must belong"):
        sampler.validate_samples(["outside"])

    generator = torch.Generator().manual_seed(123)
    sampler.set_generator(generator)
    listener = Mock()
    sampler.add_listener(listener)
    replay_callback = Mock(return_value=["new"])
    sampler.set_replay_sampler(replay_callback)
    state = generator.get_state()
    sampler.set_choices(["new"])
    assert torch.equal(generator.get_state(), state)
    replay_callback.assert_not_called()
    listener.assert_not_called()
    kwargs = {"start_index": 0} if isinstance(sampler, SequentialSampler) else {}
    assert sampler.sample(1, **kwargs) == ["new"]
    replay_callback.assert_called_once()
    listener.assert_called_once()
