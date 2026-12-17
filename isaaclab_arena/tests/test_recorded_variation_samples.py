# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for recorded variation sample extraction and replayable sampler primitives."""

import json
import torch
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from isaaclab_arena.variations.bernoulli_sampler import BernoulliSampler, BernoulliSamplerCfg
from isaaclab_arena.variations.choice_sampler import ChoiceSampler, ChoiceSamplerCfg
from isaaclab_arena.variations.recorded_variation_replay import (
    _bind_variation_replay_samplers,
    _validate_variation_replay,
    configure_recorded_variation_replay,
    load_validated_variation_record,
)
from isaaclab_arena.variations.recorded_variation_samples import (
    EpisodeVariationRecord,
    RebuildVariationRecord,
    load_rebuild_variation_record,
    validate_recorded_variation_sample_keys,
)
from isaaclab_arena.variations.sequential_sampler import SequentialSampler, SequentialSamplerCfg
from isaaclab_arena.variations.uniform_sampler import UniformSamplerCfg
from isaaclab_arena.variations.variation_base import (
    BuildTimeVariationBase,
    RunTimeVariationBase,
    VariationBaseCfg,
    get_enabled_variations_by_key,
)
from isaaclab_arena.variations.variation_replay_scheduler import VariationReplayScheduler


def test_loader_splits_build_time_and_runtime(tmp_path: Path) -> None:
    jsonl_path = _write_jsonl(
        tmp_path,
        [
            {"variations": {"light.hdr_image": "home_office", "pick_object.mass": [0.5]}},
            {"variations": {"light.hdr_image": "home_office", "pick_object.mass": [0.8]}},
        ],
    )

    samples = load_rebuild_variation_record(
        jsonl_path,
        build_time_variation_keys={"light.hdr_image"},
    )

    assert samples.build_time_samples == {"light.hdr_image": "home_office"}
    assert [record.runtime_samples for record in samples.episode_records] == [
        {"pick_object.mass": [0.5]},
        {"pick_object.mass": [0.8]},
    ]
    assert samples.num_recorded_episodes == 2
    validate_recorded_variation_sample_keys(samples, {"light.hdr_image", "pick_object.mass"})


def test_loader_keeps_placement_outside_variations(tmp_path: Path) -> None:
    placements = [{"layout_id": f"layout_{index}", "source": "test", "poses": {"cube": {}}} for index in range(2)]
    loaded = load_rebuild_variation_record(
        _write_jsonl(
            tmp_path,
            [
                {"placement": placement, "variations": {"obj.mass": [index]}}
                for index, placement in enumerate(placements)
            ],
        ),
        build_time_variation_keys=set(),
    )

    assert loaded.has_placement_samples
    assert [record.placement_sample for record in loaded.episode_records] == placements
    assert [record.runtime_samples for record in loaded.episode_records] == [
        {"obj.mass": [0]},
        {"obj.mass": [1]},
    ]


def test_loader_rejects_legacy_placement_field(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path,
        [{"variations": {"scene.relation_placement": {"layout_id": "layout_0", "poses": {}}}}],
    )

    with pytest.raises(AssertionError, match="move its value to the top-level 'placement' field"):
        load_rebuild_variation_record(path, build_time_variation_keys=set())


def test_loader_rejects_placement_missing_from_some_rows(tmp_path: Path) -> None:
    path = _write_jsonl(tmp_path, [{"placement": {}}, {"variations": {}}])

    with pytest.raises(AssertionError, match="present in every"):
        load_rebuild_variation_record(path, build_time_variation_keys=set())


@pytest.mark.parametrize("num_records", [1, 2])
def test_runtime_values_are_not_inferred_as_build_time(tmp_path: Path, num_records: int) -> None:
    loaded = load_rebuild_variation_record(
        _write_jsonl(tmp_path, [{"variations": {"obj.mass": [1.0]}}] * num_records),
        build_time_variation_keys=set(),
    )

    assert loaded.build_time_samples == {}
    assert [record.runtime_samples for record in loaded.episode_records] == [{"obj.mass": [1.0]}] * num_records


@pytest.mark.parametrize(
    ("records", "message"),
    [
        (
            [
                {"variations": {"light.hdr_image": "studio"}},
                {"variations": {}},
            ],
            "missing from some",
        ),
        (
            [
                {"variations": {"light.hdr_image": "studio"}},
                {"variations": {"light.hdr_image": "kitchen"}},
            ],
            "changes across",
        ),
    ],
)
def test_loader_rejects_inconsistent_build_time_values(
    tmp_path: Path,
    records: list[dict[str, Any]],
    message: str,
) -> None:
    with pytest.raises(AssertionError, match=message):
        load_rebuild_variation_record(
            _write_jsonl(tmp_path, records),
            build_time_variation_keys={"light.hdr_image"},
        )


@pytest.mark.parametrize("build_time", [True, False], ids=["build-time", "runtime"])
@pytest.mark.parametrize(
    ("missing_indices", "missing_record", "location"),
    [
        ([0], {}, "line 2"),
        ([2], {"variations": {"other.value": [0.5]}}, "line 7"),
        ([0, 2], {}, "lines 2, 7"),
    ],
)
def test_missing_variation_reports_file_and_physical_lines(
    tmp_path, build_time, missing_indices, missing_record, location
):
    records = [{"variations": {"asset.value": [0.5], "other.value": [0.5]}} for _ in range(3)]
    for index in missing_indices:
        records[index] = missing_record
    path = tmp_path / "missing_variations.jsonl"
    # Include leading, whitespace-only and consecutive blank lines to distinguish lines from record indices.
    path.write_text(f"\n{json.dumps(records[0])}\n \t\n{json.dumps(records[1])}\n\n\n{json.dumps(records[2])}\n")
    with pytest.raises(AssertionError) as error_info:
        load_rebuild_variation_record(path, build_time_variation_keys={"asset.value"} if build_time else set())

    phase = "Build-time" if build_time else "Recorded"
    assert (
        str(error_info.value)
        == f"{phase} variation 'asset.value' is missing from some episode records: {path}, {location}"
    )


def test_loader_allows_variations_absent_from_every_record(tmp_path):
    path = _write_jsonl(tmp_path, [{}, {"variations": {}}])
    loaded = load_rebuild_variation_record(path, build_time_variation_keys={"asset.build_value"})

    assert loaded.build_time_samples == {}
    assert [record.runtime_samples for record in loaded.episode_records] == [{}, {}]


def test_malformed_json_still_reports_file_and_physical_line(tmp_path):
    path = tmp_path / "malformed.jsonl"
    path.write_text('\n{"variations": {}}\n \n{"variations":\n')

    with pytest.raises(AssertionError) as error_info:
        load_rebuild_variation_record(path, build_time_variation_keys=set())

    assert f"{path}, line 4:" in str(error_info.value)


def test_duplicate_json_keys_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "duplicates.jsonl"
    path.write_text('{"variations":{"obj.mass":[1.0],"obj.mass":[2.0]}}\n')

    with pytest.raises(AssertionError, match="Duplicate key"):
        load_rebuild_variation_record(path, build_time_variation_keys=set())


def test_loader_rejects_non_jsonl_input(tmp_path: Path) -> None:
    path = tmp_path / "variation_samples.yaml"
    path.write_text("episodes: []\n")

    with pytest.raises(AssertionError, match="must be loaded from JSONL"):
        load_rebuild_variation_record(path, build_time_variation_keys=set())


def test_null_jsonl_variations_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "null.jsonl"
    path.write_text('{"variations": null}\n')

    with pytest.raises(AssertionError, match="variations must be a mapping"):
        load_rebuild_variation_record(path, build_time_variation_keys=set())


def test_unknown_variation_keys_are_rejected(tmp_path: Path) -> None:
    samples = load_rebuild_variation_record(
        _write_jsonl(tmp_path, [{"variations": {"unknown.variation": [1.0]}}]),
        build_time_variation_keys=set(),
    )

    with pytest.raises(AssertionError, match="no enabled variation"):
        validate_recorded_variation_sample_keys(samples, set())


def test_variation_cannot_be_both_build_time_and_runtime() -> None:
    samples = RebuildVariationRecord(
        build_time_samples={"light.hdr_image": "studio"},
        episode_records=[
            EpisodeVariationRecord(
                runtime_samples={"light.hdr_image": "kitchen"},
            )
        ],
    )

    with pytest.raises(AssertionError, match="both build-time and run-time"):
        validate_recorded_variation_sample_keys(samples, {"light.hdr_image"})


def test_replay_samplers_preserve_output_types() -> None:
    continuous = UniformSamplerCfg(low=[0.0], high=[1.0]).build()
    continuous.set_replay_sampler(lambda _count, _env_ids: [[0.25], [0.75]])
    torch.testing.assert_close(continuous.sample(2), torch.tensor([[0.25], [0.75]]))

    choice = ChoiceSampler(["live", "recorded"])
    choice.set_replay_sampler(lambda _count, _env_ids: ["recorded"])
    assert choice.sample(1) == ["recorded"]

    sequential = SequentialSampler(["live", "recorded"])
    sequential.set_replay_sampler(lambda _count, _env_ids: ["recorded"])
    assert sequential.sample(1, start_index=0) == ["recorded"]

    bernoulli = BernoulliSampler(probability=0.0)
    bernoulli.set_replay_sampler(lambda _count, _env_ids: [True, False])
    assert bernoulli.sample(2) == [True, False]


def test_replay_samplers_preserve_public_preconditions() -> None:
    continuous = UniformSamplerCfg(low=[0.0], high=[0.0]).build()
    continuous.set_replay_sampler(lambda _count, _env_ids: [])
    with pytest.raises(AssertionError, match="non-negative"):
        continuous.sample(-1)

    choice = ChoiceSampler([])
    choice.set_replay_sampler(lambda _count, _env_ids: ["recorded"])
    with pytest.raises(AssertionError, match="non-empty"):
        choice.sample(1)
    choice.set_choices(["live"])
    with pytest.raises(AssertionError, match="must belong"):
        choice.sample(1)

    sequential = SequentialSampler(["live"])
    sequential.set_replay_sampler(lambda _count, _env_ids: ["recorded"])
    with pytest.raises(AssertionError, match=r"samples \['recorded'\] must belong to 'choices': \['live'\]"):
        sequential.sample(1, start_index=0)


def test_sequential_sampler_takes_choices_in_order_from_the_start_index() -> None:
    sampler = SequentialSamplerCfg(choices=["a", "b", "c"]).build()

    assert sampler.sample(2, start_index=0) == ["a", "b"]
    # After the last choice, the items start over at the first.
    assert sampler.sample(2, start_index=2) == ["c", "a"]
    # Start index 5 of 3 choices wraps around to index 2.
    assert sampler.sample(1, start_index=5) == ["c"]


def test_variation_replay_scheduler_cycles_globally_across_partial_resets() -> None:
    scheduler = VariationReplayScheduler(_runtime_record([0, 1, 2]))
    observed_values: list[int] = []

    scheduler.assign_new_episodes([0, 1])
    assert scheduler.num_assignments_started == 2
    observed_values.extend([
        scheduler.record_for_env(0).runtime_samples["asset.value"],
        scheduler.record_for_env(1).runtime_samples["asset.value"],
    ])
    for env_id in [1, 0, 0, 1, 0, 1]:
        scheduler.complete_episodes([env_id])
        scheduler.assign_new_episodes([env_id])
        observed_values.append(scheduler.record_for_env(env_id).runtime_samples["asset.value"])

    assert observed_values == [0, 1, 2, 0, 1, 2, 0, 1]
    assert scheduler.num_assignments_started == 8


def test_replay_scheduler_aligns_placement_with_variations() -> None:
    record = RebuildVariationRecord(
        build_time_samples={},
        episode_records=[
            EpisodeVariationRecord(
                runtime_samples={"obj.mass": [index]},
                placement_sample={"layout_id": f"layout_{index}"},
            )
            for index in range(3)
        ],
    )
    scheduler = VariationReplayScheduler(record)
    scheduler.assign_new_episodes([4, 1])

    assert scheduler.runtime_sample_for("obj.mass", [1, 4]) == [[1], [0]]
    assert [scheduler.record_for_env(env_id).placement_sample for env_id in [1, 4]] == [
        {"layout_id": "layout_1"},
        {"layout_id": "layout_0"},
    ]


def test_variation_replay_replays_present_variation_and_samples_absent_live() -> None:
    replayed = _RunTimeTestVariation("replayed", live_value=9.0)
    replayed.apply_cfg(VariationBaseCfg(enabled=True, sampler_cfg=UniformSamplerCfg(low=[0.0], high=[10.0])))
    live = _RunTimeTestVariation("live", live_value=7.0)
    variation_record = RebuildVariationRecord(
        build_time_samples={},
        episode_records=[
            EpisodeVariationRecord(runtime_samples={"asset.replayed": [0.1]}),
            EpisodeVariationRecord(runtime_samples={"asset.replayed": [0.2]}),
        ],
    )
    scheduler = VariationReplayScheduler(variation_record)
    scheduler.assign_new_episodes([0, 1])

    _bind_variation_replay_samplers(
        get_enabled_variations_by_key({"asset": [replayed, live]}),
        variation_record,
        scheduler,
    )

    torch.testing.assert_close(
        replayed.sampler.sample(2, env_ids=torch.tensor([1, 0])),
        torch.tensor([[0.2], [0.1]]),
    )
    torch.testing.assert_close(
        live.sampler.sample(2, env_ids=torch.tensor([1, 0])),
        torch.tensor([[7.0], [7.0]]),
    )


@pytest.mark.parametrize(
    ("sampler_cfg", "values", "error_type", "message"),
    [
        (BernoulliSamplerCfg(), [True, 0], AssertionError, "must be booleans"),
        (UniformSamplerCfg(low=[0.0], high=[1.0]), [[0.1], [0.2, 0.3]], ValueError, ""),
        (UniformSamplerCfg(low=[0.0], high=[1.0]), [[0.1, 0.2], [0.3, 0.4]], RuntimeError, "shape"),
        (UniformSamplerCfg(low=[0.0], high=[1.0]), [[0.1], [1.1]], AssertionError, "within the configured bounds"),
    ],
)
def test_replay_validation_checks_all_runtime_values(tmp_path, sampler_cfg, values, error_type, message):
    variation = _RunTimeTestVariation("value", live_value=0.0)
    variation.apply_cfg(VariationBaseCfg(enabled=True, sampler_cfg=sampler_cfg))
    path = _write_jsonl(tmp_path, [{"variations": {"asset.value": value}} for value in values])

    with pytest.raises(error_type, match=message or None) as exc_info:
        load_validated_variation_record(path, {"asset": [variation]})
    assert exc_info.value.__notes__ == ["Recorded values of variation 'asset.value'"]


def test_replay_validation_does_not_modify_live_sampler():
    variation = _RunTimeTestVariation("value", live_value=0.0)
    variation.apply_cfg(VariationBaseCfg(enabled=True, sampler_cfg=UniformSamplerCfg(low=[0.0], high=[1.0])))
    variation.configure_at_build_time(seed=5, variation_key="asset.value")
    variation.set_replay_sampler(lambda _count, _env_ids: [[0.75]])
    listener = Mock()
    variation.add_sample_listener(listener)
    generator_state = variation._generator.get_state()
    global_state = torch.random.get_rng_state()
    original_sampler = variation.sampler

    variation.validate_replay_samples([[0.1], [0.2]])

    assert variation.sampler is original_sampler
    listener.assert_not_called()
    assert torch.equal(variation._generator.get_state(), generator_state)
    assert torch.equal(torch.random.get_rng_state(), global_state)
    torch.testing.assert_close(variation.sampler.sample(1), torch.tensor([[0.75]]))


def test_replay_validation_checks_build_time_bounds(tmp_path):
    variation = _BuildTimeTestVariation("value", live_value=0.0)
    path = _write_jsonl(tmp_path, [{"variations": {"asset.value": [0.1]}}])

    with pytest.raises(AssertionError, match="within the configured bounds") as exc_info:
        load_validated_variation_record(path, {"asset": [variation]})
    assert exc_info.value.__notes__ == ["Recorded values of variation 'asset.value'"]


def test_device_replay_validates_runtime_samples_without_binding_python_callbacks(tmp_path):
    runtime = _RunTimeTestVariation("runtime", 2.0)
    variations = {"asset": [_BuildTimeTestVariation("build", 1.0), runtime]}
    original_replay = Mock(return_value=[[2.0]])
    runtime.set_replay_sampler(original_replay)
    record = {"variations": {"asset.build": [1.0], "asset.runtime": [2.0]}}
    path = _write_jsonl(tmp_path, [record])
    scheduler = configure_recorded_variation_replay(path, variations, bind_runtime_samplers=False)
    assert scheduler.variation_record.episode_records[0].runtime_samples == {"asset.runtime": [2.0]}
    assert runtime.sampler.sample(1).item() == 2.0
    original_replay.assert_called_once_with(1, None)

    record["variations"]["asset.runtime"] = [3.0]
    with pytest.raises(AssertionError, match="within the configured bounds"):
        configure_recorded_variation_replay(_write_jsonl(tmp_path, [record]), variations, bind_runtime_samplers=False)


@pytest.mark.parametrize("hdr_names", [[], ["studio"]])
def test_replay_validation_checks_hdr_choices_without_loading_assets(monkeypatch, tmp_path, hdr_names):
    from isaaclab_arena.assets import registries
    from isaaclab_arena.variations.hdr_image_variation import HDRImageVariation, HDRImageVariationCfg

    monkeypatch.setattr(registries, "ensure_assets_registered", lambda: None)
    monkeypatch.setattr(registries.HDRImageRegistry(), "_components", {"studio": Mock()})
    light = Mock()
    variation = HDRImageVariation(
        light, HDRImageVariationCfg(enabled=True, sampler_cfg=ChoiceSamplerCfg(choices=hdr_names))
    )
    path = _write_jsonl(tmp_path, [{"variations": {"light.hdr_image": "studio"}}])
    assert load_validated_variation_record(path, {"light": [variation]}).build_time_samples == {
        "light.hdr_image": "studio"
    }
    path = _write_jsonl(tmp_path, [{"variations": {"light.hdr_image": "outside_choices"}}])
    with pytest.raises(AssertionError, match="must belong to 'choices'"):
        load_validated_variation_record(path, {"light": [variation]})
    light.add_hdr.assert_not_called()
    assert variation.sampler.choices == ("studio",)
    # Expanding the default pool does not overwrite the declarative configuration.
    assert variation.cfg.sampler_cfg.choices == hdr_names


def test_hdr_choices_override_is_lazy_and_keeps_registry_validation(monkeypatch):
    from isaaclab_arena.assets import registries
    from isaaclab_arena.variations.hdr_image_variation import HDRImageVariation
    from isaaclab_arena.variations.variations_hydra import apply_overrides

    ensure_registered = Mock()
    monkeypatch.setattr(registries, "ensure_assets_registered", ensure_registered)
    light = Mock()
    variation = HDRImageVariation(light)
    assert not variation.enabled
    assert variation.sampler.choices == ()
    apply_overrides(
        {"light": [variation]},
        ["light.hdr_image.enabled=true", "light.hdr_image.sampler_cfg.choices=[studio,missing]"],
    )
    ensure_registered.assert_not_called()
    monkeypatch.setattr(registries.HDRImageRegistry(), "_components", {"studio": Mock()})

    # Generic sampler membership accepts the value, but the variation rejects the unregistered pool entry.
    variation.sampler.validate_samples(["studio"])
    with pytest.raises(AssertionError, match="HDR name 'missing' is not registered"):
        variation.validate_replay_samples(["studio"])
    apply_overrides({"light": [variation]}, ["light.hdr_image.sampler_cfg.choices=[studio]"])
    variation.validate_replay_samples(["studio"])
    light.add_hdr.assert_not_called()


@pytest.mark.parametrize("recorded_at_runtime", [False, True])
def test_variation_replay_rejects_wrong_variation_lifecycle(recorded_at_runtime: bool) -> None:
    variation: BuildTimeVariationBase | RunTimeVariationBase
    if recorded_at_runtime:
        variation = _BuildTimeTestVariation("value", live_value=0.0)
        variation_record = RebuildVariationRecord(
            build_time_samples={},
            episode_records=[EpisodeVariationRecord(runtime_samples={"asset.value": [0.2]})],
        )
    else:
        variation = _RunTimeTestVariation("value", live_value=0.0)
        variation_record = RebuildVariationRecord(
            build_time_samples={"asset.value": [0.1]},
            episode_records=[EpisodeVariationRecord(runtime_samples={})],
        )

    with pytest.raises(AssertionError, match="cannot appear"):
        _validate_variation_replay(
            get_enabled_variations_by_key({"asset": [variation]}),
            variation_record,
        )


class _RunTimeTestVariation(RunTimeVariationBase):
    def __init__(self, name: str, live_value: float):
        super().__init__(
            VariationBaseCfg(
                enabled=True,
                sampler_cfg=UniformSamplerCfg(low=[live_value], high=[live_value]),
            ),
            name,
        )

    def build_event_cfg(self):
        raise NotImplementedError


class _BuildTimeTestVariation(BuildTimeVariationBase):
    def __init__(self, name: str, live_value: float):
        super().__init__(
            VariationBaseCfg(
                enabled=True,
                sampler_cfg=UniformSamplerCfg(low=[live_value], high=[live_value]),
            ),
            name,
        )

    def _realize_at_build_time(self) -> None:
        pass


def _runtime_record(values: list[int]) -> RebuildVariationRecord:
    return RebuildVariationRecord(
        build_time_samples={},
        episode_records=[EpisodeVariationRecord(runtime_samples={"asset.value": value}) for value in values],
    )


def _write_jsonl(tmp_path: Path, records: list[dict[str, Any]]) -> Path:
    path = tmp_path / "episodes.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    return path


@pytest.mark.parametrize(
    ("sampler_cfg", "valid_samples", "invalid_samples", "message"),
    [
        (
            ChoiceSamplerCfg(choices=["a", "b"]),
            ["b"],
            ["outside"],
            r"samples \['outside'\] must belong to 'choices': \['a', 'b'\]",
        ),
        (
            SequentialSamplerCfg(choices=["a", "b"]),
            ["b"],
            ["outside"],
            r"samples \['outside'\] must belong to 'choices': \['a', 'b'\]",
        ),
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
