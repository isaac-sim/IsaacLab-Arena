# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for CosmosPromptVariation with a stand-in Cosmos client configuration, in plain Python."""

import json

import pytest

PROMPT_KEY = "g1.cosmos_prompt"
SELECTION_KEY = "pickup.asset_selection"
LABELS = ["default", "green_apple", "red_plate"]


def make_client_cfg():
    """Return a stand-in for the Cosmos client configuration, which has the two prompt attributes the variation sets."""
    from isaaclab.utils.configclass import configclass

    @configclass
    class StandInCosmosClientCfg:
        prompt: str | list[str] | None = "A prompt the environment set."
        prompt_files: str | list[str] | None = None

    return StandInCosmosClientCfg()


@pytest.fixture
def prompt_files(tmp_path):
    """Write one JSON prompt file per label and return their paths in label order."""
    paths = []
    for label in LABELS:
        path = tmp_path / "prompts" / f"{label}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"scene": f"A {label.replace('_', ' ')} scene."}))
        paths.append(str(path))
    return paths


def make_prompt_variation(client_cfg, prompt_files, choices=None):
    from isaaclab_arena.variations.cosmos_prompt_variation import CosmosPromptVariation, CosmosPromptVariationCfg
    from isaaclab_arena.variations.sequential_sampler import SequentialSamplerCfg

    cfg = CosmosPromptVariationCfg(
        enabled=True, prompt_files=prompt_files, sampler_cfg=SequentialSamplerCfg(choices=choices or [])
    )
    return CosmosPromptVariation(client_cfg, cfg)


def test_rebuilds_take_prompt_files_in_order_and_record_their_labels(prompt_files):
    from isaaclab_arena.variations.variation_recorder import VariationRecorder

    client_cfg = make_client_cfg()
    variation = make_prompt_variation(client_cfg, prompt_files)
    recorder = VariationRecorder()
    recorder.attach({"g1": [variation]})

    selected_prompt_files = []
    recorded_labels = []
    for rebuild_index in range(4):
        # Like _cfg_for_rebuild, give each rebuild another seed, which must not change the order.
        variation.configure_at_build_time(seed=rebuild_index, variation_key=PROMPT_KEY, rebuild_index=rebuild_index)
        selected_prompt_files.append(client_cfg.prompt_files)
        recorded_labels.append(recorder.build_time_samples()[PROMPT_KEY])
        # The client reads prompt_files in place of prompt, so no other prompt may remain.
        assert client_cfg.prompt is None

    assert recorded_labels == LABELS + LABELS[:1]
    assert selected_prompt_files == [[prompt_files[0]], [prompt_files[1]], [prompt_files[2]], [prompt_files[0]]]


def _test_builder_selects_prompt(simulation_app, prompt_files):
    from isaaclab_arena.embodiments.droid.droid import DroidAbsoluteJointPositionEmbodiment
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.variations.variations_hydra import overrides_from_dict

    robot = DroidAbsoluteJointPositionEmbodiment(enable_cameras=True)
    env = IsaacLabArenaEnvironment(name="test_prompt", scene=Scene(), embodiment=robot)
    cfg = ArenaEnvBuilderCfg(solve_relations=False, device="cpu")
    key = f"{robot.name}.cosmos_prompt"
    overrides = overrides_from_dict({
        f"{key}.enabled": True,
        f"{key}.prompt_files": prompt_files,
        f"{key}.sampler_cfg.choices": ["red_plate", "default"],
    })
    builder = ArenaEnvBuilder(env, cfg, hydra_overrides=overrides)
    builder.cosmos_client_cfg = make_client_cfg()
    builder.build_env_cfg()
    assert builder.cosmos_client_cfg.prompt_files == [prompt_files[2]]
    assert builder.build_time_variation_samples[key] == "red_plate"
    assert all(v.name != "cosmos_prompt" for v in robot.get_variations())

    fixed = ArenaEnvBuilder(env, cfg)
    fixed.cosmos_client_cfg = make_client_cfg()
    fixed.cosmos_client_cfg.prompt_files = prompt_files[1]
    fixed.build_env_cfg()
    assert fixed.build_time_variation_samples[key] == "green_apple"
    fixed.hydra_overrides = overrides
    with pytest.raises(AssertionError, match="Remove the fixed"):
        fixed.build_env_cfg()
    return True


def test_builder_selects_prompt(prompt_files):
    from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

    result = run_function_with_persistent_simulation_app(_test_builder_selects_prompt, prompt_files=prompt_files)
    assert result


def test_replay_restores_the_recorded_prompt(prompt_files, tmp_path):
    from isaaclab_arena.variations.recorded_variation_replay import configure_recorded_variation_replay

    client_cfg = make_client_cfg()
    variation = make_prompt_variation(client_cfg, prompt_files)
    record_path = tmp_path / "episode_results_rebuild0.jsonl"
    record_path.write_text(json.dumps({"variations": {PROMPT_KEY: "red_plate"}}) + "\n")

    # Like ArenaEnvBuilder.build_env_cfg, bind the record before the build-time variations are configured.
    configure_recorded_variation_replay(record_path, {"g1": [variation]})
    # In order, a live draw in rebuild 0 would take "default".
    variation.configure_at_build_time(seed=0, variation_key=PROMPT_KEY, rebuild_index=0)
    assert client_cfg.prompt_files == [prompt_files[2]]


class _RecordingRigidObject:
    """Stands in for the Object whose asset a selection sets, and records each selected registry name."""

    def __init__(self):
        self.name = "pickup"
        self.bounding_box = None
        self.selected_registry_names: list[str] = []

    def set_spawned_asset(self, registry_name, selected_asset):
        self.selected_registry_names.append(registry_name)


def test_partial_replay_keeps_the_recorded_object_and_takes_prompts_in_order(prompt_files, tmp_path, monkeypatch):
    from isaaclab_arena.variations import rigid_asset_selection_variation
    from isaaclab_arena.variations.recorded_variation_replay import configure_recorded_variation_replay
    from isaaclab_arena.variations.rigid_asset_selection_variation import (
        AssetSelectionSamplerCfg,
        RigidAssetSelectionVariation,
        RigidAssetSelectionVariationCfg,
    )

    # Checking and building registered assets needs a SimulationApp; accept every name and build nothing.
    monkeypatch.setattr(rigid_asset_selection_variation, "_assert_registered_rigid_object", lambda registry_name: None)
    monkeypatch.setattr(rigid_asset_selection_variation, "_build_rigid_object", lambda registry_name: None)

    client_cfg = make_client_cfg()
    prompt_variation = make_prompt_variation(client_cfg, prompt_files)
    rigid_object = _RecordingRigidObject()
    selection_variation = RigidAssetSelectionVariation(
        rigid_object,
        RigidAssetSelectionVariationCfg(
            enabled=True, sampler_cfg=AssetSelectionSamplerCfg(choices=["mustard_bottle", "sugar_box"])
        ),
    )
    variations = {"g1": [prompt_variation], "pickup": [selection_variation]}
    # A recording of the other conditions, made without the prompt variation. In order, live selections in rebuilds 0
    # and 2 would take mustard_bottle.
    record_path = tmp_path / "conditions.jsonl"
    record_path.write_text(json.dumps({"variations": {SELECTION_KEY: "sugar_box"}}) + "\n")

    selected_prompt_files = []
    for rebuild_index in range(3):
        # Every rebuild replays the same recording, as recorded_variation_samples_path does.
        configure_recorded_variation_replay(record_path, variations)
        for variation_key, variation in ((PROMPT_KEY, prompt_variation), (SELECTION_KEY, selection_variation)):
            variation.configure_at_build_time(
                seed=rebuild_index, variation_key=variation_key, rebuild_index=rebuild_index
            )
        selected_prompt_files.append(client_cfg.prompt_files)

    assert rigid_object.selected_registry_names == ["sugar_box"] * 3
    assert selected_prompt_files == [[path] for path in prompt_files]


def test_prompt_variation_rejects_an_unusable_configuration(prompt_files, tmp_path):
    from isaaclab_arena.variations.cosmos_prompt_variation import CosmosPromptVariation

    with pytest.raises(AssertionError, match="needs a Cosmos client configuration"):
        CosmosPromptVariation(object())

    without_files = make_prompt_variation(make_client_cfg(), prompt_files=[])
    with pytest.raises(AssertionError, match="cfg.prompt_files is empty"):
        without_files.configure_at_build_time(seed=0, variation_key=PROMPT_KEY)

    duplicate_label = tmp_path / "other" / "default.json"
    duplicate_label.parent.mkdir()
    duplicate_label.write_text('{"caption": "another default"}')
    with_duplicate_label = make_prompt_variation(make_client_cfg(), prompt_files + [str(duplicate_label)])
    with pytest.raises(AssertionError, match="two prompt files labelled 'default'"):
        with_duplicate_label.configure_at_build_time(seed=0, variation_key=PROMPT_KEY)

    with_unknown_label = make_prompt_variation(make_client_cfg(), prompt_files, choices=["default", "blue_plate"])
    with pytest.raises(AssertionError, match=r"no prompt file for the labels \['blue_plate'\]"):
        with_unknown_label.configure_at_build_time(seed=0, variation_key=PROMPT_KEY)
    with pytest.raises(AssertionError, match="must belong"):
        make_prompt_variation(make_client_cfg(), prompt_files).validate_replay_samples(["blue_plate"])

    with pytest.raises(AssertionError, match="takes one file per prompt"):
        make_prompt_variation(make_client_cfg(), [str(tmp_path / "prompts" / "*.json")]).configure_at_build_time(
            seed=0, variation_key=PROMPT_KEY
        )
    with pytest.raises(AssertionError, match="must be a .txt or .json file"):
        make_prompt_variation(make_client_cfg(), [str(tmp_path / "prompts" / "default.yaml")]).configure_at_build_time(
            seed=0, variation_key=PROMPT_KEY
        )

    # The first build already checks the file that only the third rebuild would use.
    missing_file = str(tmp_path / "prompts" / "missing.json")
    with_missing_file = make_prompt_variation(make_client_cfg(), [*prompt_files[:2], missing_file])
    with pytest.raises(AssertionError, match="missing.json does not exist"):
        with_missing_file.configure_at_build_time(seed=0, variation_key=PROMPT_KEY, rebuild_index=0)
