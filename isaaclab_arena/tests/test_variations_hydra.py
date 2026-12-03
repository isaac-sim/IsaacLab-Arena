# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""End-to-end tests for Hydra-driven variation overrides."""

import pytest

from isaaclab_arena.tests.test_build_time_variations import TestBuildTimeVariation, get_test_environment
from isaaclab_arena.tests.test_run_time_variations import TEST_EVENT_NAME
from isaaclab_arena.tests.test_run_time_variations import get_test_environment as get_runtime_test_environment
from isaaclab_arena.tests.test_run_time_variations import noop_test_variation_event
from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app
from isaaclab_arena.variations import variations_hydra

HEADLESS = True
TEST_ASSET_NAME = "sphere"
TEST_OVERRIDE_RADIUS = 0.37


def test_nested_values_are_serialized_as_hydra_overrides():
    overrides = variations_hydra.overrides_from_dict({
        "cracker_box": {
            "color": {
                "enabled": True,
                "sampler": {"low": [0.2, 0.2, 0.0], "high": [1.0, 1.0, 0.0]},
            }
        },
        "light": {"hdr_image": {"enabled": False}},
    })

    assert "cracker_box.color.enabled=true" in overrides
    assert "cracker_box.color.sampler.low=[0.2,0.2,0.0]" in overrides
    assert "cracker_box.color.sampler.high=[1.0,1.0,0.0]" in overrides
    assert "light.hdr_image.enabled=false" in overrides
    assert all(" " not in override for override in overrides)
    assert variations_hydra.overrides_from_dict({}) == []


def _test_hydra_override_applies_build_time_variation(simulation_app):
    from isaaclab_arena.cli.isaaclab_arena_cli import arena_env_builder_cfg_from_argparse, get_isaaclab_arena_cli_parser
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder

    # The variation starts disabled; the Hydra override must both enable it and set the
    # sampler range, driving the radius to TEST_OVERRIDE_RADIUS (not the cfg default).
    arena_env = get_test_environment(enabled=False)
    sphere = arena_env.scene.assets[TEST_ASSET_NAME]
    args_cli = get_isaaclab_arena_cli_parser().parse_args(["--num_envs", "1"])
    builder = ArenaEnvBuilder(
        arena_env,
        arena_env_builder_cfg_from_argparse(args_cli),
        hydra_overrides=[
            f"{TEST_ASSET_NAME}.test_build_time.enabled=true",
            f"{TEST_ASSET_NAME}.test_build_time.sampler_cfg.low=[{TEST_OVERRIDE_RADIUS}]",
            f"{TEST_ASSET_NAME}.test_build_time.sampler_cfg.high=[{TEST_OVERRIDE_RADIUS}]",
        ],
    )

    # The same override preparation used by replay preflight must not sample or mutate the asset.
    original_radius = sphere.object_cfg.spawn.radius
    variations = builder.get_variations_with_overrides()
    variation = sphere.get_variation("test_build_time")
    assert variation in variations[TEST_ASSET_NAME]
    assert variation.enabled
    assert variation.cfg.sampler_cfg.low == [TEST_OVERRIDE_RADIUS]
    assert variation.cfg.sampler_cfg.high == [TEST_OVERRIDE_RADIUS]
    assert sphere.object_cfg.spawn.radius == original_radius

    # Building after preflight applies the same overrides and realizes the variation.
    builder.build_env_cfg()

    # Check the effect of the override.
    assert sphere.object_cfg.spawn.radius == pytest.approx(TEST_OVERRIDE_RADIUS, abs=1e-6), (
        f"Hydra-overridden build-time variation must mutate '{TEST_ASSET_NAME}.object_cfg.spawn.radius' "
        f"to {TEST_OVERRIDE_RADIUS}; got {sphere.object_cfg.spawn.radius}."
    )
    return True


def test_hydra_override_applies_build_time_variation():
    assert run_function_with_persistent_simulation_app(
        _test_hydra_override_applies_build_time_variation,
        headless=HEADLESS,
    )


def _test_hydra_override_enables_runtime_variation_in_events_cfg(simulation_app):
    from isaaclab_arena.cli.isaaclab_arena_cli import arena_env_builder_cfg_from_argparse, get_isaaclab_arena_cli_parser
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder

    # The variation starts disabled; the Hydra override must enable it so the event
    # term is included in env_cfg.events.
    arena_env = get_runtime_test_environment(enabled=False)
    args_cli = get_isaaclab_arena_cli_parser().parse_args(["--num_envs", "1"])
    builder = ArenaEnvBuilder(
        arena_env,
        arena_env_builder_cfg_from_argparse(args_cli),
        hydra_overrides=[f"{TEST_ASSET_NAME}.test_runtime.enabled=true"],
    )

    # Overrides are applied by build_env_cfg, so build the configuration before checking the effect.
    env_cfg, _ = builder.build_env_cfg()

    assert hasattr(
        env_cfg.events, TEST_EVENT_NAME
    ), f"Expected env_cfg.events to contain '{TEST_EVENT_NAME}'; got event fields: {sorted(vars(env_cfg.events))}."
    event_cfg = getattr(env_cfg.events, TEST_EVENT_NAME)
    assert event_cfg.func is noop_test_variation_event
    assert event_cfg.mode == "reset"
    assert event_cfg.params["asset_cfg"].name == TEST_ASSET_NAME
    return True


def test_hydra_override_enables_runtime_variation_in_events_cfg():
    assert run_function_with_persistent_simulation_app(
        _test_hydra_override_enables_runtime_variation_in_events_cfg,
        headless=HEADLESS,
    )


class _MockHost:
    name = TEST_ASSET_NAME


@pytest.mark.parametrize("prefix", ["+", "++"])
@pytest.mark.parametrize("from_mapping", [False, True])
def test_variation_overrides_cannot_add_fields(prefix, from_mapping):
    variations = {TEST_ASSET_NAME: [TestBuildTimeVariation(_MockHost())]}
    path = f"{prefix}{TEST_ASSET_NAME}.test_build_time.no_such_field"
    overrides = variations_hydra.overrides_from_dict({path: True}) if from_mapping else [f"{path}=true"]

    with pytest.raises(AssertionError, match="Variation overrides cannot add fields") as exc_info:
        variations_hydra.apply_overrides(variations, overrides)
    assert overrides[0] in str(exc_info.value)


def test_unknown_variation_override_raises_with_available_paths():
    variations = {TEST_ASSET_NAME: [TestBuildTimeVariation(_MockHost())]}
    with pytest.raises(ValueError, match="Unknown Hydra variation override") as exc_info:
        variations_hydra.apply_overrides(
            variations,
            [f"{TEST_ASSET_NAME}.no_such_variation.enabled=true"],
        )
    message = str(exc_info.value)
    assert f"{TEST_ASSET_NAME}.test_build_time" in message
    assert "Available variation paths" in message


def test_asset_name_not_valid_identifier_raises():
    # An asset name that is not a valid Python identifier (e.g. "3-box") is used as a
    # field name when building the VariationsCfg dataclass. _build_variations_cfg_type asserts
    # this up front with a clear message rather than letting make_dataclass raise an opaque
    # error.
    invalid_asset_name = "3-box"
    variations = {invalid_asset_name: [TestBuildTimeVariation(_MockHost())]}
    with pytest.raises(AssertionError, match="must be a valid Python identifier"):
        variations_hydra.apply_overrides(
            variations,
            [f"{invalid_asset_name}.test_build_time.enabled=true"],
        )
