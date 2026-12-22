# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check MDP2 variation support and camera renderer limits before sampling."""

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_mdp2_variation_support(simulation_app) -> bool:
    from isaaclab_experimental import mdp2

    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.utils.camera_renderer import CameraRenderer
    from isaaclab_arena.variations.camera_extrinsics_variation import CameraExtrinsicsVariation
    from isaaclab_arena.variations.camera_intrinsics_variation import CameraIntrinsicsVariation
    from isaaclab_arena.variations.hdr_image_variation import HDRImageVariation
    from isaaclab_arena.variations.light_color_temperature_variation import LightColorTemperatureVariation
    from isaaclab_arena.variations.light_color_variation import LightColorVariation
    from isaaclab_arena.variations.light_direction_variation import LightDirectionVariation
    from isaaclab_arena.variations.light_intensity_variation import LightIntensityVariation
    from isaaclab_arena.variations.object_disappear_variation import ObjectDisappearVariation
    from isaaclab_arena.variations.object_mass_variation import ObjectMassVariation

    registry = AssetRegistry()
    plain_dome = registry.get_asset_by_name("light")()
    textured_dome = registry.get_asset_by_name("light")(hdr="home_office_robolab")
    sun = registry.get_asset_by_name("directional_light")()
    sphere = registry.get_asset_by_name("sphere_light")()
    dome_variations = (LightIntensityVariation, LightColorVariation, LightColorTemperatureVariation)

    # Newton Warp cameras render a dome light without a texture, as ambient light, and the distant light.
    for variation_type in dome_variations:
        variation_type(plain_dome).assert_supported_by_renderer(CameraRenderer.NEWTON_WARP)
    for variation_type in (LightDirectionVariation, *dome_variations):
        variation_type(sun).assert_supported_by_renderer(CameraRenderer.NEWTON_WARP)

    # OVRTX renders HDR domes and per-environment lights. Newton Warp ignores them.
    hdr_variations = [HDRImageVariation(plain_dome)]
    hdr_variations.extend(variation_type(textured_dome) for variation_type in dome_variations)
    for variation in hdr_variations:
        variation.assert_supported_in_mdp2()
        variation.assert_supported_by_renderer(CameraRenderer.OVRTX)
        with pytest.raises(AssertionError, match="HDR texture"):
            variation.assert_supported_by_renderer(CameraRenderer.NEWTON_WARP)
    for variation_type in (LightIntensityVariation, LightColorVariation):
        variation = variation_type(sphere)
        variation.assert_supported_in_mdp2()
        variation.assert_supported_by_renderer(CameraRenderer.OVRTX)
        with pytest.raises(AssertionError, match="lights of each world"):
            variation.assert_supported_by_renderer(CameraRenderer.NEWTON_WARP)

    # Each supported run-time variation contributes its reset event and recorded quantities directly.
    for variation in (
        ObjectMassVariation("box"),
        ObjectDisappearVariation("box"),
        CameraExtrinsicsVariation(camera_name="wrist_camera"),
    ):
        variation.assert_supported_in_mdp2()
        part = variation.get_mdp2_task_cfg()
        assert isinstance(part, mdp2.TaskCfg)
        assert part.events and part.quantities
        assert all(quantity.record for quantity in part.quantities.values())
    with pytest.raises(AssertionError, match="no get_mdp2_task_cfg"):
        CameraIntrinsicsVariation(camera_name="wrist_camera", camera_rig=None).assert_supported_in_mdp2()
    return True


def test_mdp2_variation_support():
    assert run_function_with_persistent_simulation_app(_test_mdp2_variation_support)


def _test_mdp2_mass_lower_bound(simulation_app) -> bool:
    import torch

    from isaaclab_arena.variations.object_mass_variation import ObjectMassVariation, ObjectMassVariationCfg
    from isaaclab_arena.variations.uniform_sampler import UniformSamplerCfg

    def mass_variation(low: float) -> ObjectMassVariation:
        cfg = ObjectMassVariationCfg(sampler_cfg=UniformSamplerCfg(low=[low], high=[0.05]))
        return ObjectMassVariation("gear", cfg=cfg)

    mass_variation(1e-6).get_mdp2_task_cfg()
    below = torch.nextafter(torch.tensor(1e-6), torch.tensor(0.0))
    with pytest.raises(AssertionError, match="minimum physical mass"):
        mass_variation(below.item()).get_mdp2_task_cfg()
    return True


def test_mdp2_mass_lower_bound():
    assert run_function_with_persistent_simulation_app(_test_mdp2_mass_lower_bound)
