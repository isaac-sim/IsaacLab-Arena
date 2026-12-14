# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for registered SimReady objects and their USD spawn configuration."""

from __future__ import annotations

import pytest

from isaaclab_arena.assets.registries import AssetRegistry, ensure_assets_registered
from isaaclab_arena.environment_spec.arena_env_graph_types import AssetSpec

# SimReadyUsdObject is imported inside each test rather than here: it pulls in the asset base
# classes, which import pxr, and pxr loaded during collection breaks the simulation tests that
# start SimulationApp later in the same process.


def test_simready_usd_object_registered():
    from isaaclab_arena.assets.simready_object_library import SimReadyUsdObject

    ensure_assets_registered()
    cls = AssetRegistry().get_asset_by_name("simready_usd_object")
    assert cls is SimReadyUsdObject
    assert cls.registry_name == "simready_usd_object"
    assert "sim-ready" in cls.tags


def test_asset_spec_accepts_simready_usd_path():
    ensure_assets_registered()
    spec = AssetSpec(
        id="hammer",
        registry_name="simready_usd_object",
        params={"usd_path": "https://example.com/hammer.usd"},
    )
    assert spec.registry_name == "simready_usd_object"
    assert spec.params["usd_path"] == "https://example.com/hammer.usd"


def test_asset_spec_drops_tags_copied_out_of_the_catalogue():
    from isaaclab_arena.assets.simready_object_library import SimReadyUsdObject

    ensure_assets_registered()
    # The catalogue lists every object as "name tags=[...]", so a generated spec often copies the
    # tags into params. The asset class passes its own tags to Asset.__init__, so a copy that
    # reached the constructor would be a duplicate keyword argument and fail the build.
    spec = AssetSpec(
        id="hammer",
        registry_name="simready_usd_object",
        params={"usd_path": "https://example.com/hammer.usd", "tags": ["sim-ready", "hammer"]},
    )
    assert "tags" not in spec.params
    assert spec.params["usd_path"] == "https://example.com/hammer.usd"
    assert "sim-ready" in SimReadyUsdObject.tags


def test_simready_usd_object_enables_physics_variant_by_default(tmp_path):
    from isaaclab_arena.assets.simready_object_library import SimReadyUsdObject
    from isaaclab_arena.tests.utils.usd_stages import add_body, new_stage

    ensure_assets_registered()
    # A real USD file, because the object reads it to work out its type.
    stage = new_stage()
    add_body(stage, "body_01")
    usd_path = str(tmp_path / "kettle.usd")
    assert stage.Export(usd_path)

    obj = SimReadyUsdObject(usd_path=usd_path, name="kettle")
    assert obj.spawn_cfg_addon["variants"] == {"Physics": "physics"}
    spawn = obj._get_spawn_cfg(activate_contact_sensors=True)
    assert spawn.variants == {"Physics": "physics"}
    assert obj.usd_path == usd_path


def test_simready_usd_object_resolves_central_url(monkeypatch):
    from isaaclab_arena.assets.simready_object_library import SimReadyUsdObject
    from isaaclab_arena.assets.sources.simready_central import SimReadyCentralUsdSource

    url = f"hf://huggingface.co/datasets/nvidia/simready-assets/resolve/{'a' * 40}/pallet/simready_usd/pallet.usd"
    resolved_urls = []

    def to_local_usd_path(source: SimReadyCentralUsdSource) -> str:
        resolved_urls.append(source.url)
        return "/cache/pallet.usd"

    monkeypatch.setattr(SimReadyCentralUsdSource, "to_local_usd_path", to_local_usd_path)

    obj = SimReadyUsdObject(usd_path=url)

    assert obj.usd_path == "/cache/pallet.usd"
    assert obj.spawn_cfg_addon["variants"] == {"Physics": "physics", "PhysX": "Enabled"}
    assert obj._get_spawn_cfg().variants == {"Physics": "physics", "PhysX": "Enabled"}
    assert resolved_urls == [url]


def test_simready_search_registry_name_derives_an_identifier_from_the_phrase():
    from isaaclab_arena.assets.simready_object_library import simready_search_registry_name

    assert simready_search_registry_name("green trash can", "a.usd").startswith("simready_green_trash_can_")
    assert simready_search_registry_name("  Chrome/Watering-Can  ", "a.usd").startswith("simready_chrome_watering_can_")


def test_register_searched_simready_object_makes_it_a_catalogue_entry():
    from isaaclab_arena.assets.object_type import ObjectType
    from isaaclab_arena.assets.simready_object_library import register_searched_simready_object

    ensure_assets_registered()
    asset_cls = register_searched_simready_object(
        "green trash can", "s3://bucket/trash_can.usd", ("sim-ready", "green")
    )
    assert asset_cls.registry_name.startswith("simready_green_trash_can_")
    assert AssetRegistry().get_asset_by_name(asset_cls.registry_name) is asset_cls
    # Rigid, so the entry can also be an object_set member; the search only accepts one rigid body.
    assert asset_cls.object_type is ObjectType.RIGID
    assert "green" in asset_cls.tags


def test_a_searched_asset_resolves_its_usd_path_without_spec_params():
    from isaaclab_arena.assets.simready_object_library import register_searched_simready_object

    ensure_assets_registered()
    asset_cls = register_searched_simready_object("chrome watering can", "s3://bucket/watering_can.usd")
    # The path is baked into the registered class, so a spec naming it carries no params at all.
    spec = AssetSpec(id="watering_can", registry_name=asset_cls.registry_name)
    assert spec.resolve_usd_path() == "s3://bucket/watering_can.usd"


def test_registering_distinct_assets_for_the_same_phrase_preserves_both():
    from isaaclab_arena.assets.simready_object_library import register_searched_simready_object

    ensure_assets_registered()
    first = register_searched_simready_object("steel kettle", "s3://bucket/kettle_a.usd")
    second = register_searched_simready_object("steel kettle", "s3://bucket/kettle_b.usd")
    assert second is not first
    assert first.registry_name != second.registry_name
    assert AssetSpec(id="first", registry_name=first.registry_name).resolve_usd_path() == "s3://bucket/kettle_a.usd"
    assert AssetSpec(id="second", registry_name=second.registry_name).resolve_usd_path() == "s3://bucket/kettle_b.usd"
    assert register_searched_simready_object("steel kettle", "s3://bucket/kettle_a.usd") is first


@pytest.mark.parametrize("variant_type", ["dict", "configclass"])
def test_simready_factory_merges_variant_selections_without_mutating_inputs(tmp_path, variant_type):
    from isaaclab.utils import configclass

    from isaaclab_arena.assets.simready_object_library import SimReadyUsdObject
    from isaaclab_arena.tests.utils.usd_stages import add_body, new_stage

    stage = new_stage()
    add_body(stage, "body")
    usd_path = str(tmp_path / "rigid.usda")
    assert stage.Export(usd_path)

    @configclass
    class VariantSelections:
        Physics: str = "custom"
        Quality: str = "High"

    if variant_type == "configclass":
        caller_variants = VariantSelections()
        expected = {"Physics": "custom", "Quality": "High"}
    else:
        caller_variants = {"Quality": "High"}
        expected = {"Physics": "physics", "Quality": "High"}
    addon = {"variants": caller_variants}

    obj = SimReadyUsdObject(usd_path=usd_path, spawn_cfg_addon=addon)

    assert obj.spawn_cfg_addon["variants"] == expected
    assert obj.object_cfg.spawn.variants == expected
    assert addon["variants"] is caller_variants
    if variant_type == "configclass":
        assert caller_variants.to_dict() == expected
    else:
        assert caller_variants == {"Quality": "High"}


def test_lab_tabletop_catalog_registered_with_native_spawners():
    from pathlib import PurePosixPath

    from isaaclab_tasks.contrib.heterogeneous_tasks.heterogeneous_tasks_env_cfg import ASSET_CATALOG, TABLE_VARIANTS

    registry = AssetRegistry()
    catalog = dict(ASSET_CATALOG)
    for table in TABLE_VARIANTS:
        label = PurePosixPath(table.spawn.usd_path).stem.removeprefix("sm_")
        catalog[label] = table.spawn
    assert len(catalog) == 109
    for label, source in catalog.items():
        cls = registry.get_asset_by_name(f"simready_{label.lower()}")
        asset = cls(name="scene_role")
        assert asset.name == "scene_role"
        assert asset.usd_path == source.usd_path
        assert dict(source.semantic_tags)["category"] in asset.tags
        spawn = asset.object_cfg.spawn
        assert spawn.to_dict() == source.replace(activate_contact_sensors=True).to_dict()

    apple = registry.get_asset_by_name("simready_red_delicious_apple_a01")
    assert apple(scale=(0.5, 0.5, 0.5)).object_cfg.spawn.scale == (0.5, 0.5, 0.5)
    assert apple().object_cfg.spawn.scale is None
