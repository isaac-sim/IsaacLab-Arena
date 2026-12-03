# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""End-to-end test for graph-spec -> live IsaacLabArenaEnvironment conversion.

Lives apart from in-process graph-spec validation tests on purpose: those call
``spec.validate()``, which transitively imports ``pxr`` (relation-class resolution). The
persistent in-process ``SimulationApp`` here cannot start if ``pxr`` was imported first, so the
sim test must not share a process with those pxr-importing tests. Keeping it solo lets the app
launch cleanly before any ``pxr`` import.
"""

from pathlib import Path

import pytest

from isaaclab_arena.environment_spec.arena_env_graph_spec import ArenaEnvGraphSpec
from isaaclab_arena.environment_spec.arena_env_graph_types import (
    AssetSpec,
    CompositeTaskSpec,
    TaskCompositionType,
    TaskSpec,
)

TEST_DATA_DIR = Path(__file__).parent / "test_data"


def _test_arena_env_graph_conversion_builds_sequential_pick_and_place_task(simulation_app):
    from isaaclab_arena.tasks.composite_task_base import CompositeTaskBase
    from isaaclab_arena.tasks.pick_and_place_task import PickAndPlaceTask

    spec = ArenaEnvGraphSpec.from_yaml(TEST_DATA_DIR / "pick_and_place_maple_table_env_graph.yaml")
    arena_env = spec.to_arena_env()

    assert arena_env.name == "pick_and_place_maple_table_default"
    assert isinstance(arena_env.task, CompositeTaskBase)
    assert arena_env.task.subtasks_are_sequential is True
    assert arena_env.task.desired_subtask_success_state is None
    assert len(arena_env.task.subtasks) == 2
    assert all(isinstance(subtask, PickAndPlaceTask) for subtask in arena_env.task.subtasks)
    assert arena_env.task.subtasks[0].pick_up_object.name == "rubiks_cube_hot3d_robolab"
    assert arena_env.task.subtasks[1].pick_up_object.name == "mug_ycb_robolab"
    assert all(subtask.destination_location.name == "bowl_ycb_robolab" for subtask in arena_env.task.subtasks)
    assert all(subtask.background_scene.name == "maple_table_robolab" for subtask in arena_env.task.subtasks)

    return True


def test_arena_env_graph_conversion_builds_sequential_pick_and_place_task():

    from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

    result = run_function_with_persistent_simulation_app(
        _test_arena_env_graph_conversion_builds_sequential_pick_and_place_task
    )
    assert result


def _test_composite_task_episode_length_sums_subtasks(simulation_app):
    spec = ArenaEnvGraphSpec.from_yaml(TEST_DATA_DIR / "two_subtask_episode_length_env_graph.yaml")
    arena_env = spec.to_arena_env()

    assert [subtask.get_episode_length_s() for subtask in arena_env.task.subtasks] == [20.0, 30.0]
    assert arena_env.task.get_episode_length_s() == 50.0

    return True


def test_composite_task_episode_length_sums_subtasks():
    from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

    result = run_function_with_persistent_simulation_app(_test_composite_task_episode_length_sums_subtasks)
    assert result


def _test_get_arena_builder_from_cli_builds_env_from_graph_yaml(simulation_app):
    import argparse
    import sys

    from isaaclab_arena_environments.cli import get_arena_builder_from_cli, get_isaaclab_arena_environments_cli_parser

    yaml_path = str(TEST_DATA_DIR / "pick_and_place_maple_table_env_graph.yaml")

    # --env_spec with no example-environment subcommand: parses (subcommand is
    # optional) and the runner builds the env from the graph spec instead of the registry.
    sys.argv = ["environment_runner.py", "--env_spec", yaml_path]
    args = get_isaaclab_arena_environments_cli_parser().parse_args()

    builder = get_arena_builder_from_cli(args)
    assert builder.arena_env.name == "pick_and_place_maple_table_default"

    # The flags the YAML declares under `cli_override_specs` are registered dynamically by the
    # environments parser (not hardcoded). Confirm --object parses through that real parser
    # path and that apply_cli_override_args swaps the declared target asset's registry_name.
    sys.argv = ["environment_runner.py", "--env_spec", yaml_path, "--object", "dex_cube"]
    args = get_isaaclab_arena_environments_cli_parser().parse_args()
    assert args.object == "dex_cube"
    spec = ArenaEnvGraphSpec.from_yaml(yaml_path)
    spec.apply_cli_override_args(args)
    cube = next(obj for obj in spec.objects if obj.id == "rubiks_cube_hot3d_robolab")
    assert cube.registry_name == "dex_cube"

    # A non-existent --env_spec fails with a "not found" FileNotFoundError from the YAML
    # loader. The parser hits it while building, when it reads the graph's declared override flags.
    sys.argv = ["environment_runner.py", "--env_spec", "/no/such/env_graph.yaml"]
    with pytest.raises(FileNotFoundError, match="not found"):
        get_isaaclab_arena_environments_cli_parser()

    # Neither source, or both at once, is rejected by the exactly-one-source assert.
    for bad in (
        argparse.Namespace(env_spec=None, example_environment=None),
        argparse.Namespace(env_spec=yaml_path, example_environment="lift_object"),
    ):
        with pytest.raises(AssertionError):
            get_arena_builder_from_cli(bad)

    return True


def test_get_arena_builder_from_cli_builds_env_from_graph_yaml():

    from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

    result = run_function_with_persistent_simulation_app(_test_get_arena_builder_from_cli_builds_env_from_graph_yaml)
    assert result


def _test_arena_env_graph_conversion_builds_object_set_node(simulation_app):
    from isaaclab_arena.assets.object_set import RigidObjectSet

    spec = ArenaEnvGraphSpec.from_yaml(TEST_DATA_DIR / "object_set_maple_table_env_graph.yaml")
    arena_env = spec.to_arena_env()

    object_set = arena_env.scene.assets["pick_up_object_set"]
    assert isinstance(object_set, RigidObjectSet)
    assert len(object_set.objects) == 2
    assert len(object_set.object_cfg.spawn.assets_cfg) == 2
    assert object_set.random_choice

    # The set is a single node: the task manipulates it, and each env gets one of its members.
    assert arena_env.task.pick_up_object is object_set
    object_set.assign_variants(num_envs=4)
    assert len(object_set.object_cfg.spawn.assets_cfg) == 4

    return True


def test_arena_env_graph_conversion_builds_object_set_node():
    from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

    result = run_function_with_persistent_simulation_app(_test_arena_env_graph_conversion_builds_object_set_node)
    assert result


def _minimal_scene_spec(*, objects: list[AssetSpec]) -> ArenaEnvGraphSpec:
    return ArenaEnvGraphSpec(
        env_name="lighting_test",
        embodiment=AssetSpec(id="robot", registry_name="droid_abs_joint_pos"),
        background=AssetSpec(id="background", registry_name="maple_table_robolab"),
        objects=objects,
        task=CompositeTaskSpec(
            composition=TaskCompositionType.ATOMIC,
            description="noop task",
            subtasks=[
                TaskSpec(
                    kind="PickAndPlaceTask",
                    params={
                        "pick_up_object": objects[0].id,
                        "destination_location": objects[0].id,
                        "background_scene": "background",
                    },
                )
            ],
        ),
    )


def _lights_of_type(arena_env, light_cls) -> list:
    return [asset for asset in arena_env.scene.assets.values() if isinstance(asset, light_cls)]


def _test_default_light_is_injected_when_scene_has_none(simulation_app):
    from isaaclab_arena.assets.object_library import DirectionalLight, DomeLight

    # A single YCB object with no light asset and no light baked into its USD: the converter
    # must inject a default light so the env does not render black.
    spec = _minimal_scene_spec(objects=[AssetSpec(id="mug", registry_name="mug_ycb_robolab")])
    arena_env = spec.to_arena_env()

    assert len(_lights_of_type(arena_env, DomeLight)) == 1

    # The directional light comes along so lighting variations have a target, but is off until one
    # of its variations activates it.
    directional_lights = _lights_of_type(arena_env, DirectionalLight)
    assert len(directional_lights) == 1
    assert directional_lights[0].spawner_cfg.intensity == 0.0

    # An explicit light suppresses injection — no double-lighting, and no directional light either.
    explicit = _minimal_scene_spec(
        objects=[
            AssetSpec(id="mug", registry_name="mug_ycb_robolab"),
            AssetSpec(id="my_light", registry_name="light"),
        ]
    )
    explicit_env = explicit.to_arena_env()
    assert len(_lights_of_type(explicit_env, DomeLight)) == 1
    assert len(_lights_of_type(explicit_env, DirectionalLight)) == 0

    # The injected lights own their spawner cfgs: turning the directional light off above must not
    # have darkened the shared class default for later builds.
    assert DirectionalLight.default_spawner_cfg.intensity == DirectionalLight.default_intensity

    return True


def test_default_light_is_injected_when_scene_has_none():
    from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

    result = run_function_with_persistent_simulation_app(_test_default_light_is_injected_when_scene_has_none)
    assert result


def _test_direction_variation_lights_injected_directional_light(simulation_app):
    from isaaclab_arena.assets.object_library import DirectionalLight, DomeLight

    spec = _minimal_scene_spec(objects=[AssetSpec(id="mug", registry_name="mug_ycb_robolab")])
    arena_env = spec.to_arena_env()
    dome_light = _lights_of_type(arena_env, DomeLight)[0]
    directional_light = _lights_of_type(arena_env, DirectionalLight)[0]

    direction_variation = directional_light.get_variation("direction")
    direction_variation.enable()
    direction_variation.configure_at_build_time(seed=0, variation_key=f"{directional_light.name}.direction")

    # Enabling the variation lights the sun and dims the dome so the sun's shadows are visible.
    assert directional_light.spawner_cfg.intensity == DirectionalLight.default_intensity
    assert dome_light.spawner_cfg.intensity == direction_variation.cfg.dome_intensity_when_active

    return True


def test_direction_variation_lights_injected_directional_light():
    from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

    result = run_function_with_persistent_simulation_app(_test_direction_variation_lights_injected_directional_light)
    assert result


def _test_graph_parses_asset_poses(simulation_app):
    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.utils.pose import Pose

    spec = ArenaEnvGraphSpec.from_yaml(TEST_DATA_DIR / "pick_and_place_maple_table_env_graph.yaml")
    posed_assets = [spec.embodiment, *spec.objects]
    for asset_spec in posed_assets:
        asset_spec.params["initial_pose"] = {"position_xyz": [0.1, 0.2, 0.8]}
    serialized = spec.to_dict()
    arena_env = spec.to_arena_env()

    # Every posed constructor receives Pose, while the reusable graph retains YAML mappings.
    expected = Pose(position_xyz=(0.1, 0.2, 0.8))
    assert isinstance(arena_env.embodiment.get_initial_pose(), Pose)
    assert arena_env.embodiment.get_initial_pose() == expected
    for obj in spec.objects:
        asset = arena_env.scene.assets[obj.id]
        assert asset.get_initial_pose() == expected
        assert obj.resolve_usd_path() == asset.usd_path
        direct = AssetRegistry().get_asset_by_name(obj.registry_name)(initial_pose=expected)
        assert direct.get_initial_pose() == expected
    assert spec.to_dict() == serialized
    return True


def test_graph_parses_asset_poses():
    from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

    assert run_function_with_persistent_simulation_app(_test_graph_parses_asset_poses)


def _test_explicit_light_nodes_expose_variations(simulation_app):
    from isaaclab_arena.assets.object_library import DirectionalLight, DomeLight, SphereLight

    spec = _minimal_scene_spec(
        objects=[
            AssetSpec(id="mug", registry_name="mug_ycb_robolab"),
            AssetSpec(id="light", registry_name="light"),
            AssetSpec(id="sphere_light", registry_name="sphere_light"),
        ]
    )
    arena_env = spec.to_arena_env()

    # Explicit lights suppress default injection: exactly one dome, one sphere, no directional light.
    assert len(_lights_of_type(arena_env, DomeLight)) == 1
    assert len(_lights_of_type(arena_env, SphereLight)) == 1
    assert len(_lights_of_type(arena_env, DirectionalLight)) == 0

    # Variation keys are the node ids.
    variations = arena_env.scene.get_asset_variations()
    light_variation_names = {variation.name for variation in variations["light"]}
    assert {"hdr_image", "intensity", "color"} <= light_variation_names
    sphere_variation_names = {variation.name for variation in variations["sphere_light"]}
    assert {"intensity", "color"} <= sphere_variation_names
    return True


def test_explicit_light_nodes_expose_variations():
    from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

    assert run_function_with_persistent_simulation_app(_test_explicit_light_nodes_expose_variations)


def _test_graph_without_robot(_simulation_app):
    import argparse
    import yaml

    from pydantic import ValidationError

    from isaaclab_arena.agentic_environment_generation.catalogues import (
        build_asset_catalogue,
        build_relation_catalogue,
        build_task_catalogue,
    )
    from isaaclab_arena.agentic_environment_generation.spec_validation import collect_catalogue_validation_trace
    from isaaclab_arena_examples.agentic_environment_generation.cli_runner import _iter_printable_assets
    from isaaclab_arena_examples.agentic_environment_generation.review_gui.spec_visualization.mermaid_graph import (
        render_mermaid_graph,
    )

    data = yaml.safe_load((TEST_DATA_DIR / "minimal_maple_table_env_graph.yaml").read_text())
    data.pop("embodiment")
    data["cli_override_specs"] = [{"arg": "object", "target_node_id": "rubiks_cube_hot3d_robolab"}]

    for embodiment_fields in ({}, {"embodiment": None}):
        spec = ArenaEnvGraphSpec.from_dict({**data, **embodiment_fields})
        assert spec.embodiment is None
        assert "embodiment" not in spec.to_dict()
        assert ArenaEnvGraphSpec.from_dict(spec.to_dict()).embodiment is None
        assert all(role != "embodiment" for role, *_ in _iter_printable_assets(spec))
        assert "franka_ik" not in render_mermaid_graph(spec)
        assert not collect_catalogue_validation_trace(
            spec, build_asset_catalogue(), build_task_catalogue(), build_relation_catalogue()
        )

        # Object overrides still work when no robot is available to override.
        spec.apply_cli_override_args(argparse.Namespace(object="dex_cube"))
        assert spec.objects[0].registry_name == "dex_cube"
        for enable_cameras in (False, True):
            arena_env = spec.to_arena_env(enable_cameras=enable_cameras)
            assert arena_env.embodiment is None
            assert arena_env.task.pick_up_object is arena_env.scene.assets["rubiks_cube_hot3d_robolab"]

    invalid_relation = {"kind": "on", "subject": "franka_ik", "reference": "maple_table_robolab"}
    with pytest.raises(ValidationError, match="unknown subject 'franka_ik'"):
        ArenaEnvGraphSpec.from_dict({**data, "relations": [*data["relations"], invalid_relation]})
    with pytest.raises(ValidationError, match="unknown or non-swappable asset 'franka_ik'"):
        ArenaEnvGraphSpec.from_dict({
            **data,
            "cli_override_specs": [{"arg": "robot", "target_node_id": "franka_ik"}],
        })

    return True


def test_graph_without_robot():
    from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

    assert run_function_with_persistent_simulation_app(_test_graph_without_robot)
