# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for :class:`~isaaclab_arena.environment_spec.arena_env_graph_spec.ArenaEnvGraphSpec`."""

import os
import subprocess
import yaml
from pathlib import Path

import pytest
from pydantic import ValidationError

import isaaclab_arena_environments
from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.assets.registries import ObjectRelationLibraryRegistry, TaskRegistry
from isaaclab_arena.environment_spec.arena_env_graph_spec import ArenaEnvGraphSpec
from isaaclab_arena.environment_spec.arena_env_graph_types import CliOverrideSpec, TaskCompositionType
from isaaclab_arena.relations.relations import AtPosition, IsAnchor, On, PositionLimitsBox, PositionLimitsCylindrical
from isaaclab_arena.tests.utils.constants import TestConstants

TEST_DATA_DIR = Path(__file__).parent / "test_data"
_GRAPH = TEST_DATA_DIR / "pick_and_place_maple_table_env_graph.yaml"
_OBJECT_SET_GRAPH = TEST_DATA_DIR / "object_set_maple_table_env_graph.yaml"
_DEBUG_VIEW_GRAPH = TEST_DATA_DIR / "placement_debug_view_env_graph.yaml"


def test_graph_spec_loads_pick_and_place_yaml():
    spec = ArenaEnvGraphSpec.from_yaml(_GRAPH)

    assert spec.env_name == "pick_and_place_maple_table_default"
    assert spec.embodiment.registry_name == "droid_abs_joint_pos"
    assert spec.background.registry_name == "maple_table_robolab"
    assert len(spec.objects) == 3
    assert len(spec.object_references) == 1
    assert len(spec.relations) == 6
    assert len(spec.task.subtasks) == 2
    assert spec.task.composition is TaskCompositionType.SEQUENTIAL

    table = spec.object_references[0]
    assert table.id == "maple_table_robolab_table"
    assert table.parent_id == "maple_table_robolab"
    assert table.prim_path == "{ENV_REGEX_NS}/maple_table_robolab/table"
    assert table.object_type == ObjectType.RIGID

    mug = next(obj for obj in spec.objects if obj.id == "mug_ycb_robolab")
    assert mug.registry_name == "mug_ycb_robolab"

    task = spec.task.subtasks[0]
    assert task.kind == "PickAndPlaceTask"
    assert TaskRegistry().is_registered(task.kind)
    assert task.params["pick_up_object"] == "rubiks_cube_hot3d_robolab"
    assert task.params["destination_location"] == "bowl_ycb_robolab"

    second_task = spec.task.subtasks[1]
    assert second_task.kind == "PickAndPlaceTask"
    assert second_task.params["pick_up_object"] == "mug_ycb_robolab"

    cube_limits = spec.relations[2]
    assert cube_limits.kind == "position_limits_box"
    assert cube_limits.subject == "rubiks_cube_hot3d_robolab"
    assert cube_limits.reference is None
    assert cube_limits.params == {
        "x_limits": [0.55, 0.7],
        "y_limits": [-0.4, -0.1],
    }

    limits = PositionLimitsBox(**cube_limits.params)
    assert (limits.x_min, limits.x_max, limits.y_min, limits.y_max) == (0.55, 0.7, -0.4, -0.1)

    mug_position = spec.relations[5]
    assert mug_position.kind == "at_position"
    assert mug_position.subject == "mug_ycb_robolab"
    assert mug_position.reference is None
    assert mug_position.params == {"x": 0.65, "y": 0.25, "z": 0.85}

    table_anchor = spec.relations[0]
    assert table_anchor.kind == "is_anchor"
    assert table_anchor.subject == "maple_table_robolab_table"
    assert ObjectRelationLibraryRegistry().get_object_relation_by_name(table_anchor.kind) is IsAnchor
    assert ObjectRelationLibraryRegistry().get_object_relation_by_name(cube_limits.kind) is PositionLimitsBox
    assert ObjectRelationLibraryRegistry().get_object_relation_by_name(mug_position.kind) is AtPosition
    assert ObjectRelationLibraryRegistry().get_object_relation_by_name(spec.relations[1].kind) is On


def test_graph_spec_parses_default_physics_backend():
    from isaaclab_arena.utils.physics_backend import PhysicsBackend

    data = _minimal_env_graph_data()
    data["default_physics_backend"] = "newton"

    spec = ArenaEnvGraphSpec.from_dict(data)
    assert spec.default_physics_backend is PhysicsBackend.NEWTON


def test_graph_spec_tags_default_empty_and_round_trip():
    data = _minimal_env_graph_data()
    assert ArenaEnvGraphSpec.from_dict(data).tags == []

    data["tags"] = ["pick_and_place", "spatial_reasoning"]
    spec = ArenaEnvGraphSpec.from_dict(data)
    assert spec.tags == ["pick_and_place", "spatial_reasoning"]
    assert ArenaEnvGraphSpec.from_dict(spec.to_dict()).tags == spec.tags


@pytest.mark.parametrize("object_type", [ObjectType.BASE, ObjectType.RIGID])
def test_graph_spec_rejects_joint_defaults_on_non_articulation_reference(object_type):
    data = _minimal_env_graph_data()
    data["object_references"][0].update({
        "object_type": object_type.value,
        "params": {"initial_joint_positions": {"drawer_joint": 0.3}},
    })

    with pytest.raises(ValidationError, match="initial_joint_positions requires object_type=articulation"):
        ArenaEnvGraphSpec.from_dict(data)


def test_graph_spec_round_trips_pose_params_and_env_cfg_override():
    data = _minimal_env_graph_data()
    data["embodiment"].setdefault("params", {})["initial_pose"] = {
        "position_xyz": [1.0, 2.0, 3.0],
        "rotation_xyzw": [0.0, 0.0, 1.0, 0.0],
    }
    data["env_cfg_override"] = {
        "sim": {
            "physics": {
                "_target_": "isaaclab_newton.physics.NewtonCfg",
                "num_substeps": 4,
            }
        }
    }

    spec = ArenaEnvGraphSpec.from_dict(data)
    dumped = spec.to_dict()
    restored = ArenaEnvGraphSpec.from_dict(dumped)

    assert restored.embodiment.params["initial_pose"] == data["embodiment"]["params"]["initial_pose"]
    assert restored.env_cfg_override == data["env_cfg_override"]


def test_graph_spec_round_trips_and_builds_placer_params():
    from isaaclab_arena.environment_spec.placer_params_cfg_override import build_placer_params_from_override

    data = _minimal_env_graph_data()
    data["placer_params"] = {
        "placement_seed": 42,
        "resolve_on_reset": False,
        "random_yaw_init": True,
        "allow_best_loss_fallbacks": False,
        "max_placement_attempts": 30,
        "required_checks": [],
        "solver_params": {"clearance_m": 0.015},
    }

    spec = ArenaEnvGraphSpec.from_dict(data)
    restored = ArenaEnvGraphSpec.from_dict(spec.to_dict())
    params = build_placer_params_from_override(restored.placer_params)

    assert restored.placer_params == data["placer_params"]
    assert params.placement_seed == 42
    assert not params.resolve_on_reset
    assert params.random_yaw_init
    assert not params.allow_best_loss_fallbacks
    assert params.max_placement_attempts == 30
    assert params.solver_params.clearance_m == pytest.approx(0.015)
    assert not params.solver_params.verbose
    assert not params.solver_params.save_position_history
    assert params.required_checks == set()


def test_placer_params_null_fields_are_treated_as_omitted():
    from isaaclab_arena.environment_spec.placer_params_cfg_override import build_placer_params_from_override

    data = _minimal_env_graph_data()
    data["placer_params"] = {
        "random_yaw_init": None,
        "solver_params": {"clearance_m": None},
    }

    params = build_placer_params_from_override(ArenaEnvGraphSpec.from_dict(data).placer_params)

    assert not params.random_yaw_init
    assert params.solver_params.clearance_m == pytest.approx(0.01)


def test_graph_spec_converts_serialized_placer_param_types():
    from isaaclab_arena.environment_spec.placer_params_cfg_override import build_placer_params_from_override
    from isaaclab_arena.relations.collision_mode import CollisionMode

    data = _minimal_env_graph_data()
    data["placer_params"] = {
        "enabled_checks": ["no_overlap"],
        "solver_params": {
            "clearance_m": 0,
            "collision_mode": "mesh",
        },
    }

    params = build_placer_params_from_override(ArenaEnvGraphSpec.from_dict(data).placer_params)

    assert params.enabled_checks == {"no_overlap"}
    assert params.solver_params.clearance_m == 0.0
    assert isinstance(params.solver_params.clearance_m, float)
    assert params.solver_params.collision_mode is CollisionMode.MESH


@pytest.mark.parametrize(
    ("placer_params", "error_match"),
    [
        ({"unknown_field": True}, "Invalid placer_params"),
        ({"solver_params": {"lr": "fast"}}, "expected <class 'float'>, got str"),
        ({"max_placement_attempts": 0}, "max_placement_attempts must be positive"),
        ({"solver_params": {"clearance_m": -0.1}}, "clearance_m must be >= 0"),
        ({"solver_params": {"strategies": {}}}, "cannot be overridden"),
        ({"reachability_config": {"embodiment": "robot"}}, "cannot be overridden"),
        (
            {"enabled_checks": ["no_overlap"], "required_checks": ["on_relation"]},
            "required_checks must be a subset",
        ),
        ({"_target_": "builtins.dict"}, "Unsupported Hydra control key"),
    ],
)
def test_graph_spec_rejects_invalid_placer_params(placer_params, error_match):
    data = _minimal_env_graph_data()
    data["placer_params"] = placer_params

    with pytest.raises(ValidationError, match=error_match):
        ArenaEnvGraphSpec.from_dict(data)


def test_graph_spec_parses_radial_position_limits():
    """Graph specs preserve cylindrical position-limit parameters for relation construction."""

    data = _minimal_env_graph_data()
    data["relations"] = [{
        "kind": "position_limits_cylindrical",
        "subject": "cube",
        "params": {"center_x": 0.5, "center_y": -0.25, "radius_min": 0.1, "radius_max": 0.3},
    }]

    (relation_spec,) = ArenaEnvGraphSpec.from_dict(data).relations
    relation_class = ObjectRelationLibraryRegistry().get_object_relation_by_name(relation_spec.kind)
    relation = relation_class(**relation_spec.params)

    assert isinstance(relation, PositionLimitsCylindrical)
    assert relation.center_x == 0.5
    assert relation.center_y == -0.25
    assert relation.radius_min == 0.1
    assert relation.radius_max == 0.3


def test_graph_spec_accepts_legacy_position_limits_box_name():
    """The legacy YAML relation name continues to construct a box relation."""

    data = _minimal_env_graph_data()
    data["relations"] = [{
        "kind": "position_limits",
        "subject": "cube",
        "params": {"x_limits": [0.1, 0.3]},
    }]

    (relation_spec,) = ArenaEnvGraphSpec.from_dict(data).relations
    relation_class = ObjectRelationLibraryRegistry().get_object_relation_by_name(relation_spec.kind)
    relation = relation_class(**relation_spec.params)

    assert relation_class is PositionLimitsBox
    assert isinstance(relation, PositionLimitsBox)


def test_graph_spec_explains_an_unquoted_on_kind():
    """YAML 1.1 reads an unquoted ``on`` as true, so the error must say to quote it."""

    data = _minimal_env_graph_data()
    data["relations"] = yaml.safe_load("- kind: on\n  subject: cube\n  reference: table\n")

    with pytest.raises(ValidationError, match="quote it: kind: 'on'"):
        ArenaEnvGraphSpec.from_dict(data)


def test_graph_spec_loads_object_set_yaml():
    spec = ArenaEnvGraphSpec.from_yaml(_OBJECT_SET_GRAPH)

    assert len(spec.object_sets) == 1
    object_set = spec.object_sets[0]
    assert object_set.id == "pick_up_object_set"
    assert object_set.members == ["sweet_potato", "jug"]
    assert object_set.random_choice
    assert object_set.params == {}

    # An object set is one scene node: relations and task params address it by id like an object.
    on_relation = next(relation for relation in spec.relations if relation.subject == "pick_up_object_set")
    assert on_relation.kind == "on"
    assert on_relation.reference == "maple_table_robolab"
    assert spec.task.subtasks[0].params["pick_up_object"] == "pick_up_object_set"


def test_graph_spec_rejects_object_set_id_colliding_with_object():
    data = _minimal_env_graph_data()
    data["object_sets"] = [{"id": "cube", "members": ["sweet_potato", "jug"]}]
    with pytest.raises(ValidationError, match="Duplicate graph asset ids"):
        ArenaEnvGraphSpec.from_dict(data)


def test_graph_spec_rejects_object_set_without_valid_members():
    data = _minimal_env_graph_data()
    data["object_sets"] = [{"id": "variants", "members": []}]
    with pytest.raises(ValidationError, match="at least 1 item"):
        ArenaEnvGraphSpec.from_dict(data)

    data["object_sets"] = [{"id": "variants", "members": ["not_a_real_asset"]}]
    with pytest.raises(ValidationError, match="Unknown asset registry_name"):
        ArenaEnvGraphSpec.from_dict(data)


def test_graph_spec_rejects_non_rigid_object_set_member():
    data = _minimal_env_graph_data()
    data["object_sets"] = [{"id": "variants", "members": ["sweet_potato", "ground_plane"]}]
    with pytest.raises(ValidationError, match="must be a rigid object"):
        ArenaEnvGraphSpec.from_dict(data)


def test_graph_spec_rejects_object_set_params_shadowing_spec_fields():
    data = _minimal_env_graph_data()
    data["object_sets"] = [{"id": "variants", "members": ["sweet_potato"], "params": {"objects": []}}]
    with pytest.raises(ValidationError, match="params must not set"):
        ArenaEnvGraphSpec.from_dict(data)


def test_graph_spec_rejects_relation_referencing_unknown_object_set():
    data = _minimal_env_graph_data()
    data["object_sets"] = [{"id": "variants", "members": ["sweet_potato", "jug"]}]
    data["relations"].append({"kind": "on", "subject": "other_variants", "reference": "table"})
    with pytest.raises(ValidationError, match="unknown subject"):
        ArenaEnvGraphSpec.from_dict(data)


def test_graph_spec_parses_at_position():

    data = _minimal_env_graph_data()
    data["relations"] = [{
        "kind": "at_position",
        "subject": "cube",
        "params": {"x": 0.1, "y": 0.2, "z": 0.3},
    }]
    spec = ArenaEnvGraphSpec.from_dict(data)
    relation = spec.relations[0]
    assert relation.kind == "at_position"
    assert relation.subject == "cube"
    assert relation.reference is None
    assert relation.params == {"x": 0.1, "y": 0.2, "z": 0.3}


def test_cli_override_specs_parsed_from_yaml():
    spec = ArenaEnvGraphSpec.from_yaml(_GRAPH)
    overrides = {override.arg: override for override in spec.cli_override_specs}
    assert overrides["embodiment"].target_node_id == "droid_abs_joint_pos"
    assert overrides["object"].target_node_id == "rubiks_cube_hot3d_robolab"


def test_add_cli_override_args_registers_declared_flags():
    import argparse

    from isaaclab_arena_environments.cli import add_cli_override_args

    parser = argparse.ArgumentParser()
    specs = ArenaEnvGraphSpec.read_cli_override_specs(_GRAPH)
    add_cli_override_args(parser, specs)

    args = parser.parse_args(["--object", "dex_cube"])
    assert args.object == "dex_cube"
    assert args.embodiment is None


def test_apply_cli_override_args_swaps_declared_target_registry_names():
    import argparse

    spec = ArenaEnvGraphSpec.from_dict(_minimal_env_graph_data())
    spec.cli_override_specs = [
        CliOverrideSpec(arg="object", target_node_id="cube"),
        CliOverrideSpec(arg="embodiment", target_node_id="robot"),
    ]
    spec.apply_cli_override_args(argparse.Namespace(object="dex_cube", embodiment="franka_ik"))
    assert spec.objects[0].registry_name == "dex_cube"
    assert spec.embodiment.registry_name == "franka_ik"


def test_apply_cli_override_args_leaves_unset_flags_as_authored():
    import argparse

    spec = ArenaEnvGraphSpec.from_dict(_minimal_env_graph_data())
    spec.cli_override_specs = [CliOverrideSpec(arg="object", target_node_id="cube")]
    spec.apply_cli_override_args(argparse.Namespace(object=None))
    assert spec.objects[0].registry_name == "rubiks_cube_hot3d_robolab"


def test_validate_rejects_cli_override_targeting_unknown_asset():
    data = _minimal_env_graph_data()
    data["cli_override_specs"] = [{"arg": "object", "target_node_id": "missing_node"}]
    with pytest.raises(ValidationError, match="targets unknown or non-swappable asset"):
        ArenaEnvGraphSpec.from_dict(data)


def test_validate_rejects_duplicate_cli_override_args():
    data = _minimal_env_graph_data()
    data["cli_override_specs"] = [
        {"arg": "object", "target_node_id": "cube"},
        {"arg": "object", "target_node_id": "robot"},
    ]
    with pytest.raises(ValidationError, match="Duplicate cli_override arg '--object'"):
        ArenaEnvGraphSpec.from_dict(data)


def test_from_yaml_rejects_missing_path_with_clear_message():
    with pytest.raises(FileNotFoundError, match="Env graph spec YAML not found"):
        ArenaEnvGraphSpec.from_yaml(TEST_DATA_DIR / "does_not_exist.yaml")


def test_read_cli_override_specs_rejects_missing_path_with_clear_message():
    with pytest.raises(FileNotFoundError, match="Env graph spec YAML not found"):
        ArenaEnvGraphSpec.read_cli_override_specs(TEST_DATA_DIR / "does_not_exist.yaml")


def test_graph_spec_rejects_invalid_data():
    cases = [
        (
            "duplicate object id",
            lambda data: data["objects"].append(
                {"id": "cube", "registry_name": "rubiks_cube_hot3d_robolab", "params": {}}
            ),
            "Duplicate graph asset ids",
        ),
        (
            "binary relationship missing reference",
            lambda data: data["relations"].append({"kind": "on", "subject": "cube"}),
            "requires relation.reference",
        ),
        (
            "unary relationship with reference",
            lambda data: data["relations"][0].update({"reference": "background"}),
            "must not define relation.reference",
        ),
        (
            "unknown object reference parent",
            lambda data: data["object_references"].append({
                "id": "orphan_table",
                "parent_id": "missing",
                "prim_path": "/World/table",
                "object_type": "rigid",
            }),
            "references invalid parent",
        ),
        (
            "object reference parent declared later",
            lambda data: data["object_references"].insert(
                0,
                {
                    "id": "table_body",
                    "parent_id": "table",
                    "prim_path": "body",
                    "object_type": "base",
                },
            ),
            "references invalid parent",
        ),
        (
            "unknown task kind",
            lambda data: data["task"]["subtasks"][0].update({"kind": "UnknownTask"}),
            "Unknown task kind 'UnknownTask'",
        ),
        (
            "unknown spatial relation kind",
            lambda data: data["relations"][0].update({"kind": "unknown"}),
            "Unknown relation kind 'unknown'",
        ),
        (
            "unknown registry name",
            lambda data: data["objects"][0].update({"registry_name": "not_a_real_asset"}),
            "Unknown asset registry_name",
        ),
        (
            "atomic composition with two subtasks",
            lambda data: (
                data["task"].update({"composition": "atomic"}),
                data["task"]["subtasks"].append({
                    "kind": "PickAndPlaceTask",
                    "params": {
                        "pick_up_object": "cube",
                        "destination_location": "background",
                        "background_scene": "background",
                    },
                }),
            ),
            "composition 'atomic' requires exactly one atomic task",
        ),
        (
            "parallel composition with one subtask",
            lambda data: data["task"].update({"composition": "parallel"}),
            "composition 'parallel' requires at least two atomic tasks",
        ),
    ]

    for label, mutate, error_match in cases:
        data = _minimal_env_graph_data()
        mutate(data)
        with pytest.raises(ValidationError) as exc_info:
            ArenaEnvGraphSpec.from_dict(data)
        assert error_match in str(exc_info.value), label


def test_graph_spec_rejects_unknown_relation_subject():
    data = ArenaEnvGraphSpec.from_yaml(_GRAPH).to_dict()
    data["relations"][0]["subject"] = "missing_node"
    with pytest.raises(ValidationError, match="unknown subject"):
        ArenaEnvGraphSpec.from_dict(data)


def test_graph_spec_accepts_missing_object_reference_prim_path():
    data = ArenaEnvGraphSpec.from_yaml(_GRAPH).to_dict()
    data["object_references"][0].pop("prim_path", None)
    spec = ArenaEnvGraphSpec.from_dict(data)
    assert spec.object_references[0].prim_path is None


def test_graph_spec_accepts_reference_to_earlier_reference():
    data = _minimal_env_graph_data()
    data["object_references"][0]["object_type"] = "articulation"
    data["object_references"].append({
        "id": "table_body",
        "parent_id": "table",
        "prim_path": "body",
        "object_type": "base",
    })

    spec = ArenaEnvGraphSpec.from_dict(data)

    assert spec.object_references[1].parent_id == "table"


@pytest.mark.parametrize("empty_reference", ["", "   "])
def test_graph_spec_normalizes_empty_unary_relation_reference(empty_reference):
    data = _minimal_env_graph_data()
    data["relations"][0]["reference"] = empty_reference

    spec = ArenaEnvGraphSpec.from_dict(data)

    assert spec.relations[0].reference is None


def _minimal_env_graph_data():
    return {
        "env_name": "minimal_env_graph",
        "embodiment": {"id": "robot", "registry_name": "franka_ik"},
        "background": {"id": "background", "registry_name": "maple_table_robolab"},
        "objects": [{"id": "cube", "registry_name": "rubiks_cube_hot3d_robolab"}],
        "object_references": [{
            "id": "table",
            "parent_id": "background",
            "prim_path": "{ENV_REGEX_NS}/background/table",
            "object_type": "rigid",
        }],
        "relations": [{"kind": "is_anchor", "subject": "table"}],
        "task": {
            "composition": "atomic",
            "description": "pick up the cube",
            "subtasks": [{
                "kind": "PickAndPlaceTask",
                "params": {
                    "pick_up_object": "cube",
                    "destination_location": "cube",
                    "background_scene": "background",
                },
            }],
        },
    }


def test_graph_spec_accepts_missing_optional_fields():
    data = _minimal_env_graph_data()
    del data["object_references"]
    data["relations"] = [{"kind": "is_anchor", "subject": "background"}]
    data["task"]["subtasks"][0]["params"]["destination_location"] = "background"
    spec = ArenaEnvGraphSpec.from_dict(data)
    assert spec.object_references is None
    assert spec.object_sets is None
    assert spec.cli_override_specs is None


def test_graph_spec_omits_empty_optional_fields_from_dict():
    data = _minimal_env_graph_data()
    del data["object_references"]
    data["relations"] = [{"kind": "is_anchor", "subject": "background"}]
    data["task"]["subtasks"][0]["params"]["destination_location"] = "background"
    data["object_sets"] = []
    spec = ArenaEnvGraphSpec.from_dict(data)
    dumped = spec.to_dict()
    assert "object_references" not in dumped
    assert "object_sets" not in dumped
    assert "cli_override_specs" not in dumped
    assert spec.cli_override_specs is None


_REPLAY_SCRIPT = """
import sys

from isaaclab_arena.environment_spec.arena_env_graph_spec import ArenaEnvGraphSpec

spec = ArenaEnvGraphSpec.from_yaml(sys.argv[1])
print("USD_PATH=" + spec.objects[0].resolve_usd_path())
"""


def _run_in_a_fresh_process(
    script: str, args: list[str], extra_python_path: Path | None = None
) -> subprocess.CompletedProcess:
    """Run a Python script in a new process, where nothing has been registered by a search or a test.

    Args:
        script: Python source to run.
        args: Command-line arguments passed to the script.
        extra_python_path: Directory prepended to ``PYTHONPATH`` in the new process, or None.

    Returns:
        The finished process, with its output captured as text.
    """
    env = None
    if extra_python_path is not None:
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(extra_python_path), env.get("PYTHONPATH")]))
    return subprocess.run(
        [TestConstants.python_path, "-c", script, *args],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )


def _load_spec_in_a_fresh_process(path: Path, extra_python_path: Path | None = None) -> subprocess.CompletedProcess:
    """Load a written spec in a new process, where nothing has been registered by a search.

    Args:
        path: Graph spec YAML to load.
        extra_python_path: Directory prepended to ``PYTHONPATH`` in the new process, or None.

    Returns:
        The finished process, with its output captured as text.
    """
    return _run_in_a_fresh_process(_REPLAY_SCRIPT, [str(path)], extra_python_path)


def test_a_searched_simready_object_loads_in_a_fresh_process(tmp_path):
    usd_path = "s3://bucket/replay_kettle.usd"
    data = _minimal_env_graph_data()
    # How the agent writes a searched asset: the generic SimReady entry, which every process has,
    # carrying the USD path the search found. The asset is never opened to resolve it, so a path
    # that is only reachable from the runner still loads here.
    data["objects"] = [{"id": "cube", "registry_name": "simready_usd_object", "params": {"usd_path": usd_path}}]
    path = tmp_path / "generated_env_graph.yaml"
    ArenaEnvGraphSpec.from_dict(data).write_yaml(path)

    result = _load_spec_in_a_fresh_process(path)

    assert result.returncode == 0, f"loading the generated spec failed:\n{result.stderr}"
    assert f"USD_PATH={usd_path}" in result.stdout


def test_the_generic_simready_asset_is_rejected_as_an_object_set_member():
    data = _minimal_env_graph_data()
    data["object_sets"] = [{"id": "kettles", "members": ["simready_usd_object"]}]

    # It is rigid, so it passes the member type check; what it cannot do is arrive with a usd_path.
    with pytest.raises(ValidationError, match="cannot be an object set member"):
        ArenaEnvGraphSpec.from_dict(data)


def test_a_spec_naming_a_searched_simready_asset_by_its_search_name_is_rejected(tmp_path):
    data = _minimal_env_graph_data()
    data["objects"] = [{"id": "cube", "registry_name": "simready_replay_teapot", "params": {}}]
    path = tmp_path / "unregistered_env_graph.yaml"
    # A search name only exists in the process that searched, which is what every spec generated
    # before the agent started inlining the USD path looks like.
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    result = _load_spec_in_a_fresh_process(path)

    assert result.returncode != 0
    assert "Unknown asset registry_name 'simready_replay_teapot'" in result.stderr


_EXTERNAL_ASSETS_MODULE = """
from isaaclab_arena.assets.object_library import LibraryObject
from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.assets.register import register_asset
from isaaclab_arena.embodiments.franka.franka import FrankaIKEmbodiment


@register_asset
class ExternalTestFranka(FrankaIKEmbodiment):
    registry_name = "external_test_franka"


@register_asset
class ExternalTestCube(LibraryObject):
    registry_name = "external_test_cube"
    tags = ["object", "graspable"]
    usd_path = "external_test_cube.usd"
    object_type = ObjectType.RIGID
"""

# The same assets, registered by a function instead of on import.
_EXTERNAL_ASSETS_FUNCTION_MODULE = """
def register_assets():
    from isaaclab_arena.assets.object_library import LibraryObject
    from isaaclab_arena.assets.object_type import ObjectType
    from isaaclab_arena.assets.register import register_asset
    from isaaclab_arena.embodiments.franka.franka import FrankaIKEmbodiment

    @register_asset
    class ExternalTestFranka(FrankaIKEmbodiment):
        registry_name = "external_test_franka"

    @register_asset
    class ExternalTestCube(LibraryObject):
        registry_name = "external_test_cube"
        tags = ["object", "graspable"]
        usd_path = "external_test_cube.usd"
        object_type = ObjectType.RIGID
"""


def _install_plugin_package(tmp_path: Path, module_source: str, entry_point_value: str) -> None:
    """Write a module and the installed-package metadata that declares it as an Arena plugin.

    The package counts as installed in a process that has ``tmp_path`` on ``PYTHONPATH``.

    Args:
        tmp_path: Directory that receives the module and its ``.dist-info`` metadata.
        module_source: Source of the ``external_test_assets`` module.
        entry_point_value: The ``isaaclab_arena.plugins`` entry point, a module or ``module:function``.
    """
    (tmp_path / "external_test_assets.py").write_text(module_source, encoding="utf-8")
    dist_info = tmp_path / "external_test_assets-0.1.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: external-test-assets\nVersion: 0.1\n", encoding="utf-8"
    )
    (dist_info / "entry_points.txt").write_text(
        f"[isaaclab_arena.plugins]\nexternal_test_assets = {entry_point_value}\n", encoding="utf-8"
    )


def _write_spec_naming_external_assets(tmp_path: Path) -> Path:
    """Write a spec that names the robot and the object the external test plugin registers.

    Args:
        tmp_path: Directory that receives the spec.

    Returns:
        Path of the written spec YAML.
    """
    data = _minimal_env_graph_data()
    data["embodiment"]["registry_name"] = "external_test_franka"
    data["objects"][0]["registry_name"] = "external_test_cube"
    path = tmp_path / "external_assets_env_graph.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "module_source, entry_point_value",
    [
        (_EXTERNAL_ASSETS_MODULE, "external_test_assets"),
        (_EXTERNAL_ASSETS_FUNCTION_MODULE, "external_test_assets:register_assets"),
    ],
    ids=["module", "function"],
)
def test_a_spec_names_assets_that_an_installed_plugin_registers(tmp_path, module_source, entry_point_value):
    _install_plugin_package(tmp_path, module_source, entry_point_value)
    path = _write_spec_naming_external_assets(tmp_path)

    result = _load_spec_in_a_fresh_process(path, extra_python_path=tmp_path)

    assert result.returncode == 0, f"loading the spec failed:\n{result.stderr}"
    assert "USD_PATH=external_test_cube.usd" in result.stdout


def test_a_plugin_that_fails_to_load_is_named_in_the_error(tmp_path):
    _install_plugin_package(tmp_path, 'raise RuntimeError("broken test plugin")\n', "external_test_assets")
    path = _write_spec_naming_external_assets(tmp_path)

    result = _load_spec_in_a_fresh_process(path, extra_python_path=tmp_path)

    assert result.returncode != 0
    assert "broken test plugin" in result.stderr
    assert "Raised while loading Arena plugin 'external_test_assets = external_test_assets'" in result.stderr


_ENVIRONMENT_REGISTRATION_SCRIPT = """
from isaaclab_arena.assets.registries import AssetRegistry
from isaaclab_arena_environments.cli import ensure_environments_registered

ensure_environments_registered()
print("PLUGIN_REGISTERED=" + str(AssetRegistry().is_registered("external_test_franka", ensure_loaded=False)))
"""


def test_environment_registration_loads_installed_plugins(tmp_path):
    _install_plugin_package(tmp_path, _EXTERNAL_ASSETS_MODULE, "external_test_assets")

    result = _run_in_a_fresh_process(_ENVIRONMENT_REGISTRATION_SCRIPT, [], extra_python_path=tmp_path)

    assert result.returncode == 0, f"registering environments failed:\n{result.stderr}"
    assert "PLUGIN_REGISTERED=True" in result.stdout


@pytest.mark.parametrize("unknown_name_field", ["embodiment", "task", "relation"])
def test_from_dict_points_an_unknown_name_to_arena_plugins(unknown_name_field):
    data = _minimal_env_graph_data()
    if unknown_name_field == "embodiment":
        data["embodiment"]["registry_name"] = "not_a_registered_robot"
    elif unknown_name_field == "task":
        data["task"]["subtasks"][0]["kind"] = "NotARegisteredTask"
    else:
        data["relations"][0]["kind"] = "not_a_registered_relation"

    with pytest.raises(ValidationError) as from_dict_error:
        ArenaEnvGraphSpec.from_dict(data)
    with pytest.raises(ValidationError) as model_validate_error:
        ArenaEnvGraphSpec.model_validate(data)

    assert any("isaaclab_arena.plugins entry point" in note for note in from_dict_error.value.__notes__)
    # Generated specs are validated with model_validate, and a model cannot act on the note.
    assert not getattr(model_validate_error.value, "__notes__", [])


def test_from_dict_gives_no_plugin_hint_for_other_errors():
    data = _minimal_env_graph_data()
    data["relations"][0]["subject"] = "not_a_node"

    with pytest.raises(ValidationError) as exc_info:
        ArenaEnvGraphSpec.from_dict(data)

    assert not getattr(exc_info.value, "__notes__", [])


def test_graph_spec_leaves_shipped_envs_out_of_the_debug_view():
    """The debug view spawns a window on every build, so no env under version control may ask for it."""
    asking_for_the_view = [
        yaml_path
        for yaml_path in Path(isaaclab_arena_environments.__file__).parent.rglob("*.yaml")
        if "debug_visualize: true" in yaml_path.read_text()
    ]

    assert not asking_for_the_view, f"debug_visualize must stay off in shipped envs: {asking_for_the_view}"
