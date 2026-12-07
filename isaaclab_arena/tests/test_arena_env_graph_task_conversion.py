# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for graph-task -> live-task conversion."""

from __future__ import annotations

from typing import Any

import pytest

from isaaclab_arena.affordances.affordance_base import AffordanceBase
from isaaclab_arena.assets.asset import Asset
from isaaclab_arena.environment_spec import arena_env_graph_task_conversion_utils as conversion


# An affordance is only ever mixed into an Asset; Placeable stands in for that contract.
class Placeable(AffordanceBase):
    pass


class _Task:
    """Task signature covering every annotation shape the resolver distinguishes."""

    def __init__(
        self,
        pick_up_object: Asset,  # scalar node ref
        targets: list[Asset],  # collection node ref
        placeable: Placeable,  # affordance node ref (matched via AffordanceBase)
        optional_object: Asset | None,  # optional node ref (matched via non-None branch)
        minimum_height: float,  # plain scalar — passes through
        robot_name: str,  # plain string (NOT a node id) — passes through
    ):
        pass


# --------------------------- find_node_ref_params_in_signature ---------------------------


def test_find_node_ref_params_classifies_each_shape():
    """Scalar/affordance/optional refs -> False, list ref -> True, plain params omitted."""
    result = conversion.find_node_ref_params_in_signature(_Task)
    assert result == {
        "pick_up_object": False,
        "targets": True,
        "placeable": False,
        "optional_object": False,
    }
    # Plain params are absent — membership is the "is this a node ref?" test the resolver uses.
    assert "minimum_height" not in result
    assert "robot_name" not in result


def test_find_node_ref_params_ignores_self_and_return():
    """The implicit ``self`` slot and a ``-> T`` return annotation are never kwargs."""

    class T:
        def __init__(self, obj: Asset) -> None:
            pass

    assert conversion.find_node_ref_params_in_signature(T) == {"obj": False}


def test_find_node_ref_params_rejects_unsupported_collection_shapes():
    """tuple[Asset, ...], bare list, and nested list[list[Asset]] are not node refs."""

    class T:
        def __init__(self, tup: tuple[Asset, ...], bare: list, nested: list[list[Asset]]):
            pass

    assert conversion.find_node_ref_params_in_signature(T) == {}


def test_find_node_ref_params_empty_when_no_refs():
    """A signature of only plain params yields an empty map."""

    class T:
        def __init__(self, height: float, name: str, count: int):
            pass

    assert conversion.find_node_ref_params_in_signature(T) == {}


# --------------------------------- _classify_node_ref ------------------------------------


@pytest.mark.parametrize(
    "annotation, expected",
    [
        (Asset, False),
        (Placeable, False),
        (Asset | None, False),
        (list[Asset], True),
        (list[Placeable] | None, True),
        (list, None),
        (list[list[Asset]], None),
        (tuple[Asset, ...], None),
        (float, None),
        (str, None),
        (None, None),
    ],
)
def test_classify_node_ref(annotation, expected):
    """False = scalar ref, True = list ref, None = not a node ref."""
    assert conversion._classify_node_ref(annotation) is expected


# ----------------------------- _resolve_node_refs_in_task_args ---------------------------


def test_resolve_swaps_refs_and_forwards_plain_values():
    """Node-id strings become live assets; floats/strings pass through untouched."""
    cube, ball, mug = object(), object(), object()
    assets_by_node_id = {"cube": cube, "ball": ball, "mug": mug}
    raw_task_args = {
        "pick_up_object": "cube",
        "targets": ["cube", "ball"],
        "placeable": "mug",
        "optional_object": "ball",
        "minimum_height": 0.1,
        "robot_name": "franka",
    }

    resolved = conversion._resolve_node_refs_in_task_args(_Task, raw_task_args, assets_by_node_id)

    assert resolved["pick_up_object"] is cube
    assert resolved["targets"] == [cube, ball]
    assert resolved["placeable"] is mug
    assert resolved["optional_object"] is ball
    assert resolved["minimum_height"] == 0.1  # forwarded unchanged
    assert resolved["robot_name"] == "franka"  # a plain string, NOT looked up as a node id


def test_resolve_omits_node_ref_params_the_spec_did_not_supply():
    """Only supplied args appear; a node-ref param absent from the spec is not invented."""
    resolved = conversion._resolve_node_refs_in_task_args(_Task, {"minimum_height": 0.5}, {"cube": object()})
    assert resolved == {"minimum_height": 0.5}


def test_resolve_raises_on_unknown_node_id():
    """An unresolvable node id raises AssertionError naming the task and param."""
    with pytest.raises(AssertionError, match=r"_Task\.pick_up_object: unknown node id 'missing'"):
        conversion._resolve_node_refs_in_task_args(_Task, {"pick_up_object": "missing"}, {"cube": object()})


def test_resolve_raises_on_unknown_node_id_inside_collection():
    """A bad element inside a list[Asset] arg is caught too."""
    with pytest.raises(AssertionError, match=r"_Task\.targets: unknown node id 'nope'"):
        conversion._resolve_node_refs_in_task_args(_Task, {"targets": ["cube", "nope"]}, {"cube": object()})


def test_resolve_raises_on_non_string_node_id():
    """A non-string where a node id is expected is rejected (catches malformed specs)."""
    with pytest.raises(AssertionError, match="unknown node id"):
        conversion._resolve_node_refs_in_task_args(_Task, {"pick_up_object": 123}, {"cube": object()})


# --------------------------------- build_task_from_spec ----------------------------------


def test_build_task_from_spec_atomic_returns_single_task(monkeypatch):
    built: list[Any] = []

    class FakeTask:
        def __init__(self, **kwargs):
            built.append(kwargs)

    registry = type("R", (), {"get_task_by_name": lambda self, _name: FakeTask})()
    monkeypatch.setattr(conversion, "TaskRegistry", lambda: registry)

    from isaaclab_arena.environment_spec.arena_env_graph_types import CompositeTaskSpec, TaskCompositionType, TaskSpec

    spec = CompositeTaskSpec(
        composition=TaskCompositionType.ATOMIC,
        description="pick up the cube",
        subtasks=[
            TaskSpec(
                kind="PickAndPlaceTask",
                params={},
            )
        ],
    )
    result = conversion.build_task_from_spec(spec, {})
    assert isinstance(result, FakeTask)
    assert built == [{"task_description": "pick up the cube"}]


@pytest.mark.parametrize(
    "composition, subtasks_are_sequential, params",
    [
        ("sequential", True, {}),
        ("parallel", False, {}),
        ("parallel", False, {"minimum_successful_subtasks": 1}),
        ("parallel", False, {"minimum_successful_subtasks": 2}),
        ("sequential", True, {"episode_length_s": 120, "desired_subtask_success_state": [True, False]}),
        ("parallel", False, {"future_option": {"enabled": True}}),
    ],
)
def test_build_task_from_spec_composes_multiple_tasks(monkeypatch, composition, subtasks_are_sequential, params):
    captured: dict[str, Any] = {}

    class FakeCompositeTask:
        def __init__(self, subtasks, task_description=None, subtasks_are_sequential=False, **params):
            captured["subtasks"] = subtasks
            captured["task_description"] = task_description
            captured["subtasks_are_sequential"] = subtasks_are_sequential
            captured["params"] = params

    monkeypatch.setattr(
        conversion,
        "_build_atomic_task_from_spec",
        lambda task_spec, _assets, task_description=None: task_spec.kind,
    )
    monkeypatch.setattr(
        "isaaclab_arena.tasks.composite_task_base.CompositeTaskBase",
        FakeCompositeTask,
    )

    from isaaclab_arena.environment_spec.arena_env_graph_types import CompositeTaskSpec, TaskCompositionType, TaskSpec

    spec = CompositeTaskSpec(
        composition=TaskCompositionType(composition),
        description="place two objects",
        params=params,
        subtasks=[
            TaskSpec(kind="PickAndPlaceTask", params={}),
            TaskSpec(kind="PickAndPlaceTask", params={}),
        ],
    )
    result = conversion.build_task_from_spec(spec, {})
    assert isinstance(result, FakeCompositeTask)
    assert captured["subtasks"] == ["PickAndPlaceTask", "PickAndPlaceTask"]
    assert captured["task_description"] == "place two objects"
    assert captured["subtasks_are_sequential"] is subtasks_are_sequential
    assert captured["params"] == params


@pytest.mark.parametrize(
    "composition, threshold",
    [
        ("parallel", 0),
        ("parallel", -1),
        ("parallel", 3),
        ("parallel", True),
        ("parallel", 1.5),
        ("sequential", 1),
    ],
)
def test_build_task_rejects_invalid_composite_success_threshold(monkeypatch, composition, threshold):
    from isaaclab_arena.environment_spec.arena_env_graph_types import CompositeTaskSpec, TaskSpec

    monkeypatch.setattr(conversion, "_build_atomic_task_from_spec", lambda *_args: object())
    spec = CompositeTaskSpec(
        composition=composition,
        description="invalid threshold",
        subtasks=[TaskSpec.model_construct(kind="NoTask", params={}) for _ in range(2)],
        params={"episode_length_s": 90, "minimum_successful_subtasks": threshold},
    )
    with pytest.raises(AssertionError):
        conversion.build_task_from_spec(spec, {})


def test_build_task_passes_composite_options_to_runtime(monkeypatch):
    from isaaclab_arena.environment_spec.arena_env_graph_types import CompositeTaskSpec, TaskSpec

    monkeypatch.setattr(conversion, "_build_atomic_task_from_spec", lambda *_args: object())
    spec = CompositeTaskSpec(
        composition="parallel",
        description="place either object",
        subtasks=[TaskSpec.model_construct(kind="NoTask", params={}) for _ in range(2)],
        params={
            "episode_length_s": 120,
            "minimum_successful_subtasks": 1,
            "desired_subtask_success_state": [True, None],
        },
    )
    task = conversion.build_task_from_spec(spec, {})
    assert task.episode_length_s == 120
    assert task.minimum_successful_subtasks == 1
    assert task.desired_subtask_success_state == [True, None]


def test_build_task_rejects_unknown_composite_option(monkeypatch):
    from isaaclab_arena.environment_spec.arena_env_graph_types import CompositeTaskSpec, TaskSpec

    monkeypatch.setattr(conversion, "_build_atomic_task_from_spec", lambda *_args: object())
    spec = CompositeTaskSpec(
        composition="parallel",
        description="place either object",
        subtasks=[TaskSpec.model_construct(kind="NoTask", params={}) for _ in range(2)],
        params={"minimum_successful_subtask": 1},
    )
    with pytest.raises(TypeError, match="minimum_successful_subtask"):
        conversion.build_task_from_spec(spec, {})


@pytest.mark.parametrize("param", ["subtasks", "task_description", "subtasks_are_sequential"])
def test_graph_rejects_overriding_structural_fields_in_params(param):
    from pydantic import ValidationError

    from isaaclab_arena.environment_spec.arena_env_graph_types import CompositeTaskSpec, TaskSpec

    with pytest.raises(ValidationError, match="root subtasks, description, and composition"):
        CompositeTaskSpec(
            composition="parallel",
            description="place two objects",
            subtasks=[TaskSpec.model_construct(kind="NoTask", params={}) for _ in range(2)],
            params={param: None},
        )


def test_graph_rejects_root_params_for_atomic_task():
    from pydantic import ValidationError

    from isaaclab_arena.environment_spec.arena_env_graph_types import CompositeTaskSpec, TaskSpec

    with pytest.raises(ValidationError, match="Atomic task constructor arguments"):
        CompositeTaskSpec(
            composition="atomic",
            description="place one object",
            subtasks=[TaskSpec.model_construct(kind="NoTask", params={})],
            params={"episode_length_s": 120},
        )


def test_graph_rejects_composite_options_outside_params():
    """Old top-level options must fail rather than silently changing the success requirement."""
    from pydantic import ValidationError

    from isaaclab_arena.environment_spec.arena_env_graph_types import CompositeTaskSpec, TaskSpec

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        CompositeTaskSpec(
            composition="parallel",
            description="place either object",
            subtasks=[TaskSpec.model_construct(kind="NoTask", params={}) for _ in range(2)],
            minimum_successful_subtasks=1,
        )


def test_build_atomic_task_from_spec_params_task_description_takes_precedence(monkeypatch):
    """An explicit ``task_description`` in params overrides the spec ``description`` field."""
    captured: dict[str, Any] = {}

    class FakeTask:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    registry = type("R", (), {"get_task_by_name": lambda self, _name: FakeTask})()
    monkeypatch.setattr(conversion, "TaskRegistry", lambda: registry)

    from isaaclab_arena.environment_spec.arena_env_graph_types import TaskSpec

    spec = TaskSpec(
        kind="PickAndPlaceTask",
        params={"task_description": "from params"},
    )
    conversion._build_atomic_task_from_spec(spec, {}, task_description="from root")
    assert captured["task_description"] == "from params"
