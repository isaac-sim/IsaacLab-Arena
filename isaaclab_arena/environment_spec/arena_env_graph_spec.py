# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import yaml
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from isaaclab_arena.assets.registries import AssetRegistry, ensure_assets_registered
from isaaclab_arena.environment_spec.arena_env_graph_types import (
    AssetSpec,
    CliOverrideSpec,
    CompositeTaskSpec,
    ObjectReferenceSpec,
    ObjectSetSpec,
    SpatialRelationSpec,
    TaskSpec,
)
from isaaclab_arena.environment_spec.arena_env_graph_yaml_loader import load_env_graph_spec_dict
from isaaclab_arena.utils.physics_backend import PhysicsBackend

if TYPE_CHECKING:
    import argparse

    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment

_UNREGISTERED_NAME_ERRORS = ("Unknown asset registry_name", "Unknown task kind", "Unknown relation kind")
"""Error text of the checks that reject an asset, task, or relation name missing from its registry."""

_PYTHON_MODULES_HINT = "If a module in your own package registers a name above, list that module under python_modules."

_asset_names_registered_by_python_modules: set[str] = set()
"""Asset registry names that were first registered while a spec's ``python_modules`` were imported."""


def asset_names_registered_by_python_modules() -> frozenset[str]:
    """Return the asset registry names that importing a spec's ``python_modules`` registered in this process.

    A spec can name these assets only if it lists the same ``python_modules``; without them it fails to load
    in a new process.
    """
    return frozenset(_asset_names_registered_by_python_modules)


def _import_registering_modules(module_names: list[str]) -> None:
    """Import ``module_names`` after Arena's own assets, recording the asset names the imports register.

    Arena's assets register first, so a module that reuses a built-in registry name cannot claim it.

    Args:
        module_names: Absolute names of the modules to import.
    """
    ensure_assets_registered()
    asset_names_before = set(AssetRegistry().get_all_keys())
    for module_name in module_names:
        assert not module_name.startswith("."), f"python_modules entry '{module_name}' must be an absolute module name"
        try:
            importlib.import_module(module_name)
        except ImportError as exc:
            raise ValueError(f"python_modules entry '{module_name}' could not be imported: {exc}") from exc
    _asset_names_registered_by_python_modules.update(set(AssetRegistry().get_all_keys()) - asset_names_before)


def _rejects_an_unregistered_name(exc: ValidationError) -> bool:
    """Return whether ``exc`` includes a failed registry lookup of an asset, task, or relation name."""
    error_messages = "\n".join(error["msg"] for error in exc.errors())
    return any(error_text in error_messages for error_text in _UNREGISTERED_NAME_ERRORS)


class ArenaEnvGraphSpec(BaseModel):
    """Environment graph spec — the single source of truth for scene layout and tasks."""

    env_name: str = Field(min_length=1, description="Short snake_case label summarizing the scene and tasks.")
    tags: list[str] = Field(
        default_factory=list,
        description="Labels associated with this environment.",
    )
    python_modules: list[str] | None = Field(
        default=None,
        description=(
            "Python modules to import before the spec is validated, so that assets, tasks, and relations they"
            " register can be named in this spec."
        ),
    )
    embodiment: AssetSpec | None = Field(
        default=None, description="The robot that performs the tasks; omit for no robot."
    )
    background: AssetSpec = Field(description="The static scene the robot and objects sit in.")
    objects: list[AssetSpec] = Field(default_factory=list, description="Movable scene objects, including distractors.")
    object_sets: list[ObjectSetSpec] | None = Field(
        default=None,
        description=(
            "Optional sets of rigid objects distributed among parallel environments, one object per environment,"
            " sharing the same task."
        ),
    )
    object_references: list[ObjectReferenceSpec] | None = Field(
        default=None, description="Optional prims inside the background exposed as assets (e.g. a table surface)."
    )
    relations: list[SpatialRelationSpec] = Field(
        default_factory=list, description="Spatial layout relations across all assets."
    )
    task: CompositeTaskSpec = Field(description="Root task the robot performs to manipulate the objects.")
    # TODO(qianl, 2026-09-22): [env-spec-refactor] Add tags for fields excluded from agentic inference.
    placer_params: dict[str, Any] | None = Field(
        default=None,
        description="Validated nested overrides for ObjectPlacerParams and its data-only child configs.",
    )
    env_cfg_override: dict[str, Any] | None = Field(
        default=None,
        description="Optional validated Hydra override for the generated Isaac Lab environment configuration.",
    )
    default_physics_backend: PhysicsBackend | None = Field(
        default=None,
        description=(
            "Default PhysX or Newton backend when the runner omits ``--presets``. "
            "Maps to ``IsaacLabArenaEnvironment.default_physics_backend`` (PhysX when omitted)."
        ),
    )
    cli_override_specs: list[CliOverrideSpec] | None = Field(
        default=None, description="Optional authoring-time CLI flags that swap an asset's registry_name; usually empty."
    )

    @field_validator("python_modules", "object_sets", "object_references", "cli_override_specs", mode="before")
    @classmethod
    def _none_if_empty_list(cls, value: Any) -> Any:
        if value == []:
            return None
        return value

    @field_validator("placer_params")
    @classmethod
    def _validate_placer_params(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        """Dry-run placer-parameter construction to reject invalid serialized overrides."""
        if value is None:
            return None
        from isaaclab_arena.environment_spec.placer_params_cfg_override import build_placer_params_from_override

        build_placer_params_from_override(value)
        return value

    @model_validator(mode="before")
    @classmethod
    def _import_python_modules(cls, value: Any) -> Any:
        """Import the modules listed in ``python_modules`` so their registrations exist before names are checked.

        Args:
            value: Raw spec input.

        Returns:
            ``value``, unchanged.
        """
        if not isinstance(value, dict):
            return value
        module_names = value.get("python_modules") or []
        assert isinstance(module_names, list) and all(
            isinstance(module_name, str) for module_name in module_names
        ), f"python_modules must be a list of module names, got {module_names!r}"
        if module_names:
            _import_registering_modules(module_names)
        return value

    # TODO(qianl, 2026-09-22): [env-spec-refactor] Set extra="forbid" on ArenaEnvGraphSpec model and remove this.
    @model_validator(mode="before")
    @classmethod
    def _reject_legacy_placement_validators(cls, value: Any) -> Any:
        """Detects the removed yaml key before parsing graph spec."""
        if isinstance(value, dict) and "placement_validators" in value:
            raise ValueError("placement_validators was removed; put validator fields under placer_params")
        return value

    @model_validator(mode="after")
    def validate(self) -> Self:
        """Check unique asset ids, cross-references, task params, and CLI overrides."""
        known_ids = self._assert_asset_ids_unique()
        if self.object_references:
            valid_parent_ids = {self.background.id, *(obj.id for obj in self.objects)}
            self._assert_object_reference_parents(self.object_references, valid_parent_ids)
        self._assert_relation_references(self.relations, known_ids)
        self._assert_task_param_references(self.task.subtasks, known_ids)
        self._validate_cli_override_specs()
        return self

    def _assert_asset_ids_unique(self) -> set[str]:
        """Ensure every asset and object-reference id in this spec is unique, returning the id set."""
        seen: set[str] = set()
        duplicates: set[str] = set()
        asset_ids = [
            self.background.id,
            *(obj.id for obj in self.objects),
            *(object_set.id for object_set in (self.object_sets or [])),
            *(ref.id for ref in (self.object_references or [])),
        ]
        if self.embodiment is not None:
            asset_ids.append(self.embodiment.id)
        for asset_id in asset_ids:
            if asset_id in seen:
                duplicates.add(asset_id)
            seen.add(asset_id)
        assert not duplicates, f"Duplicate graph asset ids found: {sorted(duplicates)}"
        return seen

    @staticmethod
    def _assert_object_reference_parents(
        object_references: list[ObjectReferenceSpec], valid_parent_ids: set[str]
    ) -> None:
        """Ensure each reference parent is an asset or an earlier object reference."""
        for ref in object_references:
            assert ref.parent_id in valid_parent_ids, (
                f"Object reference '{ref.id}' references invalid parent '{ref.parent_id}'; "
                "parent must be the background, an object, or an earlier object reference"
            )
            valid_parent_ids.add(ref.id)

    @staticmethod
    def _assert_relation_references(relations: list[SpatialRelationSpec], known_ids: set[str]) -> None:
        """Ensure relation subject/reference endpoints name known asset ids."""
        for index, relation in enumerate(relations):
            assert relation.subject in known_ids, (
                f"Relation[{index}] kind '{relation.kind}' references unknown subject"
                f" '{relation.subject}'. Add it to 'objects' or 'object_references'."
            )
            if relation.reference is not None:
                assert relation.reference in known_ids, (
                    f"Relation[{index}] kind '{relation.kind}' references unknown reference"
                    f" '{relation.reference}'. Add it to 'objects' or 'object_references'."
                )

    @staticmethod
    def _assert_task_param_references(subtasks: list[TaskSpec], known_ids: set[str]) -> None:
        """Ensure string-valued task params reference known asset ids."""
        for task in subtasks:
            for param_name, param_value in task.params.items():
                if isinstance(param_value, str):
                    assert param_value in known_ids, (
                        f"Task '{task.kind}' param '{param_name}' references unknown node"
                        f" '{param_value}'. Add it to 'objects' or 'object_references'."
                    )

    def summary(self) -> str:
        """Return a one-line summary of object, task, and relation counts."""
        parts = [f"{len(self.objects)} objects"]
        if self.object_sets:
            parts.append(f"{len(self.object_sets)} object sets")
        parts.append(f"{len(self.task.subtasks)} atomic tasks ({self.task.composition})")
        parts.append(f"{len(self.relations)} relations")
        return " · ".join(parts)

    def _validate_cli_override_specs(self) -> None:
        """Check each CLI override uses a unique flag and points to a swappable asset."""
        cli_override_specs = self.cli_override_specs or []
        swappable_ids = {
            self.background.id,
            *(obj.id for obj in self.objects),
        }
        if self.embodiment is not None:
            swappable_ids.add(self.embodiment.id)
        seen_args: set[str] = set()
        for override in cli_override_specs:
            assert override.arg not in seen_args, f"Duplicate cli_override arg '--{override.arg}'"
            seen_args.add(override.arg)
            assert (
                override.target_node_id in swappable_ids
            ), f"CLI override '--{override.arg}' targets unknown or non-swappable asset '{override.target_node_id}'"

    def _asset_by_id(self, asset_id: str) -> AssetSpec:
        if self.embodiment is not None and self.embodiment.id == asset_id:
            return self.embodiment
        if self.background.id == asset_id:
            return self.background
        for obj in self.objects:
            if obj.id == asset_id:
                return obj
        raise KeyError(asset_id)

    @staticmethod
    def _load_yaml_dict(path: str | Path) -> dict[str, Any]:
        return load_env_graph_spec_dict(path)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        return cls.from_dict(cls._load_yaml_dict(path))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Validate an authored spec mapping, such as a parsed environment YAML.

        When validation rejects an unregistered asset, task, or relation name, the error carries a note
        pointing to ``python_modules``. Use ``model_validate`` for generated specs, which cannot set it.

        Args:
            data: Spec mapping to validate.

        Returns:
            The validated spec.
        """
        assert isinstance(data, dict), f"Env graph spec must be a dict, got {type(data).__name__}"
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            if _rejects_an_unregistered_name(exc):
                exc.add_note(_PYTHON_MODULES_HINT)
            raise

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the plain YAML mapping — the inverse of ``from_dict``."""
        return self.model_dump(mode="json", exclude_none=True)

    def write_yaml(self, path: str | Path) -> None:
        """Validate this spec and write it to ``path`` as YAML."""
        self.validate()
        with Path(path).open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @staticmethod
    def read_cli_override_specs(path: str | Path) -> list[CliOverrideSpec]:
        """Read just the ``cli_override_specs`` section of a graph YAML."""
        raw_specs = ArenaEnvGraphSpec._load_yaml_dict(path).get("cli_override_specs") or []
        return [CliOverrideSpec.model_validate(entry) for entry in raw_specs]

    def apply_cli_override_args(self, args_cli: argparse.Namespace) -> None:
        """Apply CLI override flags in place by swapping target assets' ``registry_name``."""
        # TODO(cvolk, 2026-07-06): [typed-config-migration] Replace Namespace-based graph overrides with a
        # typed graph-construction boundary in a dedicated environment-graph refactor.
        for override in self.cli_override_specs or []:
            new_name = getattr(args_cli, override.dest, None)
            if new_name is not None:
                self._asset_by_id(override.target_node_id).registry_name = new_name

    def to_arena_env(self, enable_cameras: bool = False) -> IsaacLabArenaEnvironment:
        """Convert this graph spec into an :class:`IsaacLabArenaEnvironment`.

        Args:
            enable_cameras: Forwarded to the embodiment so its cameras are spawned.
        """
        from isaaclab_arena.environment_spec.arena_env_graph_conversion_utils import build_arena_env_from_graph_spec

        return build_arena_env_from_graph_spec(self, enable_cameras=enable_cameras)
