# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Read the values of an Arena Experiment from its YAML file and overrides, and merge shared values into each Run.

The values are plain dicts and lists with interpolations unresolved. Reading them needs no Isaac Sim and no registries.
"""

from __future__ import annotations

import datetime
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from isaaclab_arena.variations.variations_hydra import overrides_from_dict
from isaaclab_arena.video.video_recording import RUN_DIR_TIMESTAMP_FORMAT

if TYPE_CHECKING:
    from hydra.core.override_parser.types import Override
    from omegaconf import DictConfig

DEFAULT_EXPERIMENT_NAME_FORMAT = f"{RUN_DIR_TIMESTAMP_FORMAT}_experiment"
"""strftime format of the Experiment name when neither a file nor an override sets one, for example
``2026-11-27_14-42-54_experiment``. The timestamp keeps the KPI records of separate runs apart."""

RUN_FIELDS_REPLACING_SHARED = frozenset({"rollout_limit"})
"""Run fields that replace the shared value as a whole when a Run declares them, instead of merging into it.
A rollout limit is one choice among exclusive fields, so merging two limits of different kinds would combine both."""

RUN_SECTIONS_SELECTED_BY_TYPE = ("environment", "policy")
"""Run sections whose ``type`` selects a typed config. A Run only inherits the shared section of the same type."""

_EXPERIMENT_FIELDS = frozenset({"name", "kpi_exporters", "runs", "shared"})
"""Top-level fields of an Experiment YAML file."""


def read_experiment_values(
    yaml_path: str | Path | None,
    overrides: list[str] | None = None,
) -> dict[str, Any]:
    """Read the Experiment values from a YAML file and overrides, and merge the ``shared`` values into each Run.

    With a file, overrides edit its values as written, like an edit of the file, but cannot add Runs. To switch the
    ``type`` of an ``environment`` or ``policy`` section that writes fields of the old type, assign the whole
    section, for example ``runs.<name>.policy={type:replay,replay_file_path:demo.hdf5}``. Without a file, the
    overrides start from an empty Experiment. The result is validated, every Run selects an environment type and a
    policy type, and it has a ``name``: the declared one, else the file stem, else the current time in
    ``DEFAULT_EXPERIMENT_NAME_FORMAT``.

    Args:
        yaml_path: Path to the Arena Experiment YAML file, or None to start from an empty Experiment.
        overrides: Override strings in Hydra syntax, rooted at the Experiment.

    Returns:
        The Experiment values: ``name``, ``kpi_exporters`` when set, and ``runs`` with the ``shared`` values merged
        into each Run. Interpolations stay unresolved.
    """
    has_experiment_file = yaml_path is not None
    experiment_source = str(yaml_path) if has_experiment_file else "command line"
    file_values = _read_experiment_file(yaml_path) if has_experiment_file else {}
    experiment_values = _apply_overrides(file_values, overrides or [], experiment_source)
    _assert_top_level_fields(experiment_values)
    _assert_experiment_defines_runs(experiment_values, yaml_path)
    if has_experiment_file:
        _assert_overrides_add_no_runs(file_values, experiment_values)
    experiment_values["name"] = _experiment_name(experiment_values, yaml_path)
    shared_values = experiment_values.pop("shared", {})
    experiment_values["runs"] = _merge_shared_into_runs(
        shared_values, experiment_values["runs"], experiment_source, has_experiment_file=has_experiment_file
    )
    return experiment_values


def _read_experiment_file(yaml_path: str | Path) -> dict[str, Any]:
    """Return the values of an Experiment YAML file, with interpolations unresolved."""
    path = Path(yaml_path)
    assert path.suffix.lower() in {".yaml", ".yml"}, (
        f"Experiment config must be a YAML file (.yaml or .yml), got '{path}'. "
        "JSON Experiment configs are no longer supported; write their jobs as Runs in a YAML Experiment."
    )
    assert path.is_file(), f"Experiment config does not exist: '{path}'"
    try:
        file_config = OmegaConf.load(path)
    except OmegaConfBaseException as exc:
        raise ValueError(f"Could not load Experiment YAML '{path}': {exc}") from exc
    assert OmegaConf.is_dict(file_config), "Experiment config must be a mapping"
    return OmegaConf.to_container(file_config, resolve=False)


def _apply_overrides(file_values: dict[str, Any], overrides: list[str], experiment_source: str) -> dict[str, Any]:
    """Return new Experiment values with the overrides applied to the file values, as if editing the YAML file.

    ``path=value``, ``+path=value`` and ``++path=value`` all set the value at ``path`` and create missing keys.
    ``~path`` deletes the key. A mapping value replaces the old mapping. Later overrides win. Interpolations such as
    ``${environment_builder.num_envs}`` are kept as strings.

    Args:
        file_values: Experiment values read from the YAML file, or empty without a file. They are not modified.
        overrides: Override strings in Hydra syntax.
        experiment_source: The Experiment file path, or "command line" without a file, as named in error messages.

    Returns:
        New Experiment values with the overrides applied.
    """
    try:
        config = OmegaConf.create(file_values)
        for override in OverridesParser.create().parse_overrides(overrides):
            _assert_override_is_supported(override)
            if override.is_delete():
                _delete_key(config, override.key_or_group)
            else:
                OmegaConf.update(config, override.key_or_group, override.value(), merge=False)
        return OmegaConf.to_container(config, resolve=False)
    except (OmegaConfBaseException, TypeError, ValueError) as exc:
        raise ValueError(f"Could not apply overrides to Arena Experiment '{experiment_source}': {exc}") from exc


def _assert_override_is_supported(override: Override) -> None:
    """Check that an override only sets a value or deletes a key.

    A comma-separated value such as ``path=1,2`` is rejected, because Hydra reads it as a sweep, and so are a package
    (``path@package=value``), ``extend_list(...)`` and a value after ``~path``, which have no meaning here.
    """
    key_path = override.key_or_group
    assert (
        not override.is_sweep_override()
    ), f"Ambiguous value for '{key_path}'. Use {key_path}=[value1,value2] for a list, or quote the value."
    assert override.package is None, (
        f"Override '{override.input_line}' names a package with @, which Experiment overrides do not support. "
        f"Remove '@{override.package}' from the override."
    )
    assert not override.is_list_extend(), (
        f"Override '{override.input_line}' uses extend_list, which Experiment overrides do not support. "
        f"Assign the whole list: {key_path}=[...]"
    )
    if override.is_delete():
        # Hydra's ~path=value deletes the key only when it holds that value; Experiment overrides do not support it.
        assert (
            override.value_type is None
        ), f"Override '{override.input_line}' deletes a key, so it cannot take a value. Use ~{key_path}"


def _delete_key(config: DictConfig, key_path: str) -> None:
    """Delete the key at the dotted ``key_path``, asserting that it exists."""
    parent_path, _, key = key_path.rpartition(".")
    parent = OmegaConf.select(config, parent_path) if parent_path else config
    missing_key_message = f"Cannot delete '{key_path}': the key does not exist."
    assert OmegaConf.is_dict(parent), missing_key_message
    existing_keys = ", ".join(sorted(str(existing_key) for existing_key in parent)) or "(none)"
    parent_description = f"'{parent_path}'" if parent_path else "the Experiment"
    assert key in parent, f"{missing_key_message} Keys under {parent_description}: {existing_keys}"
    del parent[key]


def _assert_top_level_fields(experiment_values: dict[str, Any]) -> None:
    """Check that the top-level fields are known, ``shared`` is a mapping and ``kpi_exporters`` is a list."""
    unknown_fields = sorted(set(experiment_values) - _EXPERIMENT_FIELDS)
    assert not unknown_fields, f"Unknown Experiment fields: {', '.join(unknown_fields)}"
    assert isinstance(experiment_values.get("shared", {}), dict), "Experiment 'shared' must be a mapping"
    kpi_exporters = experiment_values.get("kpi_exporters", [])
    assert isinstance(kpi_exporters, list), f"Experiment 'kpi_exporters' must be a list of names, got {kpi_exporters!r}"


def _assert_experiment_defines_runs(experiment_values: dict[str, Any], yaml_path: str | Path | None) -> None:
    """Check that ``runs`` is a mapping with at least one Run.

    Without an Experiment file, the error for no Runs shows an override that defines one.
    """
    runs = experiment_values.get("runs")
    if yaml_path is None:
        assert runs, (
            "Without an Experiment file, the overrides must define at least one Run, for example "
            "runs.<name>.environment.type=<type>"
        )
    else:
        assert runs, f"The Experiment must define at least one Run under 'runs' in '{yaml_path}'"
    assert isinstance(runs, dict), "Experiment 'runs' must be a mapping from Run names to Run configurations"


def _assert_overrides_add_no_runs(file_values: dict[str, Any], experiment_values: dict[str, Any]) -> None:
    """Check that every Run left after the overrides is declared in the Experiment file."""
    file_runs = file_values.get("runs")
    declared_run_names = set(file_runs) if isinstance(file_runs, dict) else set()
    undeclared_run_names = sorted(set(experiment_values["runs"]) - declared_run_names)
    assert not undeclared_run_names, (
        f"Runs not declared in the Experiment file: {', '.join(undeclared_run_names)}. "
        f"Overrides can only change the declared Runs: {', '.join(sorted(declared_run_names)) or '(none)'}"
    )


def _experiment_name(experiment_values: dict[str, Any], yaml_path: str | Path | None) -> str:
    """Return the declared Experiment name, else the file stem, else a name in ``DEFAULT_EXPERIMENT_NAME_FORMAT``."""
    if "name" in experiment_values:
        experiment_name = experiment_values["name"]
        # YAML and Hydra read a name such as 2026 as a number. bool is an int subclass, but true is not a name.
        if isinstance(experiment_name, (int, float)) and not isinstance(experiment_name, bool):
            experiment_name = str(experiment_name)
        assert isinstance(experiment_name, str), f"Experiment 'name' must be a string, got {experiment_name!r}"
        return experiment_name
    if yaml_path is not None:
        return Path(yaml_path).stem
    return datetime.datetime.now().strftime(DEFAULT_EXPERIMENT_NAME_FORMAT)


def _merge_shared_into_runs(
    shared_values: dict[str, Any],
    run_values_by_name: dict[str, Any],
    experiment_source: str,
    *,
    has_experiment_file: bool,
) -> dict[str, dict[str, Any]]:
    """Return each Run's values merged over the shared values that the Run inherits, and check each merged Run.

    Each Run must be a mapping under a valid Run name. After the merge, a Run must not define ``name``, must set each
    variation path once and must select an environment type and a policy type, which it may inherit from ``shared``.

    Args:
        shared_values: Values under ``shared``.
        run_values_by_name: Values under ``runs``, keyed by Run name.
        experiment_source: The Experiment file path, or "command line" without a file, as named in error messages.
        has_experiment_file: Whether the Experiment comes from a file, which changes the hint for a missing type.

    Returns:
        Run names mapped to their merged values, in declaration order. Interpolations stay unresolved.
    """
    merged_run_values_by_name: dict[str, dict[str, Any]] = {}
    for run_name, run_values in run_values_by_name.items():
        _assert_run_name(run_name)
        assert isinstance(run_values, dict), f"Run '{run_name}' must be a mapping"
        merged_run_values = _merge_shared_into_run(shared_values, run_name, run_values, experiment_source)
        assert (
            "name" not in merged_run_values
        ), f"Run '{run_name}' must not define 'name'; its mapping key is the Run name"
        _assert_run_sets_each_variation_path_once(run_name, merged_run_values)
        _assert_run_selects_types(run_name, merged_run_values, has_experiment_file=has_experiment_file)
        merged_run_values_by_name[run_name] = merged_run_values
    return merged_run_values_by_name


def _assert_run_name(run_name: Any) -> None:
    """Check that a Run name starts with a letter or underscore and has only letters, digits, ``_`` and ``-``."""
    assert isinstance(run_name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", run_name), (
        f"Experiment Run name '{run_name}' must start with a letter or underscore and contain only letters, "
        "numbers, underscores, or hyphens"
    )


def _merge_shared_into_run(
    shared_values: dict[str, Any], run_name: str, run_values: dict[str, Any], experiment_source: str
) -> dict[str, Any]:
    """Return a Run's values merged over the shared values it inherits, with interpolations unresolved."""
    inherited_shared_values = _shared_values_inherited_by_run(shared_values, run_values)
    try:
        merged_config = OmegaConf.merge(inherited_shared_values, run_values)
    except (OmegaConfBaseException, TypeError, ValueError) as exc:
        raise ValueError(
            f"Could not merge shared values into Run '{run_name}' of Arena Experiment '{experiment_source}': {exc}"
        ) from exc
    return OmegaConf.to_container(merged_config, resolve=False)


def _shared_values_inherited_by_run(shared_values: dict[str, Any], run_values: dict[str, Any]) -> dict[str, Any]:
    """Return the shared values that a Run inherits.

    A Run does not inherit a shared field in ``RUN_FIELDS_REPLACING_SHARED`` that the Run declares itself, nor a shared
    ``environment`` or ``policy`` section whose ``type`` differs from the Run's, because the fields of that shared
    section belong to another type.
    """
    fields_not_inherited = set(RUN_FIELDS_REPLACING_SHARED & run_values.keys())
    for section_name in RUN_SECTIONS_SELECTED_BY_TYPE:
        shared_section = shared_values.get(section_name)
        run_section = run_values.get(section_name)
        if not isinstance(shared_section, dict) or not isinstance(run_section, dict):
            continue
        shared_type = shared_section.get("type")
        run_type = run_section.get("type")
        if shared_type is not None and run_type is not None and shared_type != run_type:
            fields_not_inherited.add(section_name)
    return {key: value for key, value in shared_values.items() if key not in fields_not_inherited}


def _assert_run_sets_each_variation_path_once(run_name: str, run_values: dict[str, Any]) -> None:
    """Check that a Run's merged ``variations`` give each variation path one value."""
    variations = run_values.get("variations", {})
    assert isinstance(variations, dict), f"Run '{run_name}': 'variations' must be a mapping"
    # The environment build turns the variations into one Hydra override per path, where the last one silently wins.
    variation_paths = set()
    for variation_override in overrides_from_dict(variations):
        variation_path = variation_override.partition("=")[0]
        assert variation_path not in variation_paths, (
            f"Run '{run_name}': variation '{variation_path}' is written both as a dotted key and nested. Write it one"
            " way; an override can only change an entry that the file writes nested."
        )
        variation_paths.add(variation_path)


def _assert_run_selects_types(run_name: str, run_values: dict[str, Any], *, has_experiment_file: bool) -> None:
    """Check that a Run's merged values select an environment type and a policy type.

    Without an Experiment file, the error for a missing type adds that the overrides start from an empty Experiment.
    """
    for section_name in RUN_SECTIONS_SELECTED_BY_TYPE:
        section_values = run_values.get(section_name, {})
        assert isinstance(section_values, dict), f"Run '{run_name}': '{section_name}' must be a mapping"
        section_type = section_values.get("type")
        missing_type_message = (
            f"Run '{run_name}': missing '{section_name}.type'. "
            f"Set it, for example with runs.{run_name}.{section_name}.type=<type>"
        )
        if not has_experiment_file:
            missing_type_message += (
                ". Without an Experiment file, the overrides start from an empty Experiment. To change a Run of"
                " an Experiment file, pass the file."
            )
        assert section_type, missing_type_message
        assert isinstance(
            section_type, str
        ), f"Run '{run_name}': '{section_name}.type' must be a string, got {section_type!r}"
