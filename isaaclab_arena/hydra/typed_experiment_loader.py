# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build typed Arena Experiments through Hydra from the values of an Experiment."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hydra import compose, initialize
from hydra.core.config_store import ConfigStore
from hydra.core.global_hydra import GlobalHydra
from hydra.errors import HydraException
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

if TYPE_CHECKING:
    from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentCfg
    from isaaclab_arena.evaluation.arena_experiment import ArenaExperimentCfg
    from isaaclab_arena.evaluation.arena_run import ArenaRunCfg
    from isaaclab_arena.evaluation.legacy_graph_environment_cli import LegacyGraphEnvironmentCfg
    from isaaclab_arena.policy.policy_base import PolicyCfg


def _get_new_hydra_context_if_none_exists() -> AbstractContextManager[None]:
    """Initialize Hydra unless a caller already did.

    Arena builds typed configs both on its own and from callers that already use Hydra, whose state must stay intact.
    """
    if GlobalHydra.instance().is_initialized():
        return nullcontext()
    return initialize(version_base=None, config_path=None)


def build_typed_experiment(
    untyped_experiment: dict[str, Any],
    *,
    environment_cfg_types: dict[str, type[ArenaEnvironmentCfg]],
    policy_cfg_type_resolver: Callable[[str], type[PolicyCfg]],
) -> ArenaExperimentCfg:
    """Build an Arena Experiment Definition with typed named Runs from the untyped Experiment.

    Each Run's environment.type and policy.type select its typed configs. environment.type may also name a
    graph-spec YAML path.

    Args:
        untyped_experiment: The untyped Experiment from read_untyped_experiment, with ``shared`` merged into each Run.
        environment_cfg_types: Environment selector names mapped to typed configuration classes.
        policy_cfg_type_resolver: Function returning the PolicyCfg subclass for a policy.type value.

    Returns:
        The typed Experiment Definition, preserving Run declaration order.
    """
    from isaaclab_arena.evaluation.arena_experiment import ArenaExperimentCfg

    # An Experiment without kpi_exporters keeps the ArenaExperimentCfg default.
    kpi_exporters_kwargs = {}
    if "kpi_exporters" in untyped_experiment:
        kpi_exporters_kwargs["kpi_exporters"] = untyped_experiment["kpi_exporters"]
    config_store = ConfigStore.instance()
    # Reuse these internal names so repeated loads replace their process-global ConfigStore entries.
    hydra_config_namespace = "isaaclab_arena_typed_experiment_loader"

    arena_runs_by_name = {}
    with _get_new_hydra_context_if_none_exists():
        for index, (run_name, run_values) in enumerate(untyped_experiment["runs"].items()):
            try:
                arena_runs_by_name[run_name] = _build_arena_run_cfg(
                    config_store,
                    hydra_config_namespace,
                    index,
                    run_name,
                    run_values,
                    environment_cfg_types,
                    policy_cfg_type_resolver,
                )
            except AssertionError as exc:
                raise AssertionError(f"Run '{run_name}': {exc}") from exc
            except (HydraException, OmegaConfBaseException, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Could not build Arena Experiment '{untyped_experiment['name']}': Run '{run_name}': {exc}"
                ) from exc
    return ArenaExperimentCfg(runs=arena_runs_by_name, name=untyped_experiment["name"], **kpi_exporters_kwargs)


def _build_arena_run_cfg(
    config_store: ConfigStore,
    hydra_config_namespace: str,
    index: int,
    run_name: str,
    run_values: dict[str, Any],
    environment_cfg_types: dict[str, type[ArenaEnvironmentCfg]],
    policy_cfg_type_resolver: Callable[[str], type[PolicyCfg]],
) -> ArenaRunCfg:
    """Build one typed Arena Run from its values in the untyped Experiment.

    Args:
        config_store: Hydra store used for the temporary typed schemas.
        hydra_config_namespace: Unique prefix for this Experiment's temporary Hydra configs.
        index: Position of the Run in declaration order.
        run_name: Name of the Run, its key under ``runs``.
        run_values: The Run's values in the untyped Experiment, with ``shared`` merged in.
        environment_cfg_types: Environment selectors mapped to typed configuration classes.
        policy_cfg_type_resolver: Function returning the PolicyCfg subclass for a policy.type value.

    Returns:
        The typed Run configuration.
    """
    from isaaclab_arena.evaluation.arena_run import ArenaRunCfg
    from isaaclab_arena.evaluation.legacy_graph_environment_cli import LegacyGraphEnvironmentCfg
    from isaaclab_arena.policy.policy_base import PolicyCfg

    remaining_values = dict(run_values)
    environment_values = remaining_values.pop("environment")
    policy_values = remaining_values.pop("policy")

    hydra_run_config_name = f"{hydra_config_namespace}_run_{index}"
    hydra_environment_config_name = f"{hydra_run_config_name}_environment"
    hydra_policy_config_name = f"{hydra_run_config_name}_policy"
    environment = _build_environment_cfg(
        config_store,
        hydra_environment_config_name,
        environment_values,
        environment_cfg_types,
    )
    policy = _build_cfg_from_values(
        config_store,
        hydra_policy_config_name,
        "policy",
        policy_values,
        policy_cfg_type_resolver(policy_values["type"]),
        PolicyCfg,
    )

    hydra_run_schema_name = f"{hydra_run_config_name}_schema"
    config_store.store(name=hydra_run_schema_name, node=ArenaRunCfg(run_name, environment, policy))
    config_store.store(
        name=hydra_run_config_name,
        node={"defaults": [hydra_run_schema_name, "_self_"], **remaining_values},
    )
    run = OmegaConf.to_object(compose(config_name=hydra_run_config_name))
    assert isinstance(run, ArenaRunCfg)
    if isinstance(run.environment, LegacyGraphEnvironmentCfg):
        # Checked after composition, so the graph-spec path and the override values have their interpolations resolved.
        _check_graph_environment_cfg(run.environment)
    return run


def _build_environment_cfg(
    config_store: ConfigStore,
    hydra_environment_config_name: str,
    environment_values: dict[str, Any],
    environment_cfg_types: dict[str, type[ArenaEnvironmentCfg]],
) -> ArenaEnvironmentCfg:
    """Build a Run's environment from a graph-spec YAML path or a typed selector.

    When environment.type names a graph-spec YAML file, the Run's other environment values become the graph spec's
    settings; otherwise the type selects a registered typed config.
    """
    from isaaclab_arena.assets.registries import PLUGIN_REGISTRATION_HINT
    from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentCfg

    environment_type = environment_values["type"]
    if environment_type.lower().endswith((".yaml", ".yml")):
        environment_settings = {
            field_name: value for field_name, value in environment_values.items() if field_name != "type"
        }
        return _build_graph_environment_cfg(environment_type, environment_settings)
    available_types = ", ".join(sorted(environment_cfg_types)) or "(none)"
    assert (
        environment_type in environment_cfg_types
    ), f"unknown environment type '{environment_type}'. Available types: {available_types}. {PLUGIN_REGISTRATION_HINT}"
    return _build_cfg_from_values(
        config_store,
        hydra_environment_config_name,
        "environment",
        environment_values,
        environment_cfg_types[environment_type],
        ArenaEnvironmentCfg,
    )


# TODO(cvolk, 2026-07-07): [typed-config-migration] Delete this factory when graph-YAML
# environments have a typed configuration.
def _build_graph_environment_cfg(
    env_spec_path: str,
    environment_settings: dict[str, Any],
) -> LegacyGraphEnvironmentCfg:
    """Create the config of a graph-spec environment from a Run's environment values other than ``type``.

    ``enable_cameras`` becomes the typed field and the other values become the graph spec's overrides.
    _check_graph_environment_cfg checks them once the Run is composed.

    Args:
        env_spec_path: Path to the graph-spec YAML, possibly with interpolations.
        environment_settings: The Run's environment values other than ``type``, for example
            ``{"enable_cameras": True, "object": "dex_cube"}``.
    """
    from isaaclab_arena.evaluation.legacy_graph_environment_cli import LegacyGraphEnvironmentCfg

    return LegacyGraphEnvironmentCfg(
        enable_cameras=environment_settings.get("enable_cameras", False),
        env_spec_path=env_spec_path,
        per_run_overrides={
            setting_name: value
            for setting_name, value in environment_settings.items()
            if setting_name != "enable_cameras"
        },
    )


def _check_graph_environment_cfg(environment_cfg: LegacyGraphEnvironmentCfg) -> None:
    """Check that a Run's graph-spec YAML loads and takes the Run's overrides, before any Run executes.

    A Run can set the overrides that the graph spec declares under ``cli_override_specs``, each to a registered
    asset name.

    Args:
        environment_cfg: The Run's graph-spec environment, with interpolations resolved.
    """
    import yaml

    from isaaclab_arena.environment_spec.arena_env_graph_spec import ArenaEnvGraphSpec
    from isaaclab_arena.environment_spec.arena_env_graph_yaml_loader import load_env_graph_spec_dict
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg

    env_spec_path = environment_cfg.env_spec_path
    assert Path(env_spec_path).is_file(), (
        f"graph-spec YAML '{env_spec_path}' does not exist. A relative path starts from the working directory,"
        f" {Path.cwd()}"
    )
    try:
        graph_spec_values = load_env_graph_spec_dict(env_spec_path)
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Could not load graph-spec YAML '{env_spec_path}': {exc}") from exc
    assert "runs" not in graph_spec_values, (
        f"'{env_spec_path}' is an Experiment file, not a graph spec. A Run's environment.type takes a registered"
        " environment name or the path of a graph-spec YAML."
    )
    graph_spec = ArenaEnvGraphSpec.from_dict(graph_spec_values)

    override_args = [override.arg for override in graph_spec.cli_override_specs or []]
    builder_field_names = {builder_field.name for builder_field in dataclasses.fields(ArenaEnvBuilderCfg)}
    unknown_setting_names = [
        setting_name for setting_name in environment_cfg.per_run_overrides if setting_name not in override_args
    ]
    builder_setting_names = [name for name in unknown_setting_names if name in builder_field_names]
    assert not builder_setting_names, (
        f"{', '.join(f'environment.{name}' for name in builder_setting_names)}: environment builder settings belong"
        f" under environment_builder, for example environment_builder.{builder_setting_names[0]}"
    )
    assert not unknown_setting_names, (
        f"graph spec '{env_spec_path}' has no setting"
        f" {', '.join(f'environment.{name}' for name in unknown_setting_names)}. A Run can set enable_cameras and the"
        f" overrides that the graph spec declares: {', '.join(override_args) or '(none)'}"
    )
    # Validate the overridden registry names the way the graph spec validates its own.
    graph_spec.apply_registry_name_overrides(environment_cfg.per_run_overrides)
    ArenaEnvGraphSpec.from_dict(graph_spec.to_dict())


def _build_cfg_from_values(
    config_store: ConfigStore,
    hydra_config_name: str,
    section_name: str,
    section_values: dict[str, Any],
    cfg_type: type[Any],
    expected_base_type: type[Any],
) -> Any:
    """Return an instance of ``cfg_type`` built from a Run's ``environment`` or ``policy`` values.

    ``type`` only selects ``cfg_type`` and is dropped. Hydra checks the other values against ``cfg_type``: an
    unknown field or a value of the wrong type fails, and fields the values leave out keep their defaults.

    Args:
        config_store: Hydra store that holds ``cfg_type`` as a temporary schema.
        hydra_config_name: Unique name of the temporary Hydra config.
        section_name: ``environment`` or ``policy``, named in error messages.
        section_values: The values, including ``type``.
        cfg_type: Configuration class that ``type`` selects.
        expected_base_type: Base class that ``cfg_type`` must inherit from.

    Returns:
        An instance of ``cfg_type``.
    """
    values = dict(section_values)
    selector = values.pop("type")
    assert isinstance(cfg_type, type) and issubclass(cfg_type, expected_base_type), (
        f"Configuration type registered for {section_name} selector '{selector}' "
        f"must inherit from {expected_base_type.__name__}"
    )

    hydra_schema_name = f"{hydra_config_name}_schema"
    config_store.store(name=hydra_schema_name, node=cfg_type)
    config_store.store(
        name=hydra_config_name,
        node={"defaults": [hydra_schema_name, "_self_"], **values},
    )
    return OmegaConf.to_object(compose(config_name=hydra_config_name))
