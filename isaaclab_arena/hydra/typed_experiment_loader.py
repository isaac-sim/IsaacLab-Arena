# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build typed Arena Experiments through Hydra from the values of an Experiment."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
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
    environment_cfg_type_resolver: Callable[[str], type[ArenaEnvironmentCfg]],
    policy_cfg_type_resolver: Callable[[str], type[PolicyCfg]],
) -> ArenaExperimentCfg:
    """Build an Arena Experiment Definition with typed named Runs from the untyped Experiment.

    Each Run's environment.type and policy.type select its typed configs. environment.type may also name a
    graph-spec YAML path.

    Args:
        untyped_experiment: The untyped Experiment from read_untyped_experiment, with ``shared`` merged into each Run.
        environment_cfg_type_resolver: Function returning the ArenaEnvironmentCfg subclass for an environment.type
            value that is not a graph-spec YAML path.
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
                    environment_cfg_type_resolver,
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
    environment_cfg_type_resolver: Callable[[str], type[ArenaEnvironmentCfg]],
    policy_cfg_type_resolver: Callable[[str], type[PolicyCfg]],
) -> ArenaRunCfg:
    """Build one typed Arena Run from its values in the untyped Experiment.

    Args:
        config_store: Hydra store used for the temporary typed schemas.
        hydra_config_namespace: Unique prefix for this Experiment's temporary Hydra configs.
        index: Position of the Run in declaration order.
        run_name: Name of the Run, its key under ``runs``.
        run_values: The Run's values in the untyped Experiment, with ``shared`` merged in.
        environment_cfg_type_resolver: Function returning the ArenaEnvironmentCfg subclass for an environment.type
            value that is not a graph-spec YAML path.
        policy_cfg_type_resolver: Function returning the PolicyCfg subclass for a policy.type value.

    Returns:
        The typed Run configuration.
    """
    from isaaclab_arena.evaluation.arena_run import ArenaRunCfg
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
        environment_cfg_type_resolver,
    )
    policy = _build_cfg_from_values(
        config_store,
        hydra_policy_config_name,
        "policy",
        policy_values,
        _resolve_cfg_type("policy", policy_values["type"], policy_cfg_type_resolver),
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
    return run


def _build_environment_cfg(
    config_store: ConfigStore,
    hydra_environment_config_name: str,
    environment_values: dict[str, Any],
    environment_cfg_type_resolver: Callable[[str], type[ArenaEnvironmentCfg]],
) -> ArenaEnvironmentCfg:
    """Build a Run's environment from a graph-spec YAML path or a typed selector.

    When environment.type names a graph-spec YAML file it is built on the temporary
    argparse compatibility path; otherwise environment_cfg_type_resolver returns the config class to build.
    """
    from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentCfg

    environment_type = environment_values["type"]
    if environment_type.lower().endswith((".yaml", ".yml")):
        per_run_overrides = {
            field_name: value for field_name, value in environment_values.items() if field_name != "type"
        }
        return _build_graph_environment_cfg(environment_type, per_run_overrides)
    return _build_cfg_from_values(
        config_store,
        hydra_environment_config_name,
        "environment",
        environment_values,
        _resolve_cfg_type("environment", environment_type, environment_cfg_type_resolver),
        ArenaEnvironmentCfg,
    )


def _resolve_cfg_type(section_name: str, selector: str, cfg_type_resolver: Callable[[str], type[Any]]) -> type[Any]:
    """Return the configuration class for a Run's ``environment.type`` or ``policy.type`` value.

    A failure in cfg_type_resolver becomes a ValueError that names the section and the type.

    Args:
        section_name: ``environment`` or ``policy``.
        selector: The section's ``type`` value.
        cfg_type_resolver: Function returning the configuration class for selector.
    """
    try:
        return cfg_type_resolver(selector)
    except Exception as exc:
        # A class path imports the user's module, which can raise any exception. Name the type so the error
        # points at the Run value to fix. The chained exception keeps the traceback into the module.
        raise ValueError(f"could not resolve {section_name} type '{selector}': {exc}") from exc


# TODO(cvolk, 2026-07-07): [typed-config-migration] Delete this factory when graph-YAML
# environments have a typed configuration and no longer use the argparse compatibility path.
def _build_graph_environment_cfg(
    env_spec_path: str,
    per_run_overrides: dict[str, Any],
) -> LegacyGraphEnvironmentCfg:
    """Create the temporary graph-YAML compatibility config from a Run's environment values.

    The path and environment values are stored structured and rendered into CLI tokens for
    the existing graph-environment argparse path on demand at execution; the Run's
    environment_builder section stays typed and is applied directly (see
    build_arena_builder_from_legacy_graph).
    """
    from isaaclab_arena.evaluation.legacy_graph_environment_cli import LegacyGraphEnvironmentCfg

    return LegacyGraphEnvironmentCfg(
        enable_cameras=bool(per_run_overrides.get("enable_cameras", False)),
        env_spec_path=env_spec_path,
        per_run_overrides=dict(per_run_overrides),
    )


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
