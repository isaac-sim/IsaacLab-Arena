# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import argparse
import importlib.metadata
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from isaaclab.app import AppLauncher

from isaaclab_arena.assets.registries import ARENA_PLUGIN_ENTRY_POINT_GROUP, EnvironmentRegistry
from isaaclab_arena.cli.isaaclab_arena_cli import (
    add_external_environments_cli_args,
    add_isaac_lab_cli_args,
    add_isaaclab_arena_cli_args,
    arena_env_builder_cfg_from_argparse,
)
from isaaclab_arena_environments.cli import (
    add_environment_cli_args,
    build_environment_from_cli,
    ensure_environments_registered,
    import_external_environment_factory,
)

_LAB_TASK_PLACEHOLDER_KEY = "_arena_lab_task_placeholder"
_PLUGIN_DISCOVERY_TIMEOUT_SECONDS = 60


def register_lab_task_placeholder(environment_name: str) -> None:
    """Register discovery metadata for an Arena task in Isaac Lab workflows.

    Isaac Lab uses this metadata to select the registration callback and, for RL,
    discover the available agent configuration. The callback replaces the placeholder
    with the Arena environment registration before the workflow loads its configuration.

    Args:
        environment_name: Arena environment name passed through ``--task``.
    """
    import gymnasium as gym

    from isaaclab_tasks.utils.task_registration import TASK_REGISTRATION_CALLBACK_KEY

    if environment_name in gym.registry:
        return
    gym.register(
        id=environment_name,
        entry_point="isaaclab_arena.environments.isaaclab_arena_manager_based_env:IsaacLabArenaManagerBasedRLEnv",
        kwargs={
            _LAB_TASK_PLACEHOLDER_KEY: True,
            TASK_REGISTRATION_CALLBACK_KEY: f"{__name__}.environment_registration_callback",
            "rsl_rl_cfg_entry_point": "isaaclab_arena_examples.policy.base_rsl_rl_policy:RLPolicyCfg",
        },
        disable_env_checker=True,
    )


def register_arena_tasks_for_discovery() -> None:
    """Register Arena task placeholders, discovering plugins only when the selected task needs them."""
    for environment_name in _get_arena_environment_names():
        register_lab_task_placeholder(environment_name)


def _get_arena_environment_names() -> list[str]:
    """Read task names, inspecting plugins only for unknown tasks or full catalog discovery."""
    environment_names = EnvironmentRegistry().get_all_keys()
    if not importlib.metadata.entry_points(group=ARENA_PLUGIN_ENTRY_POINT_GROUP):
        return environment_names

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument("--task")
    try:
        args, _ = parser.parse_known_args()
    except argparse.ArgumentError:
        # Let the Isaac Lab workflow report malformed task arguments.
        return environment_names
    if args.task is not None:
        import gymnasium as gym

        # Lab's top-level CLI discovers plugins before importing its native task registrations.
        import isaaclab_tasks  # noqa: F401

        task_name = args.task.rsplit(":", 1)[-1]
        if task_name in gym.registry or task_name in environment_names:
            return environment_names

    # Plugin catalogs can import standalone USD; keep those imports outside Kit's process.
    with tempfile.TemporaryDirectory(prefix="arena-task-discovery-") as directory:
        report_path = Path(directory) / "environments.json"
        try:
            subprocess.run(
                [sys.executable, "-m", "isaaclab_arena.environments.write_arena_environment_names", str(report_path)],
                check=True,
                timeout=_PLUGIN_DISCOVERY_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Arena plugin discovery timed out after {exc.timeout} seconds while collecting environment names. "
                "Check installed isaaclab_arena.plugins entry points for imports that stall."
            ) from exc
        plugin_environment_names = json.loads(report_path.read_text(encoding="utf-8"))
        return list(dict.fromkeys([*environment_names, *plugin_environment_names]))


def _remove_lab_task_placeholder(environment_name: str) -> None:
    """Remove Arena's temporary Isaac Lab task registration, if present."""
    import gymnasium as gym

    spec = gym.registry.get(environment_name)
    if spec is not None and spec.kwargs.get(_LAB_TASK_PLACEHOLDER_KEY, False):
        del gym.registry[environment_name]


def is_simulation_app_running() -> bool:
    """Checks if the simulation app is running."""
    import omni.kit.app

    try:
        app = omni.kit.app.get_app()
        return app is not None and app.is_running()
    except Exception:
        return False


def _add_launcher_and_builder_args(parser: argparse.ArgumentParser) -> None:
    """Add options shared by simulation startup and environment construction."""
    AppLauncher.add_app_launcher_args(parser)
    add_isaac_lab_cli_args(parser)
    add_isaaclab_arena_cli_args(parser)


def environment_registration_callback() -> list[str]:
    """Register the Arena environment selected by ``--task`` before Isaac Lab loads its config.

    Environment-specific flags and variation overrides configure the environment.
    Arguments not consumed by Arena are returned for the workflow.
    """
    if not is_simulation_app_running():
        parser = argparse.ArgumentParser()
        _add_launcher_and_builder_args(parser)
        args, _ = parser.parse_known_args()
        AppLauncher(args)
    _purge_leaked_isaaclab_assets_presets()

    # Imports after the simulation app is started.
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.variations.variations_hydra import split_variation_overrides

    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, help="Name of the IsaacLab Arena environment to register.")
    parser.add_argument(
        "--arena_teleop_device",
        help="Arena teleoperation device to configure without selecting Isaac Lab's legacy teleoperation stack.",
    )
    add_external_environments_cli_args(parser)
    initial_args, _ = parser.parse_known_args()
    environment_name = initial_args.task
    _remove_lab_task_placeholder(environment_name)
    if initial_args.external_environment_class_path is None:
        ensure_environments_registered()
    else:
        import_external_environment_factory(initial_args.external_environment_class_path)
    environment_factory_type = EnvironmentRegistry().get_component_by_name(environment_name)
    _add_launcher_and_builder_args(parser)
    add_environment_cli_args(parser, environment_factory_type)
    args, remaining_args = parser.parse_known_args()
    if args.arena_teleop_device is not None:
        if not hasattr(args, "teleop_device"):
            raise ValueError("The selected Arena environment does not configure teleoperation devices.")
        args.teleop_device = args.arena_teleop_device
    isaaclab_arena_environment = build_environment_from_cli(environment_factory_type, args)
    # TODO(cvolk, 2026-07-06): [typed-config-migration] Remove this Namespace conversion when the Isaac Lab
    # external callback can receive ArenaEnvBuilderCfg directly.
    env_builder = ArenaEnvBuilder(isaaclab_arena_environment, arena_env_builder_cfg_from_argparse(args))
    # TODO(zhx06, 2026-10-16): Route recorded_variation_samples_path to the builder for IL recording and replay.
    # Only registered host.variation overrides are consumed here; builder overrides are not supported.
    env_builder.hydra_overrides, lab_args = split_variation_overrides(remaining_args, env_builder.get_all_variations())
    env_builder.build_registered()
    return lab_args


def _purge_leaked_isaaclab_assets_presets() -> None:
    """Drop presets imported during Kit startup so they reimport against Lab's restored config classes."""
    # InteractiveScene rejects presets bound to Kit's duplicate ArticulationCfg.
    # Remove this workaround once https://github.com/isaac-sim/IsaacLab/issues/6514 is resolved.

    leaked_module_names = [
        name for name in sys.modules if name == "isaaclab_assets" or name.startswith("isaaclab_assets.")
    ]
    for module_name in leaked_module_names:
        del sys.modules[module_name]
