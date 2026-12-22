# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Core contracts for registered Arena environment factories."""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Generic, TypeVar

if TYPE_CHECKING:
    from isaaclab_experimental.envs import MDP2RLEnvCfg

    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.evaluation.arena_run import ArenaRunCfg


@dataclass
class ArenaEnvironmentCfg:
    """Mark a typed Arena environment configuration."""

    enable_cameras: bool = False
    """Spawn the embodiment's cameras."""


LAB_MDP2_ENV_TYPE = "lab_mdp2"


@dataclass
class LabMDP2EnvironmentCfg(ArenaEnvironmentCfg):
    """Select an existing Lab environment with ``type: lab_mdp2`` in an Arena experiment.

    This holds the lookup key. Gym's registration supplies the actual MDP2RLEnvCfg,
    so the environment needs no Arena factory.
    """

    gym_id: str = field(kw_only=True)
    """Gym environment ID, optionally prefixed by the Python module that registers it and a colon."""


def load_lab_environment(run: ArenaRunCfg) -> tuple[str, MDP2RLEnvCfg]:
    """Load the config registered with Gym and apply this run's overrides to a private copy.

    A Lab registration supplies the whole scene. Without an Arena builder there is no
    placement pool, variation catalogue or embodiment camera config to customize.
    """
    from isaaclab_experimental.envs import MDP2RLEnvCfg
    from isaaclab_newton.physics import NewtonCfg
    from isaaclab_ov.physics import OvPhysxCfg
    from isaaclab_tasks.utils.hydra import resolve_presets
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    from isaaclab_arena.environment_spec.env_cfg_override import apply_env_cfg_override
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg, EmbodimentCamerasCfg
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import (
        configure_simulation_launch,
        prepare_standalone_runtime,
    )
    from isaaclab_arena.utils.physics_backend import PhysicsBackend

    assert isinstance(run.environment, LabMDP2EnvironmentCfg)
    module, _, gym_id = run.environment.gym_id.rpartition(":")
    assert gym_id, "A lab_mdp2 environment requires environment.gym_id."
    prepare_standalone_runtime()
    if module:
        importlib.import_module(module)
    options = run.environment_builder
    assert (
        not run.variations and not options.recorded_variation_samples_path
    ), f"{gym_id} supplies no Arena variations or placements to configure or replay"
    assert (
        options.placement_seed is None and options.resolve_on_reset is None
    ), f"{gym_id} supplies no Arena placement solver for the requested placement options"
    assert (
        options.cameras == EmbodimentCamerasCfg()
    ), f"{gym_id} declares its cameras in its Lab scene config. Use env_cfg_override to configure them."
    cfg = deepcopy(load_cfg_from_registry(gym_id, "env_cfg_entry_point"))
    assert isinstance(cfg, MDP2RLEnvCfg), f"{gym_id} must supply a Lab MDP2RLEnvCfg"
    # Lab calls the standalone PhysX preset "ovphysx". Unmatched names silently select the task default.
    preset = "ovphysx" if options.presets is PhysicsBackend.PHYSX else options.presets
    cfg = resolve_presets(cfg, [preset] if preset else [])
    cfg.scene.num_envs = options.num_envs
    cfg.sim.device = options.device
    if options.disable_fabric:
        cfg.sim.use_fabric = False
    if options.env_spacing != ArenaEnvBuilderCfg.env_spacing:
        cfg.scene.env_spacing = options.env_spacing
    cfg.seed = options.seed
    if options.env_cfg_override:
        cfg = apply_env_cfg_override(cfg, options.env_cfg_override)
    configure_simulation_launch(cfg, visualizer=options.visualizer, device=cfg.sim.device)
    if options.presets is not None:
        expected = OvPhysxCfg if options.presets is PhysicsBackend.PHYSX else NewtonCfg
        assert isinstance(
            cfg.sim.physics, expected
        ), f"{gym_id} requested {options.presets} physics but resolved to {type(cfg.sim.physics).__name__}."
    return gym_id, cfg


ArenaEnvironmentCfgT = TypeVar("ArenaEnvironmentCfgT", bound=ArenaEnvironmentCfg)


class ArenaEnvironmentFactory(ABC, Generic[ArenaEnvironmentCfgT]):
    """Build a registered Arena environment from a typed configuration."""

    name: str | None = None
    """Registry name of the environment factory."""

    tags: tuple[str, ...] = ()
    """Labels associated with this environment."""

    def __init__(self):
        from isaaclab_arena.assets.registries import AssetRegistry, DeviceRegistry, HDRImageRegistry

        self.asset_registry = AssetRegistry()
        self.device_registry = DeviceRegistry()
        self.hdr_registry = HDRImageRegistry()

    @abstractmethod
    def build(self, cfg: ArenaEnvironmentCfgT) -> IsaacLabArenaEnvironment:
        """Build an Arena environment from its typed configuration."""
        pass
