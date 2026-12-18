# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Core contracts for registered Arena environment factories."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Generic, TypeVar

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment


@dataclass
class ArenaEnvironmentCfg:
    """Mark a typed Arena environment configuration."""

    enable_cameras: bool = False
    """Spawn the embodiment's cameras."""


@dataclass
class LabMDP2EnvironmentCfg(ArenaEnvironmentCfg):
    """Select an existing Lab environment with ``type: lab_mdp2`` in an Arena experiment.

    This holds the lookup key. Gym's registration supplies the actual MDP2RLEnvCfg,
    so the environment needs no Arena factory.
    """

    gym_id: str = field(kw_only=True)
    """Gym environment ID, optionally prefixed by the Python module that registers it and a colon."""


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
