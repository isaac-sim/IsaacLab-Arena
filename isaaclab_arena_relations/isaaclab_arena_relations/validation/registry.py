# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab_arena_relations.utils.singleton import SingletonMeta

if TYPE_CHECKING:
    from isaaclab_arena_relations.validation.pre_physics import PrePhysicsPlacementValidator


class PlacementValidatorRegistry(metaclass=SingletonMeta):
    """Registry for PrePhysicsPlacementValidator subclasses, keyed by the check name they report.

    It self-populates when pre_physics is imported, always before any build_validators() lookup.
    """

    def __init__(self):
        self._components: dict[str, type[PrePhysicsPlacementValidator]] = {}

    def register(self, component: type[PrePhysicsPlacementValidator], key: str) -> None:
        """Register a validator class under the check name it reports."""
        assert key not in self._components, f"component {key} already registered"
        self._components[key] = component

    def is_registered(self, key: str, ensure_loaded: bool = False) -> bool:
        """Return whether a validator is registered under ``key``.

        Args:
            key: The check name to look up.
            ensure_loaded: Unused: validators register when pre_physics is imported. Kept for the asset registries'
                signature.
        """
        return key in self._components

    def get_component_by_name(self, key: str) -> type[PrePhysicsPlacementValidator]:
        """Return the validator class registered under ``key``."""
        assert key in self._components, f"component {key} not found, please check if requested component is registered"
        return self._components[key]

    def get_all_keys(self) -> list[str]:
        """Return the check names of every registered validator."""
        return list(self._components.keys())

    def get_validator_by_name(self, check: str) -> type[PrePhysicsPlacementValidator]:
        """Gets a placement validator class by the check name it reports.

        Args:
            check: The placement check name whose validator class to fetch.
        """
        return self.get_component_by_name(check)


def register_validator(cls):
    """Class decorator registering a PrePhysicsPlacementValidator subclass under its ``check`` name.

    Keyed by ``cls.check`` (the check it reports) so build_validators() can resolve it.
    """
    registry = PlacementValidatorRegistry()
    if registry.is_registered(cls.check, ensure_loaded=False):
        print(f"WARNING: Placement validator for {cls.check} is already registered. Doing nothing.")
    else:
        registry.register(cls, cls.check)
    return cls
