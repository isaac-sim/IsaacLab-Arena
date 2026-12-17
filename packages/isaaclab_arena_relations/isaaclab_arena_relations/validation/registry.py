# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab_arena_relations.validation.pre_physics import PrePhysicsPlacementValidator


VALIDATOR_CLASSES_BY_CHECK: dict[str, type[PrePhysicsPlacementValidator]] = {}
"""PrePhysicsPlacementValidator subclasses by the check name they report, in registration order.

The built-in validators register when pre_physics is imported.
"""


def register_validator(cls):
    """Class decorator registering a PrePhysicsPlacementValidator subclass under its ``check`` name.

    A class for a check that is already registered is ignored.
    """
    if cls.check in VALIDATOR_CLASSES_BY_CHECK:
        print(f"WARNING: Placement validator for {cls.check} is already registered. Doing nothing.")
    else:
        VALIDATOR_CLASSES_BY_CHECK[cls.check] = cls
    return cls
