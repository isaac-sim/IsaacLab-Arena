# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Registers the relation solver's relations in Arena's relation registry, each under the name it declares."""

from isaaclab_arena.assets.register import register_object_relation
from isaaclab_arena.assets.registries import ObjectRelationLibraryRegistry
from isaaclab_arena_relations.relations import (
    AlignWith,
    AtPosition,
    ClutterOn,
    FaceTo,
    IsAnchor,
    NextTo,
    NotNextTo,
    On,
    PositionLimitsBox,
    PositionLimitsCylindrical,
    RequiresReachability,
    RotateAroundSolution,
)

for relation_class in (
    FaceTo,
    AlignWith,
    NextTo,
    On,
    ClutterOn,
    NotNextTo,
    IsAnchor,
    RequiresReachability,
    RotateAroundSolution,
    AtPosition,
    PositionLimitsBox,
    PositionLimitsCylindrical,
):
    register_object_relation(relation_class)

# Keep the original YAML name as an alias for box limits.
_relation_registry = ObjectRelationLibraryRegistry()
if not _relation_registry.is_registered("position_limits", ensure_loaded=False):
    _relation_registry.register(PositionLimitsBox, "position_limits")
