# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Register the relation solver's relations in Arena's relation registry, by name."""

from isaaclab_arena.assets.register import register_object_relation
from isaaclab_arena.assets.registries import ObjectRelationLibraryRegistry
from isaaclab_arena_relations import relations

REGISTERED_RELATIONS = (
    relations.FaceTo,
    relations.AlignWith,
    relations.NextTo,
    relations.On,
    relations.ClutterOn,
    relations.NotNextTo,
    relations.IsAnchor,
    relations.RequiresReachability,
    relations.RotateAroundSolution,
    relations.AtPosition,
    relations.PositionLimitsBox,
    relations.PositionLimitsCylindrical,
)
"""The relations that environment specs name, registered under each relation's ``name``."""

for relation_type in REGISTERED_RELATIONS:
    register_object_relation(relation_type)

# Keep the original YAML name as an alias for box limits.
_relation_registry = ObjectRelationLibraryRegistry()
if not _relation_registry.is_registered("position_limits", ensure_loaded=False):
    _relation_registry.register(relations.PositionLimitsBox, "position_limits")
