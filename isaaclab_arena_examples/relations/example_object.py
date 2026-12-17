# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from isaaclab_arena_relations.placeable_object import PlaceableObject
from isaaclab_arena_relations.utils.bounding_box import AxisAlignedBoundingBox


class ExampleObject(PlaceableObject):
    """Box-shaped object for the relation-solver example notebooks, with no Isaac Sim dependency."""

    def __init__(self, name: str, bounding_box: AxisAlignedBoundingBox):
        super().__init__()
        self.name = name
        self._bounding_box = bounding_box

    def get_bounding_box(self) -> AxisAlignedBoundingBox:
        return self._bounding_box
