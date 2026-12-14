# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Procedural ground for the runtime asset selection example."""

from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.assets.register import register_asset_factory


@register_asset_factory(
    registry_name="runtime_lab_ground", object_type=ObjectType.BASE, tags=("runtime_selection_example",)
)
def make_ground(name="ground", **kwargs):
    from isaaclab.sim import GroundPlaneCfg

    from isaaclab_arena.assets.background import Background

    return Background(name=name, object_min_z=-0.5, reset_nested_physics=False, spawner_cfg=GroundPlaneCfg(), **kwargs)
