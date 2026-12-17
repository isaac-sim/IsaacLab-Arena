# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Gather the reset events owned by the assets in an Arena scene."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab_experimental import mdp2

if TYPE_CHECKING:
    from isaaclab_arena.scene.scene import Scene


def add_arena_reset_events(task: mdp2.TaskCfg, scene: Scene) -> mdp2.TaskCfg:
    """Restore asset defaults first so the sampled layout wins on reset."""
    from isaaclab_arena.mdp2.scene_events import background_physics_event

    events = {}
    if scene.get_background_physics_paths():
        events["reset_background_physics"] = background_physics_event(scene)
    for asset in scene.assets.values():
        for name, event in asset.get_mdp2_events().items():
            assert name not in events, f"Duplicate MDP2 scene event '{name}'"
            events[name] = event

    return mdp2.compose(mdp2.TaskCfg(events=events), task) if events else task
