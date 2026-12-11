# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Partial MDP2 task configs of Arena embodiments and tasks, the parts that ``mdp2.compose`` merges."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from isaaclab_experimental import mdp2

    from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
    from isaaclab_arena.tasks.task_base import TaskBase


def scene_cfg_to_entities(scene_cfg: Any | None) -> dict[str, Any]:
    """Return the entities of a scene configclass instance by name, without those set to None; none for None."""
    if scene_cfg is None:
        return {}
    entities = {}
    for field in dataclasses.fields(scene_cfg):
        value = getattr(scene_cfg, field.name)
        if value is not None:
            entities[field.name] = value
    return entities


def embodiment_to_task_cfg(embodiment: EmbodimentBase) -> mdp2.TaskCfg:
    """Return the embodiment's partial MDP2 task config: its scene entities, such as the robot and its cameras, and
    its actions, observations, and events.

    It configures the embodiment for Newton, which MDP2 runs on. Its scene entities also depend on its cameras and on
    the task's configuration for it, so set those first.

    Args:
        embodiment: The embodiment, which must have MDP2 actions.
    """
    from isaaclab_experimental import mdp2

    from isaaclab_arena.utils.physics_backend import PhysicsBackend

    embodiment.configure_physics_backend(PhysicsBackend.NEWTON)
    actions = embodiment.get_mdp2_actions()
    assert actions is not None, f"The embodiment '{embodiment.name}' has no MDP2 version"
    return mdp2.TaskCfg(
        scene=scene_cfg_to_entities(embodiment.get_scene_cfg()),
        actions=actions,
        observations=embodiment.get_mdp2_observations(),
        events=embodiment.get_mdp2_events(),
    )


def task_to_task_cfg(task: TaskBase) -> mdp2.TaskCfg:
    """Return the task's partial MDP2 task config: the scene entities it adds, such as contact sensors, and its
    ``get_mdp2_task_cfg()``, if it has an MDP2 version.

    Args:
        task: The task, configured for the embodiment.
    """
    from isaaclab_experimental import mdp2

    task_scene = mdp2.TaskCfg(scene=scene_cfg_to_entities(task.get_scene_cfg()))
    task_part = task.get_mdp2_task_cfg()
    if task_part is None:
        return task_scene
    return mdp2.compose(task_scene, task_part)
