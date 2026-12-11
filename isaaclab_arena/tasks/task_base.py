# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from isaaclab.envs.common import ViewerCfg
from isaaclab.managers.recorder_manager import RecorderManagerBaseCfg

from isaaclab_arena.assets.asset import Asset
from isaaclab_arena.assets.object import Object
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderTermCfg
from isaaclab_arena.relations.relations import RequiresReachability
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena.tasks.task_transition import TaskTransition

if TYPE_CHECKING:
    from isaaclab_experimental import mdp2

    from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
    from isaaclab_arena.progress_tracking.tracked_event_cfg import TrackedEventCfg


class TaskBase(ABC):

    DEFAULT_EPISODE_LENGTH_S: float = 70.0

    def __init__(self, episode_length_s: float | None = None, task_description: str | None = None):
        self.episode_length_s = episode_length_s if episode_length_s is not None else self.DEFAULT_EPISODE_LENGTH_S
        self.task_description = task_description

    @abstractmethod
    def get_scene_cfg(self) -> Any:
        """Return the scene configuration this task adds, such as contact sensors, or None if it adds none."""
        raise NotImplementedError("Function not implemented yet.")

    @abstractmethod
    def get_termination_cfg(self) -> TaskTerminationCfg:
        """Declare the task's success criteria, failure conditions, and episode time budget."""
        raise NotImplementedError("Function not implemented yet.")

    @abstractmethod
    def get_events_cfg(self) -> Any:
        raise NotImplementedError("Function not implemented yet.")

    @abstractmethod
    def get_mimic_env_cfg(self, arm_mode: ArmMode) -> Any:
        raise NotImplementedError("Function not implemented yet.")

    def get_mdp2_task_cfg(self) -> mdp2.TaskCfg | None:
        """Return the task's partial MDP2 task config: when the task is done, its terminations, and its metrics.

        Returns:
            The partial task config, or None if the task has no MDP2 version.
        """

    def to_task_cfg(self) -> mdp2.TaskCfg:
        """Return the task's partial MDP2 task config, the scene entities it adds and :meth:`get_mdp2_task_cfg`, so
        that ``mdp2.compose`` takes the task as a part of a task."""
        from isaaclab_arena.mdp2.task_parts import task_to_task_cfg

        return task_to_task_cfg(self)

    def get_mdp2_tracked_events(self) -> dict[str, mdp2.TaskCfg]:
        """Return the task's tracked events as MDP2 subtasks, by event name, as Arena's tracked events: each time one is
        done, the environment records it, and neither success nor the score counts it. One of a single condition is
        ``mdp2.Milestone(done, repeat=True, tracked=True)``, one of several in order
        ``mdp2.sequence(..., repeat=True, tracked=True)``. Tasks compose them beside their completion criteria in
        ``get_mdp2_task_cfg()``.

        Returns:
            The tracked events by name; none by default.
        """
        return {}

    def get_observation_cfg(self) -> Any:
        return None

    def get_tracked_events(self) -> list[TrackedEventCfg]:
        """Return recurring observations that do not affect task success or termination."""
        return []

    def get_rewards_cfg(self) -> Any:
        return None

    def get_curriculum_cfg(self) -> Any:
        return None

    def get_commands_cfg(self) -> Any:
        return None

    def get_recorder_term_cfg(self) -> RecorderManagerBaseCfg:
        return None

    def get_episode_recorder_terms(self) -> dict[str, EpisodeRecorderTermCfg]:
        """Return the task's per-episode recorder terms, keyed by term name.

        A composite task adds ``_subtask_<i>`` to its subtasks' term names.
        """
        return {}

    def get_viewer_cfg(self) -> ViewerCfg:
        return ViewerCfg()

    def get_episode_length_s(self) -> float:
        return self.episode_length_s

    def get_task_description(self) -> str | None:
        return self.task_description

    def configure_for_embodiment(self, embodiment: EmbodimentBase) -> None:
        """Configure this task with interfaces owned by the selected embodiment.

        Tasks and embodiments are constructed independently. The environment builder calls this hook after
        selecting both; otherwise, embodiment-dependent predicates would retain unset dependencies or require
        tasks to depend on a concrete robot.
        """
        pass

    def apply_reachability_constraints(self) -> None:
        """Stamp RequiresReachability on the objects the robot must be able to reach for this task."""
        pass

    def _apply_reachability_constraints(self, targets: list[Asset]) -> None:
        """Stamp RequiresReachability on each placed object in targets.

        An object reference or a background location is a static, non-placed asset and is skipped;
        only placed objects are IK-checked during layout validation.
        """
        for target in targets:
            if isinstance(target, Object) and not target.has_relation(RequiresReachability):
                target.add_relation(RequiresReachability())

    @classmethod
    def success_state_transition(cls, **_) -> TaskTransition:
        """Inform constraint resolution what the task's success condition implies about the state change.

        Resolution forwards all of the task's args; subclasses override this to bind the ones they act
        on as named parameters and absorb the rest with ``**_``.
        """
        raise NotImplementedError("success_state_transition not implemented yet.")
