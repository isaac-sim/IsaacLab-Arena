# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from isaaclab.envs.common import ViewerCfg

from isaaclab_arena.assets.register import register_task
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg


@register_task
class NoTask(TaskBase):
    """Run a scene without a task goal.

    Set ``episode_length_s`` to reset the scene periodically. Leave it unset to disable
    timeouts and use a step limit for evaluation.
    """

    name = "no_task"

    def __init__(
        self,
        episode_length_s: float | None = None,
        task_description: str | None = None,
        *,
        viewer: ViewerCfg | None = None,
    ):
        super().__init__(episode_length_s, task_description)
        # Lab's manager-based config requires a numeric duration even when timeout termination is off.
        self._timeout_s = episode_length_s
        self._viewer = viewer

    def get_mdp2_task_cfg(self):
        """Provide no goal or failure condition for a robot-only scene."""
        from isaaclab_experimental import mdp2

        return mdp2.TaskCfg()

    def get_scene_cfg(self):
        pass

    def get_termination_cfg(self) -> TaskTerminationCfg:
        return TaskTerminationCfg(timeout_s=self._timeout_s)

    def get_events_cfg(self):
        pass

    def get_mimic_env_cfg(self, arm_mode: ArmMode):
        pass

    def get_viewer_cfg(self) -> ViewerCfg:
        return self._viewer or ViewerCfg(eye=(-1.5, -1.5, 1.5), lookat=(0.0, 0.0, 0.5))
