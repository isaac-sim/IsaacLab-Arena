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
    """Null object for environments without a task."""

    name = "no_task"

    def get_mdp2_task_cfg(self):
        """Leave episode bounds to the environment or the rollout step limit."""
        from isaaclab_experimental import mdp2

        return mdp2.TaskCfg()

    def get_scene_cfg(self):
        pass

    def get_termination_cfg(self) -> TaskTerminationCfg:
        return TaskTerminationCfg(timeout_s=None)

    def get_events_cfg(self):
        pass

    def get_mimic_env_cfg(self, arm_mode: ArmMode):
        pass

    def get_viewer_cfg(self) -> ViewerCfg:
        return ViewerCfg(eye=(-1.5, -1.5, 1.5), lookat=(0.0, 0.0, 0.5))
