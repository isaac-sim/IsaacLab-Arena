# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from dataclasses import MISSING
from functools import partial

from isaaclab.envs.common import ViewerCfg
from isaaclab.managers import EventTermCfg
from isaaclab.utils.configclass import configclass

from isaaclab_arena.affordances.pressable import Pressable
from isaaclab_arena.assets.register import register_task
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena.utils.cameras import get_viewer_cfg_look_at_object


@register_task
class PressButtonTask(TaskBase):
    DEFAULT_EPISODE_LENGTH_S: float = 30.0

    def __init__(
        self,
        pressable_object: Pressable,
        pressedness_threshold: float | None = None,
        reset_pressedness: float | None = None,
        episode_length_s: float | None = None,
        task_description: str | None = None,
    ):
        super().__init__(episode_length_s=episode_length_s)
        assert isinstance(pressable_object, Pressable), "Pressable object must be an instance of Pressable"
        self.pressable_object = pressable_object
        self.pressedness_threshold = pressedness_threshold
        self.reset_pressedness = reset_pressedness
        self.task_description = (
            f"Press the {pressable_object.name} button" if task_description is None else task_description
        )

    def get_scene_cfg(self):
        pass

    def get_mdp2_task_cfg(self):
        """Reset and measure the button along its configured prismatic joint."""
        from isaaclab_experimental import mdp2

        from isaaclab_arena.mdp2 import joint_terms
        from isaaclab_arena.mdp2.task_configs import evaluation_task

        asset = mdp2.Entity(self.pressable_object.name)
        joint = self.pressable_object.pressable_joint_name
        threshold = self.pressedness_threshold
        if threshold is None:
            threshold = self.pressable_object.pressedness_threshold
        # PressEventCfg passes this value to unpress() as the released fraction.
        pressed = 0.0 if self.reset_pressedness is None else 1.0 - self.reset_pressedness
        task = evaluation_task(
            self.episode_length_s, press_button=mdp2.sequence(is_pressed=mdp2.Milestone(mdp2.quantities.is_pressed))
        )
        task.events["reset_button"] = joint_terms.reset_joint(asset, joint, pressed)
        task.quantities["pressedness"] = joint_terms.joint_fraction(asset, joint)
        task.quantities["is_pressed"] = joint_terms.threshold(mdp2.quantities.pressedness, threshold)
        return task

    def get_termination_cfg(self) -> TaskTerminationCfg:
        params = {}
        if self.pressedness_threshold is not None:
            params["pressedness_threshold"] = self.pressedness_threshold
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[
                CompletionCriteria(
                    name="press_button",
                    predicate_sequence=[partial(self.pressable_object.is_pressed, **params)],
                )
            ],
        )

    def get_events_cfg(self):
        return PressEventCfg(self.pressable_object, reset_pressedness=self.reset_pressedness)

    def get_mimic_env_cfg(self, arm_mode: ArmMode):
        raise NotImplementedError("Function not implemented yet.")

    def get_viewer_cfg(self) -> ViewerCfg:
        return get_viewer_cfg_look_at_object(
            lookat_object=self.pressable_object,
            offset=np.array([-1.5, -1.5, 1.5]),
        )


@configclass
class PressEventCfg:
    """Configuration for Open Door."""

    reset_button_state: EventTermCfg = MISSING

    def __init__(self, pressable_object: Pressable, reset_pressedness: float | None):
        assert isinstance(pressable_object, Pressable), "Object pose must be an instance of Pressable"
        params = {}
        if reset_pressedness is not None:
            params["unpressed_percentage"] = reset_pressedness
        self.reset_button_state = EventTermCfg(
            func=pressable_object.unpress,
            mode="reset",
            params=params,
        )
