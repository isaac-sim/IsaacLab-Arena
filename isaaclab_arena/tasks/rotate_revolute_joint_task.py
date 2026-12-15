# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from dataclasses import MISSING

from isaaclab.envs.common import ViewerCfg
from isaaclab.managers import EventTermCfg
from isaaclab.utils.configclass import configclass

from isaaclab_arena.affordances.openable import Openable
from isaaclab_arena.assets.register import register_task
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderTermCfg
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena.tasks.task_transition import TaskTransition
from isaaclab_arena.terms.episode_recorders import RevoluteJointMaximumMovement
from isaaclab_arena.utils.cameras import get_viewer_cfg_look_at_object


@register_task
class RotateRevoluteJointTask(TaskBase):
    def __init__(
        self,
        openable_object: Openable,
        target_joint_percentage_threshold: float,
        reset_joint_percentage: float | None,
        episode_length_s: float | None = None,
        task_description: str | None = None,
    ):
        super().__init__(episode_length_s=episode_length_s)
        self.openable_object = openable_object
        self.target_joint_percentage_threshold = target_joint_percentage_threshold
        self.reset_openness = 0.0 if reset_joint_percentage is None else reset_joint_percentage
        """Openness, as a fraction of the joint range, that the reset event sets the joint to."""
        self.min_openness_change = 0.05
        """Openness change, as a fraction of the joint range, past which the joint counts as having moved."""
        self.task_description = (
            f"Rotate the {self.openable_object.name} joint to the target {target_joint_percentage_threshold} joint"
            " percentage."
            if task_description is None
            else task_description
        )
        self.events_cfg = RotateRevoluteJointEventCfg(
            self.openable_object, reset_openable_object_revolute_joint_percentage=self.reset_openness
        )
        self.scene_config = None
        self.mimic_env_cfg = None

    def _door_task_cfg(self, *, opening: bool):
        """Track movement before opening. Closing only requires reaching the closed threshold."""
        from isaaclab_experimental import mdp2

        from isaaclab_arena.mdp2 import joint_terms
        from isaaclab_arena.mdp2.task_configs import evaluation_task

        asset = mdp2.Entity(self.openable_object.name)
        joint = self.openable_object.openable_joint_name
        threshold = self.target_joint_percentage_threshold
        if threshold is None:
            threshold = self.openable_object.openable_threshold
        task = evaluation_task(self.episode_length_s)
        task.events["reset_door"] = joint_terms.reset_joint(asset, joint, self.reset_openness)
        task.quantities["openness"] = joint_terms.joint_fraction(asset, joint)
        openness = mdp2.quantities.openness
        task.quantities["revolute_joint_maximum_movement"] = mdp2.Quantity(
            joint_terms.peak_movement, inputs={"openness": openness}, params={"rest": self.reset_openness}, record=True
        )
        if opening:
            task.quantities["is_away_from_rest_openness"] = mdp2.Quantity(
                joint_terms.moved_from_rest,
                inputs={"openness": openness},
                params={"rest": self.reset_openness, "minimum": self.min_openness_change},
            )
            task.quantities["is_open"] = joint_terms.threshold(openness, threshold)
            task.subtasks["open_door"] = mdp2.sequence(
                is_away_from_rest_openness=mdp2.Milestone(mdp2.quantities.is_away_from_rest_openness),
                is_open=mdp2.Milestone(mdp2.quantities.is_open),
            )
        else:
            task.quantities["is_closed"] = joint_terms.threshold(openness, threshold, above=False)
            task.subtasks["close_door"] = mdp2.sequence(is_closed=mdp2.Milestone(mdp2.quantities.is_closed))
        return task

    def get_scene_cfg(self):
        return self.scene_config

    def get_events_cfg(self):
        return self.events_cfg

    def get_mimic_env_cfg(self, arm_mode: ArmMode):
        raise NotImplementedError("Function {self.get_mimic_env_cfg.__name__} not implemented yet.")

    def get_termination_cfg(self) -> TaskTerminationCfg:
        raise NotImplementedError("Function {self.get_termination_cfg.__name__} not implemented yet.")

    def get_episode_recorder_terms(self) -> dict[str, EpisodeRecorderTermCfg]:
        """Record the largest change of the revolute joint's openness from its reset openness in each episode."""
        return {
            "revolute_joint_maximum_movement": EpisodeRecorderTermCfg(
                func=RevoluteJointMaximumMovement,
                params={"openable_object": self.openable_object, "reset_openness": self.reset_openness},
            )
        }

    def get_viewer_cfg(self) -> ViewerCfg:
        return get_viewer_cfg_look_at_object(lookat_object=self.openable_object, offset=np.array([-1.3, -1.3, 1.3]))

    @classmethod
    def success_state_transition(cls, openable_object: str, **_) -> TaskTransition:
        """Success is the openable object's joint state change.
        The env-graph spec has not yet defined joint openness, so no effects are
        emitted today — only the subject node (the openable object) is recorded.
        # TODO(xinjieyao, 2026.06.02): allow env graph spec to define node state change
        """
        return TaskTransition(subject=openable_object)


@configclass
class RotateRevoluteJointEventCfg:
    """Configuration for Open Door."""

    reset_openable_object_revolute_joint_percentage: EventTermCfg = MISSING

    def __init__(self, openable_object: Openable, reset_openable_object_revolute_joint_percentage: float):
        assert isinstance(openable_object, Openable), "Object pose must be an instance of Openable"
        self.reset_openable_object_revolute_joint_percentage = EventTermCfg(
            func=openable_object.rotate_revolute_joint,
            mode="reset",
            params={"percentage": reset_openable_object_revolute_joint_percentage},
        )
