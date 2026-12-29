# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from functools import partial

from isaaclab.managers import SceneEntityCfg

from isaaclab_arena.affordances.openable import Openable
from isaaclab_arena.assets.register import register_task
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.tasks.common.open_close_door_mimic import RotateDoorMimicEnvCfg
from isaaclab_arena.tasks.predicates.articulations import is_away_from_rest_openness
from isaaclab_arena.tasks.rotate_revolute_joint_task import RotateRevoluteJointTask
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg


@register_task
class OpenDoorTask(RotateRevoluteJointTask):
    """Move a door away from its reset position, then open it past the success threshold."""

    def __init__(
        self,
        openable_object: Openable,
        openness_threshold: float | None = None,
        reset_openness: float | None = 0.0,
        episode_length_s: float | None = None,
        task_description: str | None = None,
    ):
        """Initializes the open-door task.

        Args:
            openable_object: The door-like object to open.
            openness_threshold: Fraction of the joint range the door must travel past to succeed.
                None falls back to the object's own ``openable_threshold``.
            reset_openness: The openness the door is reset to at the start of each episode.
            episode_length_s: The episode length in seconds.
            task_description: The language instruction for the task.
        """
        super().__init__(
            openable_object=openable_object,
            target_joint_percentage_threshold=openness_threshold,
            reset_joint_percentage=reset_openness,
            episode_length_s=episode_length_s,
            task_description=task_description,
        )

        self.task_description = (
            f"Reach out to the {openable_object.name} and open it." if task_description is None else task_description
        )

    def get_mdp2_task_cfg(self):
        """Require movement away from rest before the door reaches its open threshold."""
        from isaaclab_experimental import mdp2

        from isaaclab_arena.tasks.terms import joints

        task = self._door_task_cfg()
        task.quantities["is_away_from_rest_openness"] = mdp2.Quantity(
            joints.moved_from_rest,
            inputs={"openness": mdp2.quantities.openness},
            params={"rest": self.reset_openness, "minimum": self.min_openness_change},
        )
        task.quantities["is_open"] = joints.threshold(mdp2.quantities.openness, self._door_threshold)
        task.subtasks["open_door"] = mdp2.sequence(
            is_away_from_rest_openness=mdp2.Milestone(mdp2.quantities.is_away_from_rest_openness),
            is_open=mdp2.Milestone(mdp2.quantities.is_open),
        )
        return task

    def get_termination_cfg(self) -> TaskTerminationCfg:
        """Require the door to move from rest, then open past the success threshold."""
        is_open_params = {}
        if self.target_joint_percentage_threshold is not None:
            is_open_params["threshold"] = self.target_joint_percentage_threshold
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[
                CompletionCriteria(
                    name="open_door",
                    predicate_sequence=[
                        partial(
                            is_away_from_rest_openness,
                            asset_cfg=SceneEntityCfg(
                                self.openable_object.name,
                                joint_names=[self.openable_object.openable_joint_name],
                            ),
                            rest_openness=self.reset_openness,
                            min_openness_change=self.min_openness_change,
                        ),
                        partial(self.openable_object.is_open, **is_open_params),
                    ],
                    description=f"Move the {self.openable_object.name} door, then open it past the success threshold.",
                ),
            ],
        )

    def get_mimic_env_cfg(self, arm_mode: ArmMode):
        return RotateDoorMimicEnvCfg(
            arm_mode=arm_mode,
            openable_object_name=self.openable_object.name,
        )
