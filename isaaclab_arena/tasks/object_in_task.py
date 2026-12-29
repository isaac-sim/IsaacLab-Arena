# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Require a settled object to fit inside and contact a target."""

from __future__ import annotations

import math
from functools import partial

from isaaclab.managers import SceneEntityCfg

from isaaclab_arena.assets.asset import Asset
from isaaclab_arena.assets.register import register_task
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.tasks.predicates.spatial import object_in_target_aabb, object_settled_in_target_aabb
from isaaclab_arena.tasks.predicates.temporal import TrueForConsecutiveStepsCfg
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena.utils.configclass import make_configclass


@register_task
class ObjectInTask(TaskBase):
    """Require one object to remain settled inside and in contact with its target."""

    def __init__(
        self,
        object: Asset,
        target: Asset,
        linear_velocity_threshold: float = 0.01,
        angular_velocity_threshold: float = 0.05,
        consecutive_success_steps: int = 50,
        episode_length_s: float | None = None,
        task_description: str | None = None,
        contact_force_threshold: float = 0.01,
        minimum_contained_fraction: float = 1.0,
    ):
        """Configure one object and target with settled AABB containment.

        Args:
            object: Object to deposit.
            target: Container receiving the object.
            linear_velocity_threshold: Maximum settled linear speed in meters per second.
            angular_velocity_threshold: Maximum settled angular speed in radians per second.
            consecutive_success_steps: Consecutive steps the object must remain contained, touching the target, and settled.
            episode_length_s: Episode timeout in seconds; None uses the standard task default.
            task_description: Optional task description.
            contact_force_threshold: Minimum destination contact force in newtons, finite and strictly positive.
            minimum_contained_fraction: Required object AABB volume fraction inside the target, in (0, 1].
        """
        super().__init__(episode_length_s=episode_length_s, task_description=task_description)
        assert 0 < minimum_contained_fraction <= 1
        assert (
            math.isfinite(contact_force_threshold) and contact_force_threshold > 0
        ), "Contact force threshold must be positive and finite."
        self.minimum_contained_fraction = minimum_contained_fraction
        self.object = object
        self.target = target
        self.contact_force_threshold = contact_force_threshold
        self.contact_sensor_cfg = SceneEntityCfg(f"contact_sensor_{object.name}_in_{target.name}")
        self.consecutive_success_steps = consecutive_success_steps
        self.linear_velocity_threshold = linear_velocity_threshold
        self.angular_velocity_threshold = angular_velocity_threshold

    def get_scene_cfg(self):
        sensor_cfg = self.object.get_contact_sensor_cfg(contact_against_object=self.target)
        scene_cfg_type = make_configclass("SceneCfg", [(self.contact_sensor_cfg.name, type(sensor_cfg), sensor_cfg)])
        return scene_cfg_type()

    def get_mdp2_task_cfg(self):
        """Remember entry, then require containment, contact and low speed throughout the hold."""
        from isaaclab_experimental import mdp2

        from isaaclab_arena.mdp2.object_reference_terms import pose_input
        from isaaclab_arena.tasks.terms import containment

        task = mdp2.compose(
            object_in=mdp2.sequence(
                object_in_target_aabb=mdp2.Milestone(mdp2.quantities.contained),
                object_settled_in_target_aabb=mdp2.Milestone(
                    mdp2.quantities.settled, hold=self.consecutive_success_steps
                ),
            ),
        )
        target_pose = pose_input(task.quantities, self.target, "target_pose_w")
        asset = mdp2.Entity(self.object.name)
        task.quantities["contained"] = mdp2.Quantity(
            containment.contained,
            inputs={"object_pose_w": asset.root_link_pose_w, "target_pose_w": target_pose},
            params={"target_name": self.target.name, "minimum_fraction": self.minimum_contained_fraction},
        )
        task.quantities["settled"] = mdp2.Quantity(
            containment.settled,
            inputs={
                "contained": mdp2.quantities.contained,
                "velocity_w": asset.root_com_vel_w,
                "forces_w": mdp2.Entity(self.contact_sensor_cfg.name).force_matrix_w,
            },
            params={
                "force_threshold": self.contact_force_threshold,
                "linear_speed": self.linear_velocity_threshold,
                "angular_speed": self.angular_velocity_threshold,
            },
        )
        return task

    def get_termination_cfg(self) -> TaskTerminationCfg:
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[
                CompletionCriteria(
                    name="object_in",
                    predicate_sequence=[
                        # Record entering the target as a separate progress milestone.
                        # The settling step rechecks containment throughout its consecutive-step window.
                        partial(
                            object_in_target_aabb,
                            object_name=self.object.name,
                            target_name=self.target.name,
                            minimum_contained_fraction=self.minimum_contained_fraction,
                        ),
                        TrueForConsecutiveStepsCfg(
                            predicate=partial(
                                object_settled_in_target_aabb,
                                object_name=self.object.name,
                                target_name=self.target.name,
                                contact_sensor_cfg=self.contact_sensor_cfg,
                                minimum_contained_fraction=self.minimum_contained_fraction,
                                contact_force_threshold=self.contact_force_threshold,
                                linear_velocity_threshold=self.linear_velocity_threshold,
                                angular_velocity_threshold=self.angular_velocity_threshold,
                            ),
                            required_steps=self.consecutive_success_steps,
                        ),
                    ],
                ),
            ],
        )

    def get_events_cfg(self):
        return None

    def get_mimic_env_cfg(self, arm_mode):
        return None
