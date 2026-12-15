# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Task definition for gear insertion."""

from __future__ import annotations

import math
from dataclasses import dataclass

import isaaclab.envs.mdp as mdp
from isaaclab.envs.common import ViewerCfg
from isaaclab.managers import EventTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils.configclass import configclass
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp as mdp2_mdp

from isaaclab_arena.assets.asset import Asset
from isaaclab_arena.assets.object import Object
from isaaclab_arena.assets.object_base import ObjectBase
from isaaclab_arena.assets.register import register_task
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.mdp2 import task_terms
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderTermCfg
from isaaclab_arena.tasks.predicates.spatial import (
    depth_in_range,
    lateral_in_proximity,
    tilt_axis_aligned,
    velocity_below_threshold,
)
from isaaclab_arena.tasks.predicates.temporal import TrueForConsecutiveStepsCfg
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena.tasks.task_transition import Relocate, TaskTransition
from isaaclab_arena.tasks.terminations import check_success
from isaaclab_arena.terms.episode_recorders import ObjectPeakSpeed

INSERT_GEAR_CRITERION = "insert_gear"
"""Name of the completion criterion of gear insertion, and of its milestone in the MDP2 task."""


@dataclass(frozen=True)
class GearInsertionCriteria:
    """Thresholds that define a stable gear insertion."""

    gear_insertion_offset_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Insertion point in the gear's local frame."""

    xy_threshold: float = 0.0035
    """Maximum lateral insertion-point error, including the reduced peg's radial clearance, in meters."""

    max_depth_below_target_m: float = 0.002
    """Maximum insertion-point distance below the target along the target's Z axis, in meters."""

    max_height_above_target_m: float = 0.001
    """Maximum insertion-point distance above the target along the target's Z axis, in meters."""

    upright_axis_threshold_deg: float = 5.0
    """Maximum angle between the gear and target up axes in degrees."""

    linear_velocity_threshold: float = 0.05
    """Maximum gear linear speed in meters per second."""

    angular_velocity_threshold: float = 0.5
    """Maximum gear angular speed in radians per second."""

    consecutive_success_steps: int = 10
    """Control steps for which the gear must remain seated and settled."""

    def __post_init__(self) -> None:
        assert len(self.gear_insertion_offset_xyz) == 3, "gear_insertion_offset_xyz must contain three values"
        assert self.xy_threshold >= 0.0, "xy_threshold must be non-negative"
        assert self.max_depth_below_target_m >= 0.0, "max_depth_below_target_m must be non-negative"
        assert self.max_height_above_target_m >= 0.0, "max_height_above_target_m must be non-negative"
        assert 0.0 <= self.upright_axis_threshold_deg < 90.0, "upright_axis_threshold_deg must be in [0, 90)"
        assert self.linear_velocity_threshold >= 0.0, "linear_velocity_threshold must be non-negative"
        assert self.angular_velocity_threshold >= 0.0, "angular_velocity_threshold must be non-negative"
        assert self.consecutive_success_steps > 0, "consecutive_success_steps must be positive"


@register_task
class GearInsertionTask(TaskBase):
    """Pick up a gear and insert it onto a designated peg.

    Args:
        fixed_asset: Gear base containing the destination peg.
        held_asset: Gear manipulated by the robot.
        insertion_target: Scene frame defining the successful seated gear pose.
        background_scene: Background whose minimum height defines a dropped gear.
        episode_length_s: Maximum episode duration in seconds.
        success_criteria: Geometric and motion thresholds for insertion.
        task_description: Natural-language instruction. A description is generated when omitted.
    """

    def __init__(
        self,
        fixed_asset: Object,
        held_asset: Object,
        insertion_target: ObjectBase,
        background_scene: Asset,
        episode_length_s: float | None = None,
        success_criteria: GearInsertionCriteria | None = None,
        task_description: str | None = None,
    ) -> None:
        super().__init__(episode_length_s=episode_length_s)
        self.fixed_asset = fixed_asset
        self.held_asset = held_asset
        self.insertion_target = insertion_target
        self.background_scene = background_scene
        self.success_criteria = success_criteria or GearInsertionCriteria()

        self.events_cfg = GearInsertionEventsCfg()
        self.task_description = task_description or (
            f"Pick up the {held_asset.name} and insert it onto the matching peg in the {fixed_asset.name}."
        )

    def get_scene_cfg(self):
        return None

    def get_termination_cfg(self) -> TaskTerminationCfg:
        return self._make_termination_cfg()

    def get_events_cfg(self):
        return self.events_cfg

    def get_mimic_env_cfg(self, arm_mode: ArmMode):
        return None

    def get_episode_recorder_terms(self) -> dict[str, EpisodeRecorderTermCfg]:
        """Record the highest speed the object reached in each episode, in m/s."""
        return {
            "object_peak_speed": EpisodeRecorderTermCfg(
                func=ObjectPeakSpeed, params={"object_name": self.held_asset.name}
            )
        }

    def get_mdp2_task_cfg(self):
        """Return the partial MDP2 task config of gear insertion: the ``insert_gear`` milestone, done once the gear
        sits on its peg for consecutive steps, which ends the episode as a success, the dropped-gear failure, the time
        limit, and the gear's peak speed. Episode records hold the step at which ``insert_gear`` was done and the peak
        speed, as manager-based episode results hold the completion criterion and ``object_peak_speed``.

        Returns:
            The partial task config.
        """
        criteria = self.success_criteria
        T_B_T = self.insertion_target.initial_pose_relative_to_parent
        assert T_B_T.rotation_xyzw == (0.0, 0.0, 0.0, 1.0), "The MDP2 task needs a target aligned with its base"
        gear = mdp2.Entity(self.held_asset.name)
        base = mdp2.Entity(self.fixed_asset.name)
        measurement_and_termination_terms = mdp2.TaskCfg(
            quantities={
                "gear_seated": mdp2.Quantity(
                    task_terms.seated_at_target,
                    inputs={
                        "subject_pose_w": gear.root_link_pose_w,
                        "subject_vel_w": gear.root_com_vel_w,
                        "receiver_pose_w": base.root_link_pose_w,
                    },
                    params={
                        "target_offset_xyz": tuple(T_B_T.position_xyz),
                        "subject_offset_xyz": tuple(criteria.gear_insertion_offset_xyz),
                        "max_lateral": criteria.xy_threshold,
                        "max_depth_below": criteria.max_depth_below_target_m,
                        "max_height_above": criteria.max_height_above_target_m,
                        "max_tilt_rad": math.radians(criteria.upright_axis_threshold_deg),
                        "max_linear_speed": criteria.linear_velocity_threshold,
                        "max_angular_speed": criteria.angular_velocity_threshold,
                    },
                ),
                "object_peak_speed": mdp2.Quantity(
                    task_terms.peak_speed, inputs={"root_com_vel_w": gear.root_com_vel_w}, record=True
                ),
            },
            terminations={
                "time_out": mdp2.TimeLimit(episode_length_s=self.episode_length_s),
                "success": mdp2.Termination(mdp2_mdp.is_true, inputs={"value": mdp2.progress.done}),
                "gear_dropped": mdp2.Termination(
                    mdp2_mdp.root_height_below_minimum,
                    inputs={"root_link_pose_w": gear.root_link_pose_w},
                    params={"minimum_height": self.background_scene.object_min_z},
                ),
            },
            # Episodes start from DROID's default joint positions, as gear_insertion_newton_env_cfg_callback sets for
            # manager-based builds.
            events={"randomize_robot_joints": None},
        )
        # The completion criterion as a named milestone, held for consecutive steps as TrueForConsecutiveStepsCfg
        # counts them, so that progress/insert_gear records the step at which it was done.
        insert_gear = mdp2.Milestone(mdp2.quantities.gear_seated, hold=criteria.consecutive_success_steps)
        return mdp2.compose(measurement_and_termination_terms, **{INSERT_GEAR_CRITERION: insert_gear})

    def get_viewer_cfg(self) -> ViewerCfg:
        return ViewerCfg(eye=(0.81, 0.46, 0.76), lookat=(0.48, 0.03, 0.105))

    def _make_termination_cfg(self) -> TaskTerminationCfg:
        criteria = self.success_criteria
        mating_params = {
            "subject_name": self.held_asset.name,
            "receiver_name": self.insertion_target.name,
            "target_offset_xyz": (0.0, 0.0, 0.0),
            "subject_offset_xyz": criteria.gear_insertion_offset_xyz,
        }
        predicates = [
            TerminationTermCfg(
                func=lateral_in_proximity,
                params={**mating_params, "tolerance_lateral": criteria.xy_threshold},
            ),
            TerminationTermCfg(
                func=depth_in_range,
                params={
                    **mating_params,
                    "depth_min": -criteria.max_depth_below_target_m,
                    "depth_max": criteria.max_height_above_target_m,
                },
            ),
            TerminationTermCfg(
                func=tilt_axis_aligned,
                params={
                    "subject_name": self.held_asset.name,
                    "receiver_name": self.insertion_target.name,
                    "max_tilt_rad": math.radians(criteria.upright_axis_threshold_deg),
                },
            ),
            TerminationTermCfg(
                func=velocity_below_threshold,
                params={
                    "subject_name": self.held_asset.name,
                    "linear_velocity_threshold": criteria.linear_velocity_threshold,
                    "angular_velocity_threshold": criteria.angular_velocity_threshold,
                },
            ),
        ]
        success = TerminationTermCfg(
            func=check_success,
            params={"predicates": predicates},
        )
        gear_dropped = TerminationTermCfg(
            func=mdp.root_height_below_minimum,
            params={
                "minimum_height": self.background_scene.object_min_z,
                "asset_cfg": SceneEntityCfg(self.held_asset.name),
            },
        )
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[
                CompletionCriteria(
                    name=INSERT_GEAR_CRITERION,
                    predicate_sequence=[
                        TrueForConsecutiveStepsCfg(
                            predicate=success,
                            required_steps=criteria.consecutive_success_steps,
                        )
                    ],
                )
            ],
            failures={"gear_dropped": gear_dropped},
        )

    @classmethod
    def success_state_transition(cls, held_asset: str, fixed_asset: str, **_) -> TaskTransition:
        """Relate the inserted gear to its base after success."""
        return TaskTransition(
            subject=held_asset,
            effects=(Relocate(subject=held_asset, relation="on", target=fixed_asset),),
        )


@configclass
class GearInsertionEventsCfg:
    """Reset terms for gear insertion."""

    reset_scene: EventTermCfg = EventTermCfg(
        func=mdp.reset_scene_to_default,
        mode="reset",
        params={"reset_joint_targets": True},
    )
