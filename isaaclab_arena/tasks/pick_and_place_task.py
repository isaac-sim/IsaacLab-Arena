# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import math
import numpy as np
from collections.abc import Callable
from dataclasses import MISSING
from functools import cached_property, partial
from typing import TYPE_CHECKING

import isaaclab.envs.mdp as mdp_isaac_lab
from isaaclab.envs.common import ViewerCfg
from isaaclab.envs.mimic_env_cfg import MimicEnvCfg, SubTaskConfig
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg
from isaaclab.utils.configclass import configclass

from isaaclab_arena.assets.asset import Asset
from isaaclab_arena.assets.object_reference import ObjectReference
from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.assets.register import register_task
from isaaclab_arena.assets.registries import ObjectRelationLibraryRegistry
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderTermCfg
from isaaclab_arena.tasks.common.mimic_default_params import MIMIC_DATAGEN_CONFIG_DEFAULTS
from isaaclab_arena.tasks.predicates.spatial import object_is_above_height, object_on_destination
from isaaclab_arena.tasks.predicates.temporal import TrueForConsecutiveStepsCfg
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena.tasks.task_transition import Relocate, TaskTransition
from isaaclab_arena.terms.episode_recorders import ObjectMaximumDisplacement
from isaaclab_arena.utils.cameras import get_viewer_cfg_look_at_object
from isaaclab_arena.utils.configclass import make_configclass

if TYPE_CHECKING:
    from isaaclab_experimental import mdp2


@register_task
class PickAndPlaceTask(TaskBase):
    """Pick an object up and place it on or in a destination.

    Success requires the object to rise above its resting height, then reach its destination
    with support and low linear speed for the required consecutive steps. Rigid objects use contact
    force to check support; deformable objects use their geometry. Failure occurs when the object
    falls below the background.

    Args:
        pick_up_object: Object or rigid object set to pick up.
        destination_location: Non-deformable destination whose live pose and spawned geometry
            define placement. It must be included in the environment scene.
        background_scene: Background whose minimum object height defines the drop failure.
        destination_object: Destination asset used by the default Mimic configuration.
        episode_length_s: Maximum episode duration in seconds.
        task_description: Natural-language task instruction. When omitted, get_task_description() names the
            pick-up object and the destination by their registry_name, or by their name when they have none.
        force_threshold: Minimum total contact force exerted on the object by the destination, in newtons.
        velocity_threshold: Object linear-speed threshold in meters per second. Speed must be below it.
        mimic_env_cfg_factory: Optional factory for a custom Mimic environment configuration.
        support_cone_half_angle_rad: Maximum angle in radians between the filtered contact force and
            world +Z. Smaller values require the support force to be more vertical.
        placement_consecutive_steps: Number of consecutive control steps for which placement must hold.

    """

    def __init__(
        self,
        pick_up_object: Asset,
        destination_location: Asset,
        background_scene: Asset,
        destination_object: Asset | None = None,
        episode_length_s: float | None = None,
        task_description: str | None = None,
        force_threshold: float = 0.1,
        velocity_threshold: float = 0.003,
        mimic_env_cfg_factory: Callable[[ArmMode], MimicEnvCfg] | None = None,
        support_cone_half_angle_rad: float = math.pi / 4,
        placement_consecutive_steps: int = 1,
    ):
        super().__init__(episode_length_s=episode_length_s, task_description=task_description)
        assert (
            destination_location.object_type != ObjectType.DEFORMABLE
        ), "PickAndPlaceTask does not support deformable destinations"
        self.pick_up_object = pick_up_object
        self.destination_object = destination_object
        self.background_scene = background_scene
        self.destination_location = destination_location
        self.contact_sensor_name = (
            None if pick_up_object.object_type == ObjectType.DEFORMABLE else f"contact_sensor_{pick_up_object.name}"
        )
        self.force_threshold = force_threshold
        assert velocity_threshold >= 0.0, f"velocity_threshold must be non-negative, got {velocity_threshold}"
        self.velocity_threshold = velocity_threshold
        assert (
            0.0 <= support_cone_half_angle_rad < math.pi / 2
        ), f"support_cone_half_angle_rad must be in [0, pi / 2), got {support_cone_half_angle_rad}"
        self.support_cone_half_angle_rad = support_cone_half_angle_rad
        assert (
            isinstance(placement_consecutive_steps, int)
            and not isinstance(placement_consecutive_steps, bool)
            and placement_consecutive_steps > 0
        ), f"placement_consecutive_steps must be a positive integer, got {placement_consecutive_steps}"
        self.placement_consecutive_steps = placement_consecutive_steps
        self.mimic_env_cfg_factory = mimic_env_cfg_factory
        self.events_cfg = None

    def get_task_description(self) -> str:
        """Return the task description passed to the task, or one that names the pick-up object and the destination.

        Each object is named by its registry_name, or by its name when it has none.
        """
        if self.task_description is not None:
            return self.task_description
        pick_up_object_label = self.pick_up_object.registry_name or self.pick_up_object.name
        destination_label = self.destination_location.registry_name or self.destination_location.name
        return f"Pick up the {pick_up_object_label}, and place it into the {destination_label}"

    def apply_reachability_constraints(self) -> None:
        """The robot must reach the object it picks up and the location it places onto."""
        self._apply_reachability_constraints([self.pick_up_object, self.destination_location])

    @cached_property
    def contact_sensor_cfg(self) -> SceneEntityCfg | None:
        """Build the sensor reference when a manager-based predicate needs it."""
        return SceneEntityCfg(self.contact_sensor_name) if self.contact_sensor_name else None

    def get_scene_cfg(self):
        if self.contact_sensor_name is None:
            return None
        sensor_cfg = self.pick_up_object.get_contact_sensor_cfg(
            contact_against_object=self.destination_location,
        )
        scene_cfg_type = make_configclass(
            "SceneCfg",
            [(self.contact_sensor_name, type(sensor_cfg), sensor_cfg)],
        )
        return scene_cfg_type()

    def get_events_cfg(self):
        return self.events_cfg

    def get_mimic_env_cfg(self, arm_mode: ArmMode):
        """Build the Mimic env cfg for this task.

        If ``mimic_env_cfg_factory`` was passed at construction, invoke it with
        ``arm_mode`` and return its result. Otherwise build the default
        ``PickPlaceMimicEnvCfg``.
        """
        if self.mimic_env_cfg_factory is not None:
            return self.mimic_env_cfg_factory(arm_mode)
        return PickPlaceMimicEnvCfg(
            arm_mode=arm_mode,
            pick_up_object_name=self.pick_up_object.name,
            destination_location_name=self.destination_object.name,
        )

    def get_termination_cfg(self) -> TaskTerminationCfg:
        object_dropped = TerminationTermCfg(
            func=mdp_isaac_lab.root_height_below_minimum,
            params={
                "minimum_height": self.background_scene.object_min_z,
                "asset_cfg": SceneEntityCfg(self.pick_up_object.name),
            },
        )
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[
                CompletionCriteria(
                    name="pick_and_place",
                    predicate_sequence=[
                        partial(
                            object_is_above_height,
                            object_name=self.pick_up_object.name,
                            use_settled_state=True,
                        ),
                        TrueForConsecutiveStepsCfg(
                            predicate=partial(
                                object_on_destination,
                                object_cfg=SceneEntityCfg(self.pick_up_object.name),
                                destination_cfg=SceneEntityCfg(self.destination_location.name),
                                contact_sensor_cfg=self.contact_sensor_cfg,
                                force_threshold=self.force_threshold,
                                velocity_threshold=self.velocity_threshold,
                                support_cone_half_angle_rad=self.support_cone_half_angle_rad,
                            ),
                            required_steps=self.placement_consecutive_steps,
                        ),
                    ],
                ),
            ],
            failures={"object_dropped": object_dropped},
        )

    def get_episode_recorder_terms(self) -> dict[str, EpisodeRecorderTermCfg]:
        """Record the largest distance, in metres, that the picked object got from its start in each episode."""
        return {
            "object_maximum_displacement": EpisodeRecorderTermCfg(
                func=ObjectMaximumDisplacement, params={"object_name": self.pick_up_object.name}
            )
        }

    def get_mdp2_task_cfg(self) -> "mdp2.TaskCfg":
        """Require a lift followed by stable placement, as in get_termination_cfg().

        Quantities describe the current step. The sequence remembers the lift while
        the object is lowered and counts consecutive steps of support at the destination.
        A fall below the scene limit or a timeout can end the episode early.
        """
        from isaaclab_experimental import mdp2
        from isaaclab_experimental.mdp2 import mdp as mdp2_mdp

        from isaaclab_arena.mdp2 import pick_and_place_terms
        from isaaclab_arena.mdp2.object_reference_terms import object_reference_pose_w_quantity
        from isaaclab_arena.tasks.predicates.object_settling import (
            DEFAULT_ANGULAR_VELOCITY_THRESHOLD,
            DEFAULT_LINEAR_VELOCITY_THRESHOLD,
        )

        assert self.contact_sensor_name is not None, (
            "The MDP2 pick-and-place task takes the destination's support from a contact sensor, which a deformable"
            " object does not have"
        )
        pick_up_object = mdp2.Entity(self.pick_up_object.name)
        destination = self.destination_location
        # A shelf inside a background can have a scene name without its own simulated root.
        pose_quantities = {}
        if isinstance(destination, ObjectReference):
            pose_quantities["destination_pose_w"] = object_reference_pose_w_quantity(destination)
            destination_pose_w = mdp2.quantities.destination_pose_w
        else:
            destination_pose_w = mdp2.Entity(destination.name).root_link_pose_w
        quantities = {
            **pose_quantities,
            "object_is_above_height": mdp2.Quantity(
                pick_and_place_terms.above_rest_height,
                inputs={
                    "root_link_pose_w": pick_up_object.root_link_pose_w,
                    "root_com_vel_w": pick_up_object.root_com_vel_w,
                },
                # Measure lift from the first settled height. The object may spawn above its support.
                params={
                    "max_linear_speed": DEFAULT_LINEAR_VELOCITY_THRESHOLD,
                    "max_angular_speed": DEFAULT_ANGULAR_VELOCITY_THRESHOLD,
                    "distance": 1e-2,
                },
            ),
            "object_on_destination": mdp2.Quantity(
                pick_and_place_terms.on_destination,
                inputs={
                    "object_pose_w": pick_up_object.root_link_pose_w,
                    "object_vel_w": pick_up_object.root_com_vel_w,
                    "destination_pose_w": destination_pose_w,
                    # Include friction, as in object_on_destination on a sloped support.
                    "force_matrix_w": mdp2.Entity(self.contact_sensor_name).force_matrix_w,
                },
                params={
                    "destination_name": destination.name,
                    "force_threshold": self.force_threshold,
                    "max_linear_speed": self.velocity_threshold,
                    "support_cone_half_angle_rad": self.support_cone_half_angle_rad,
                },
            ),
            # Record the same metric as the manager-based task without adding a success condition.
            "object_maximum_displacement": mdp2.Quantity(
                pick_and_place_terms.maximum_displacement,
                inputs={"root_link_pose_w": pick_up_object.root_link_pose_w},
                record=True,
            ),
        }
        terminations = {
            "time_out": mdp2.TimeLimit(episode_length_s=self.episode_length_s),
            "success": mdp2.Termination(mdp2_mdp.is_true, inputs={"value": mdp2.progress.done}),
            "object_dropped": mdp2.Termination(
                mdp2_mdp.root_height_below_minimum,
                inputs={"root_link_pose_w": pick_up_object.root_link_pose_w},
                params={"minimum_height": self.background_scene.object_min_z},
            ),
        }
        # pick_and_place is the only required subtask, so completing it sets the parent
        # progress.done read by the success termination above.
        return mdp2.compose(
            mdp2.TaskCfg(quantities=quantities, terminations=terminations),
            pick_and_place=mdp2.sequence(
                object_is_above_height=mdp2.Milestone(mdp2.quantities.object_is_above_height),
                object_on_destination=mdp2.Milestone(
                    mdp2.quantities.object_on_destination, hold=self.placement_consecutive_steps
                ),
            ),
        )

    def get_viewer_cfg(self) -> ViewerCfg:
        return get_viewer_cfg_look_at_object(
            lookat_object=self.pick_up_object,
            offset=np.array([-1.5, -1.5, 1.5]),
        )

    @classmethod
    def success_state_transition(cls, pick_up_object: str, destination_location: str, **_) -> TaskTransition:
        """Relate the picked object to the destination after geometric placement succeeds."""
        # Note: with the current AABB-based object solver, placing an object ``on`` an open container
        # and letting it fall is equivalent to it being ``in`` the container, so a single ``on``
        # relation covers both surfaces and containers.
        relation = ObjectRelationLibraryRegistry().get_object_relation_by_name("on")
        return TaskTransition(
            subject=pick_up_object,
            effects=(Relocate(subject=pick_up_object, relation=relation.name, target=destination_location),),
        )


@configclass
class PickPlaceMimicEnvCfg(MimicEnvCfg):
    """
    Isaac Lab Mimic environment config class for Pick and Place env.
    """

    arm_mode: ArmMode = ArmMode.SINGLE_ARM

    pick_up_object_name: str = "pick_up_object"

    destination_location_name: str = "destination_location"

    def __post_init__(self):
        # post init of parents
        super().__post_init__()

        # Override the existing values
        self.datagen_config.name = "demo_src_pickplace_isaac_lab_task_D0"
        # Use default mimic datagen config parameters
        for key, value in MIMIC_DATAGEN_CONFIG_DEFAULTS.items():
            setattr(self.datagen_config, key, value)

        # The following are the subtask configurations for the pick and place task.
        subtask_configs = []
        subtask_configs.append(
            SubTaskConfig(
                # Each subtask involves manipulation with respect to a single object frame.
                object_ref=self.pick_up_object_name,
                # This key corresponds to the binary indicator in "datagen_info" that signals
                # when this subtask is finished (e.g., on a 0 to 1 edge).
                subtask_term_signal="grasp_1",
                # Specifies time offsets for data generation when splitting a trajectory into
                # subtask segments. Random offsets are added to the termination boundary.
                subtask_term_offset_range=(10, 20),
                # Selection strategy for the source subtask segment during data generation
                selection_strategy="nearest_neighbor_object",
                # Optional parameters for the selection strategy function
                selection_strategy_kwargs={"nn_k": 3},
                # Amount of action noise to apply during this subtask
                action_noise=0.005,
                # Number of interpolation steps to bridge to this subtask segment
                num_interpolation_steps=5,
                # Additional fixed steps for the robot to reach the necessary pose
                num_fixed_steps=0,
                # If True, apply action noise during the interpolation phase and execution
                apply_noise_during_interpolation=False,
            )
        )
        subtask_configs.append(
            SubTaskConfig(
                # Each subtask involves manipulation with respect to a single object frame.
                # TODO(alexmillane, 2025.09.02): This is currently broken. FIX.
                # We need a way to pass in a reference to an object that exists in the
                # scene.
                object_ref=self.destination_location_name,
                # End of final subtask does not need to be detected
                subtask_term_signal=None,
                # No time offsets for the final subtask
                subtask_term_offset_range=(0, 0),
                # Selection strategy for source subtask segment
                selection_strategy="nearest_neighbor_object",
                # Optional parameters for the selection strategy function
                selection_strategy_kwargs={"nn_k": 3},
                # Amount of action noise to apply during this subtask
                action_noise=0.005,
                # Number of interpolation steps to bridge to this subtask segment
                num_interpolation_steps=5,
                # Additional fixed steps for the robot to reach the necessary pose
                num_fixed_steps=0,
                # If True, apply action noise during the interpolation phase and execution
                apply_noise_during_interpolation=False,
            )
        )
        if self.arm_mode == ArmMode.SINGLE_ARM:
            self.subtask_configs["robot"] = subtask_configs
        # We need to add the left and right subtasks for GR1.
        elif self.arm_mode in [ArmMode.LEFT, ArmMode.RIGHT]:
            self.subtask_configs[self.arm_mode.value] = subtask_configs
            # EEF on opposite side (arm is static)
            subtask_configs = []
            subtask_configs.append(
                SubTaskConfig(
                    # Each subtask involves manipulation with respect to a single object frame.
                    object_ref=self.pick_up_object_name,
                    # Corresponding key for the binary indicator in "datagen_info" for completion
                    subtask_term_signal=None,
                    # Time offsets for data generation when splitting a trajectory
                    subtask_term_offset_range=(0, 0),
                    # Selection strategy for source subtask segment
                    selection_strategy="nearest_neighbor_object",
                    # Optional parameters for the selection strategy function
                    selection_strategy_kwargs={"nn_k": 3},
                    # Amount of action noise to apply during this subtask
                    action_noise=0.005,
                    # Number of interpolation steps to bridge to this subtask segment
                    num_interpolation_steps=0,
                    # Additional fixed steps for the robot to reach the necessary pose
                    num_fixed_steps=0,
                    # If True, apply action noise during the interpolation phase and execution
                    apply_noise_during_interpolation=False,
                )
            )
            self.subtask_configs[self.arm_mode.get_other_arm().value] = subtask_configs

        else:
            raise ValueError(f"Embodiment arm mode {self.arm_mode} not supported")


@configclass
class G1PickAndPlaceMimicEnvCfg(MimicEnvCfg):
    """
    Isaac Lab Mimic environment config class for the G1 humanoid pick-and-place tasks.

    Encodes G1-specific cfg shape: 3 subtasks per arm
    (idle / grasp_and_idle / final), a 4-phase nav body subtask sequence
    (navigate_to_table / navigate_turn_inplace / navigate_to_bin / final), and
    G1-specific per-subtask numerical tunings. Used by the locomanip env via
    ``PickAndPlaceTask(mimic_env_cfg_factory=...)``.
    """

    pick_up_object_name: str = MISSING
    destination_location_name: str = MISSING
    arm_mode: ArmMode = ArmMode.DUAL_ARM

    def __post_init__(self):
        from isaaclab_arena_g1.g1_env.mdp.recorders.g1_locomanip_recorder_cfg import G1LocomanipRecorderManagerCfg

        # post init of parents
        super().__post_init__()

        # Hardcoded right + left + body subtask shapes assume both arms drive the demo;
        # other arm modes would silently produce a cfg with the wrong subtask shape.
        if self.arm_mode != ArmMode.DUAL_ARM:
            raise ValueError(f"G1PickAndPlaceMimicEnvCfg only supports ArmMode.DUAL_ARM; got {self.arm_mode}")

        self.datagen_config.name = (
            f"locomanip_pick_and_place_{self.pick_up_object_name}_to_{self.destination_location_name}_D0"
        )
        self.datagen_config.generation_guarantee = True
        self.datagen_config.generation_keep_failed = False
        self.datagen_config.generation_num_trials = 100
        self.datagen_config.generation_select_src_per_subtask = False
        self.datagen_config.generation_select_src_per_arm = False
        self.datagen_config.generation_relative = False
        self.datagen_config.generation_joint_pos = False
        self.datagen_config.generation_transform_first_robot_pose = False
        self.datagen_config.generation_interpolate_from_last_target_pose = True
        # Keep retrying until the requested number of successful demos is saved.
        self.datagen_config.max_num_failures = None
        self.datagen_config.seed = 1
        self.datagen_config.use_navigation_controller = True

        self.mimic_recorder_config = G1LocomanipRecorderManagerCfg()

        # Right arm subtasks
        subtask_configs = []
        subtask_configs.append(
            SubTaskConfig(
                # Each subtask involves manipulation with respect to a single object frame.
                object_ref=self.pick_up_object_name,
                # This key corresponds to the binary indicator in "datagen_info" that signals
                # when this subtask is finished (e.g., on a 0 to 1 edge).
                subtask_term_signal="idle_right",
                first_subtask_start_offset_range=(0, 0),
                # Randomization range for starting index of the first subtask
                subtask_term_offset_range=(0, 0),
                # Selection strategy for the source subtask segment during data generation
                selection_strategy="nearest_neighbor_object",
                # Optional parameters for the selection strategy function
                selection_strategy_kwargs={"nn_k": 3},
                # Amount of action noise to apply during this subtask
                action_noise=0.003,
                # Number of interpolation steps to bridge to this subtask segment
                num_interpolation_steps=0,
                # Additional fixed steps for the robot to reach the necessary pose
                num_fixed_steps=0,
                # If True, apply action noise during the interpolation phase and execution
                apply_noise_during_interpolation=False,
            )
        )
        subtask_configs.append(
            SubTaskConfig(
                # Each subtask involves manipulation with respect to a single object frame.
                object_ref=self.pick_up_object_name,
                # This key corresponds to the binary indicator in "datagen_info" that signals
                # when this subtask is finished (e.g., on a 0 to 1 edge).
                subtask_term_signal="grasp_and_idle_right",
                first_subtask_start_offset_range=(0, 0),
                # Randomization range for starting index of the first subtask
                subtask_term_offset_range=(0, 0),
                # Selection strategy for the source subtask segment during data generation
                selection_strategy="nearest_neighbor_object",
                # Optional parameters for the selection strategy function
                selection_strategy_kwargs={"nn_k": 3},
                # Amount of action noise to apply during this subtask
                action_noise=0.003,
                # Number of interpolation steps to bridge to this subtask segment
                num_interpolation_steps=0,
                # Additional fixed steps for the robot to reach the necessary pose
                num_fixed_steps=0,
                # If True, apply action noise during the interpolation phase and execution
                apply_noise_during_interpolation=False,
            )
        )
        subtask_configs.append(
            SubTaskConfig(
                # Each subtask involves manipulation with respect to a single object frame.
                object_ref=self.pick_up_object_name,
                # This key corresponds to the binary indicator in "datagen_info" that signals
                # when this subtask is finished (e.g., on a 0 to 1 edge).
                first_subtask_start_offset_range=(0, 0),
                # Randomization range for starting index of the first subtask
                subtask_term_offset_range=(0, 0),
                # Selection strategy for the source subtask segment during data generation
                selection_strategy="nearest_neighbor_object",
                # Optional parameters for the selection strategy function
                selection_strategy_kwargs={"nn_k": 3},
                # Amount of action noise to apply during this subtask
                action_noise=0.003,
                # Number of interpolation steps to bridge to this subtask segment
                num_interpolation_steps=0,
                # Additional fixed steps for the robot to reach the necessary pose
                num_fixed_steps=0,
                # If True, apply action noise during the interpolation phase and execution
                apply_noise_during_interpolation=False,
            )
        )
        self.subtask_configs["right"] = subtask_configs

        # Left arm subtasks
        subtask_configs = []
        subtask_configs.append(
            SubTaskConfig(
                # Each subtask involves manipulation with respect to a single object frame.
                object_ref=self.pick_up_object_name,
                # This key corresponds to the binary indicator in "datagen_info" that signals
                # when this subtask is finished (e.g., on a 0 to 1 edge).
                subtask_term_signal="idle_left",
                first_subtask_start_offset_range=(0, 0),
                # Randomization range for starting index of the first subtask
                subtask_term_offset_range=(0, 0),
                # Selection strategy for the source subtask segment during data generation
                selection_strategy="nearest_neighbor_object",
                # Optional parameters for the selection strategy function
                selection_strategy_kwargs={"nn_k": 3},
                # Amount of action noise to apply during this subtask
                action_noise=0.003,
                # Number of interpolation steps to bridge to this subtask segment
                num_interpolation_steps=0,
                # Additional fixed steps for the robot to reach the necessary pose
                num_fixed_steps=0,
                # If True, apply action noise during the interpolation phase and execution
                apply_noise_during_interpolation=False,
            )
        )
        subtask_configs.append(
            SubTaskConfig(
                # Each subtask involves manipulation with respect to a single object frame.
                object_ref=self.pick_up_object_name,
                # This key corresponds to the binary indicator in "datagen_info" that signals
                # when this subtask is finished (e.g., on a 0 to 1 edge).
                subtask_term_signal="grasp_and_idle_left",
                first_subtask_start_offset_range=(0, 0),
                # Randomization range for starting index of the first subtask
                subtask_term_offset_range=(0, 0),
                # Selection strategy for the source subtask segment during data generation
                selection_strategy="nearest_neighbor_object",
                # Optional parameters for the selection strategy function
                selection_strategy_kwargs={"nn_k": 3},
                # Amount of action noise to apply during this subtask
                action_noise=0.003,
                # Number of interpolation steps to bridge to this subtask segment
                num_interpolation_steps=0,
                # Additional fixed steps for the robot to reach the necessary pose
                num_fixed_steps=0,
                # If True, apply action noise during the interpolation phase and execution
                apply_noise_during_interpolation=False,
            )
        )
        subtask_configs.append(
            SubTaskConfig(
                # Each subtask involves manipulation with respect to a single object frame.
                object_ref=self.pick_up_object_name,
                # This key corresponds to the binary indicator in "datagen_info" that signals
                # when this subtask is finished (e.g., on a 0 to 1 edge).
                first_subtask_start_offset_range=(0, 0),
                # Randomization range for starting index of the first subtask
                subtask_term_offset_range=(0, 0),
                # Selection strategy for the source subtask segment during data generation
                selection_strategy="nearest_neighbor_object",
                # Optional parameters for the selection strategy function
                selection_strategy_kwargs={"nn_k": 3},
                # Amount of action noise to apply during this subtask
                action_noise=0.003,
                # Number of interpolation steps to bridge to this subtask segment
                num_interpolation_steps=0,
                # Additional fixed steps for the robot to reach the necessary pose
                num_fixed_steps=0,
                # If True, apply action noise during the interpolation phase and execution
                apply_noise_during_interpolation=False,
            )
        )
        self.subtask_configs["left"] = subtask_configs

        # Body subtasks (used for navigation)
        subtask_configs = []
        subtask_configs.append(
            SubTaskConfig(
                # Each subtask involves manipulation with respect to a single object frame.
                object_ref=self.pick_up_object_name,
                # This key corresponds to the binary indicator in "datagen_info" that signals
                # when this subtask is finished (e.g., on a 0 to 1 edge).
                subtask_term_signal="navigate_to_table",
                first_subtask_start_offset_range=(0, 0),
                # Randomization range for starting index of the first subtask
                subtask_term_offset_range=(0, 0),
                # Selection strategy for the source subtask segment during data generation
                selection_strategy="nearest_neighbor_object",
                # Optional parameters for the selection strategy function
                selection_strategy_kwargs={"nn_k": 3},
                # Amount of action noise to apply during this subtask
                action_noise=0.0,
                # Number of interpolation steps to bridge to this subtask segment
                num_interpolation_steps=0,
                # Additional fixed steps for the robot to reach the necessary pose
                num_fixed_steps=0,
                # If True, apply action noise during the interpolation phase and execution
                apply_noise_during_interpolation=False,
            )
        )
        subtask_configs.append(
            SubTaskConfig(
                # Each subtask involves manipulation with respect to a single object frame.
                object_ref=self.pick_up_object_name,
                # This key corresponds to the binary indicator in "datagen_info" that signals
                # when this subtask is finished (e.g., on a 0 to 1 edge).
                subtask_term_signal="navigate_turn_inplace",
                first_subtask_start_offset_range=(0, 0),
                # Randomization range for starting index of the first subtask
                subtask_term_offset_range=(0, 0),
                # Selection strategy for the source subtask segment during data generation
                selection_strategy="nearest_neighbor_object",
                # Optional parameters for the selection strategy function
                selection_strategy_kwargs={"nn_k": 3},
                # Amount of action noise to apply during this subtask
                action_noise=0.0,
                # Number of interpolation steps to bridge to this subtask segment
                num_interpolation_steps=0,
                # Additional fixed steps for the robot to reach the necessary pose
                num_fixed_steps=0,
                # If True, apply action noise during the interpolation phase and execution
                apply_noise_during_interpolation=False,
            )
        )
        subtask_configs.append(
            SubTaskConfig(
                # Each subtask involves manipulation with respect to a single object frame.
                object_ref=self.pick_up_object_name,
                # This key corresponds to the binary indicator in "datagen_info" that signals
                # when this subtask is finished (e.g., on a 0 to 1 edge).
                subtask_term_signal="navigate_to_bin",
                first_subtask_start_offset_range=(0, 0),
                # Randomization range for starting index of the first subtask
                subtask_term_offset_range=(0, 0),
                # Selection strategy for the source subtask segment during data generation
                selection_strategy="nearest_neighbor_object",
                # Optional parameters for the selection strategy function
                selection_strategy_kwargs={"nn_k": 3},
                # Amount of action noise to apply during this subtask
                action_noise=0.0,
                # Number of interpolation steps to bridge to this subtask segment
                num_interpolation_steps=0,
                # Additional fixed steps for the robot to reach the necessary pose
                num_fixed_steps=0,
                # If True, apply action noise during the interpolation phase and execution
                apply_noise_during_interpolation=False,
            )
        )
        subtask_configs.append(
            SubTaskConfig(
                # Each subtask involves manipulation with respect to a single object frame.
                object_ref=self.pick_up_object_name,
                # This key corresponds to the binary indicator in "datagen_info" that signals
                # when this subtask is finished (e.g., on a 0 to 1 edge).
                first_subtask_start_offset_range=(0, 0),
                # Randomization range for starting index of the first subtask
                subtask_term_offset_range=(0, 0),
                # Selection strategy for the source subtask segment during data generation
                selection_strategy="nearest_neighbor_object",
                # Optional parameters for the selection strategy function
                selection_strategy_kwargs={"nn_k": 3},
                # Amount of action noise to apply during this subtask
                action_noise=0.0,
                # Number of interpolation steps to bridge to this subtask segment
                num_interpolation_steps=0,
                # Additional fixed steps for the robot to reach the necessary pose
                num_fixed_steps=0,
                # If True, apply action noise during the interpolation phase and execution
                apply_noise_during_interpolation=False,
            )
        )
        self.subtask_configs["body"] = subtask_configs
