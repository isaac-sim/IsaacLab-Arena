# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from abc import ABC
from typing import TYPE_CHECKING

import isaaclab.envs.mdp as mdp_isaac_lab
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation.articulation_cfg import ArticulationCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import (
    BinaryJointPositionActionCfg,
    DifferentialInverseKinematicsActionCfg,
    JointPositionActionCfg,
    RelativeJointPositionActionCfg,
)
from isaaclab.managers import ActionTermCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.sensors.camera.camera_cfg import CameraCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import FrameTransformerCfg, OffsetCfg
from isaaclab.sim.spawners.from_files import spawn_from_usd
from isaaclab.sim.utils import clone
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.configclass import configclass
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp as mdp2_mdp

from isaaclab_arena.assets.register import register_asset
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.embodiments.droid.actions import BinaryJointPositionZeroToOneAction
from isaaclab_arena.embodiments.droid.observations import (
    _DROID_NEWTON_GRIPPER_CLOSE_RAD,
    _DROID_PHYSX_GRIPPER_CLOSE_RAD,
    arm_joint_pos,
    ee_pos,
    ee_quat,
    gripper_pos,
    newton_gripper_pos,
)
from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
from isaaclab_arena.embodiments.gripper import RobotiqGripper
from isaaclab_arena.embodiments.robot_on_stand_utils import RobotPrimSpec, StandPrimSpec, compose_on_stand_usd
from isaaclab_arena.mdp2 import embodiment_terms
from isaaclab_arena.relations.collision_mode import CollisionMode
from isaaclab_arena.terms.articulations import reset_joints_with_gaussian_offset
from isaaclab_arena.utils.bounding_box import AxisAlignedBoundingBox
from isaaclab_arena.utils.cameras import ArenaCameraCfg
from isaaclab_arena.utils.configclass import combine_configclass_instances
from isaaclab_arena.utils.physics_backend import PhysicsBackend
from isaaclab_arena.utils.pose import Pose

if TYPE_CHECKING:
    import trimesh

_DROID_ROBOT_PRIM = RobotPrimSpec(
    robot_usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/robot_library/droid/franka_robotiq_2f_85_flattened_v2.usd",
    root_prim_path="/panda",
    robot_base_prim_name="panda_link0",
    stand_prim_name="stand_instanceable",
)
"""DROID robot USD and prim layout for the on-stand compose.

The Robotiq 2F-85 gripper in this USD authors its collision schemas on its meshes rather than on Xform groups, so
Newton creates the gripper's shapes and PhysX applies the masses authored on the gripper meshes.
"""
_DROID_STAND_PRIM = StandPrimSpec(
    stand_usd_path=(
        f"{ISAACLAB_NUCLEUS_DIR}/Arena/assets/object_library/srl_robolab_assets/robots/franka_stand_grey.usda"
    ),
    ref_prim_path="/World/franka_table",
    payload_child_name="franka_table",
    footprint_translate_xyz=(-0.05, 0.0, 0.0),
    stand_default_footprint_xy_m=(1.08, 0.91032),
    stand_default_height=1.35,
)
_DROID_JOINT_NAMES = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
    "finger_joint",
    "right_outer_knuckle_joint",
    "right_inner_finger_joint",
    "right_inner_finger_knuckle_joint",
    "left_inner_finger_knuckle_joint",
    "left_inner_finger_joint",
)
_ARM_JOINTS = "panda_joint.*"
_DROID_GRIPPER_EFFORT_LIMIT = 1.0
"""Effort limit in N·m for the driven Robotiq finger joint on both physics backends."""

_DROID_NEWTON_GRIPPER_MIMIC_SIGNS = {
    "finger_joint": 1.0,
    "left_inner_finger_joint": -1.0,
    "left_inner_finger_knuckle_joint": -1.0,
    "right_outer_knuckle_joint": 1.0,
    "right_inner_finger_joint": 1.0,
    "right_inner_finger_knuckle_joint": -1.0,
}


class DroidEmbodimentBase(EmbodimentBase, ABC):
    """Abstract base class for DROID embodiments (https://droid-dataset.github.io/droid/docs/hardware-setup).

    Includes Franka with robotiq gripper and specific set of cameras.
    Subclasses must set ``self.action_config`` to a concrete action configuration.

    ``initial_pose`` / ``set_initial_pose`` set the base of the robot in world frame.
    ``stand_height_m`` sets the height of the stand mesh under the robot base link,
    which changes how far the stand extends below the root link.
    ``stand_footprint_xy_m`` sets the stand footprint dimensions in the robot-base X/Y plane.
    When manually placing the robot on floor, ``set_initial_pose`` z value and
    ``stand_height_m`` should be adjusted together to keep the bottom of stand fixed.
    ``placement_bbox_stand_only`` uses the stand footprint for ``On`` / ``NextTo`` placement
    instead of the full robot+stand USD bounds.
    """

    registry_name = "droid"
    default_arm_mode = ArmMode.SINGLE_ARM

    arm_joint_reset_noise_std: float = 0.02
    """Standard deviation in radians of the Gaussian offset applied to each arm joint at episode reset.

    Each resetting world gets a new starting pose. Rollout steps add no further noise.
    Set to zero to start each episode at the configured pose.
    """

    def __init__(
        self,
        enable_cameras: bool = False,
        initial_pose: Pose | None = None,
        initial_joint_pose: list[float] | None = None,
        concatenate_observation_terms: bool = False,
        arm_mode: ArmMode | None = None,
        stand_height_m: float = _DROID_STAND_PRIM.stand_default_height,
        stand_footprint_xy_m: tuple[float, float] | list[float] = _DROID_STAND_PRIM.stand_default_footprint_xy_m,
        placement_bbox_stand_only: bool = False,
        collision_mode: CollisionMode | str | None = None,
    ):
        super().__init__(
            enable_cameras=enable_cameras,
            initial_pose=initial_pose,
            concatenate_observation_terms=concatenate_observation_terms,
            arm_mode=arm_mode,
            collision_mode=collision_mode,
        )
        self.gripper = RobotiqGripper()
        self.stand_height_m = stand_height_m
        assert len(stand_footprint_xy_m) == 2, f"stand_footprint_xy_m must have 2 values, got {stand_footprint_xy_m!r}"
        assert all(
            value > 0.0 for value in stand_footprint_xy_m
        ), f"stand_footprint_xy_m must be positive, got {stand_footprint_xy_m}"
        self.stand_footprint_xy_m = tuple(stand_footprint_xy_m)
        self.placement_bbox_stand_only = placement_bbox_stand_only
        self.scene_config = DroidSceneCfg()
        self.scene_config.robot.spawn.usd_path = compose_on_stand_usd(
            _DROID_ROBOT_PRIM,
            _DROID_STAND_PRIM,
            stand_height_m=stand_height_m,
            stand_footprint_xy_m=self.stand_footprint_xy_m,
            output_basename="droid_franka_robotiq_v2_on_stand",
        )
        self.action_config = None
        self.camera_config = DroidCameraCfg()
        self.observation_config = DroidObservationsCfg()
        if initial_joint_pose is not None:
            self.set_initial_joint_pose(initial_joint_pose)
        self.reward_config = None
        self.mimic_env = None
        self.add_camera_variations(self.camera_config)

    def _configure_physics_backend(self, backend: PhysicsBackend) -> None:
        """Configure the DROID spawn and gripper for the selected backend."""
        if backend is PhysicsBackend.NEWTON:
            self._configure_newton_spawn()
            self._configure_newton_gripper()

    def _configure_newton_spawn(self) -> None:
        """Apply Newton-compatible robot spawning shared across DROID control modes."""
        from isaaclab_newton.sim.schemas import NewtonMaterialPropertiesCfg

        robot_cfg = self.scene_config.robot
        robot_cfg.spawn.func = spawn_newton_droid
        robot_cfg.spawn.make_uninstanceable = True
        robot_cfg.spawn.rigid_props.disable_gravity = False
        robot_cfg.spawn.physics_material = NewtonMaterialPropertiesCfg(
            static_friction=3.0,
            dynamic_friction=3.0,
            restitution=0.0,
        )

    def _configure_newton_gripper(self) -> None:
        """Drive the Robotiq motor and leave its mechanically coupled joints passive."""
        self.scene_config.robot.actuators["gripper"] = ImplicitActuatorCfg(
            joint_names_expr=["finger_joint"],
            joint_effort_limit=_DROID_GRIPPER_EFFORT_LIMIT,
            stiffness=40.0,
            damping=4.0,
            armature=0.001,
        )
        # Zero drive gains leave the followers controlled by their mimic constraints.
        self.scene_config.robot.actuators["gripper_followers"] = ImplicitActuatorCfg(
            joint_names_expr=[name for name in _DROID_NEWTON_GRIPPER_MIMIC_SIGNS if name != "finger_joint"],
            stiffness=0.0,
            damping=0.0,
            joint_effort_limit=20.0,
            armature=0.001,
        )
        self.action_config.gripper_action = BinaryJointPositionZeroToOneActionCfg(
            asset_name="robot",
            joint_names=["finger_joint"],
            open_command_expr={"finger_joint": 0.0},
            close_command_expr={"finger_joint": _DROID_NEWTON_GRIPPER_CLOSE_RAD},
        )
        self.observation_config.policy.gripper_pos = ObsTerm(func=newton_gripper_pos)

    def get_bounding_box(self) -> AxisAlignedBoundingBox:
        """Return root-relative placement bounds from the composed on-stand USD spawn.

        When ``placement_bbox_stand_only`` is True, bounds exclude the robot arm and cover
        the stand footprint only.
        """
        prim_path = _DROID_ROBOT_PRIM.stand_prim_path if self.placement_bbox_stand_only else None
        return super().get_bounding_box(prim_path=prim_path)

    def get_collision_mesh(self) -> trimesh.Trimesh:
        """Return one posed box mesh for the robot and stand."""
        from isaaclab_arena.utils.usd.helpers import extract_trimesh_from_usd_at_joint_pos

        source = self.get_placement_geometry_source()
        return extract_trimesh_from_usd_at_joint_pos(source.usd_path, source.joint_pos, source.scale)

    def set_initial_joint_pose(self, initial_joint_pose: list[float]) -> None:
        """Set the spawn and reset joint positions in articulation order."""
        expected_joint_count = len(_DROID_JOINT_NAMES)
        assert (
            len(initial_joint_pose) == expected_joint_count
        ), f"expected {expected_joint_count} joint positions, got {len(initial_joint_pose)}"
        assert self.scene_config is not None, "scene_config must be populated before setting the joint pose"
        robot = self.scene_config.robot
        assert robot is not None, "scene_config.robot must be populated before setting the joint pose"
        robot.init_state = robot.init_state.replace(joint_pos=dict(zip(_DROID_JOINT_NAMES, initial_joint_pose)))

    def get_ee_frame_name(self, arm_mode: ArmMode) -> str:
        return "ee_frame"

    def get_command_body_name(self) -> str:
        return self.action_config.arm_action.body_name

    def get_gripper_open_close_positions(self) -> tuple[float, float]:
        """Return the finger joint positions of the open and the closed gripper for the configured physics backend."""
        backend = self._configured_physics_backend
        assert backend is not None, "configure the physics backend before reading the gripper positions"
        if backend is PhysicsBackend.NEWTON:
            return 0.0, _DROID_NEWTON_GRIPPER_CLOSE_RAD
        return 0.0, _DROID_PHYSX_GRIPPER_CLOSE_RAD

    def _mdp2_joint_task_cfg(self, arm: mdp2.DirectAction) -> mdp2.TaskCfg:
        """All arm controllers share the binary DROID gripper command."""
        robot = mdp2.Entity("robot")
        open_position, close_position = self.get_gripper_open_close_positions()
        actions = {
            "arm_action": arm,
            "gripper_action": mdp2.Action(
                mdp2_mdp.binary_joint_position,
                inputs={"joint_ids": robot.joints("finger_joint")},
                outputs={"joint_pos_target": robot.joint_pos_target},
                params={
                    "open_position": open_position,
                    "close_position": close_position,
                    # As BinaryJointPositionZeroToOneAction: close above 0.5.
                    "threshold": 0.5,
                    "close_above": True,
                },
            ),
        }
        return mdp2.TaskCfg(actions=actions, observations=self._mdp2_observations(), events=self._mdp2_events())

    def get_events_cfg(self):
        """Configure the manager-based arm reset before adding any robot pose reset."""
        events = DroidEventCfg()
        events.randomize_franka_joint_state = EventTerm(
            func=reset_joints_with_gaussian_offset,
            mode="reset",
            params={
                "std": self.arm_joint_reset_noise_std,
                "asset_cfg": SceneEntityCfg("robot", joint_names=[_ARM_JOINTS]),
            },
        )
        return combine_configclass_instances("EventsCfg", events, super().get_events_cfg())

    def _mdp2_observations(self):
        """Return DROID's MDP2 observation groups: its policy observations and, with cameras, their images."""
        robot = mdp2.Entity("robot")
        gripper_base = robot.bodies("base_link")
        open_position, close_position = self.get_gripper_open_close_positions()
        policy_terms = {
            "actions": mdp2.Observation(mdp2_mdp.last_action, inputs={"actions": mdp2.last_action}),
            "robot_joint_pos": mdp2.Observation(
                mdp2_mdp.joint_pos, inputs={"joint_pos": robot.joint_pos, "joint_ids": robot.joints(".*")}
            ),
            "joint_pos": mdp2.Observation(
                mdp2_mdp.joint_pos, inputs={"joint_pos": robot.joint_pos, "joint_ids": robot.joints(_ARM_JOINTS)}
            ),
            "gripper_pos": mdp2.Observation(
                mdp2_mdp.joint_pos_normalized,
                inputs={"joint_pos": robot.joint_pos, "joint_ids": robot.joints("finger_joint")},
                params={"zero": open_position, "one": close_position},
            ),
            "eef_pos": mdp2.Observation(
                embodiment_terms.end_effector_pos_w,
                inputs={"body_link_pose_w": robot.body_link_pose_w, "body_ids": gripper_base},
            ),
            "eef_quat": mdp2.Observation(
                embodiment_terms.end_effector_quat_w,
                inputs={"body_link_pose_w": robot.body_link_pose_w, "body_ids": gripper_base},
            ),
        }
        # DROID policies consume named terms, as in DroidObservationsCfg.
        return self.get_mdp2_observation_cfg(policy_terms, concatenate=False)

    def _mdp2_events(self):
        """Reset all joints and targets to their defaults, then perturb only the arm."""
        robot = mdp2.Entity("robot")
        events = {
            "reset_robot_joints": embodiment_terms.reset_joint_pos_vel_to_default_event(robot),
            "reset_robot_joint_targets": embodiment_terms.reset_joint_targets_to_default_event(robot),
        }
        if self.arm_joint_reset_noise_std:
            events["randomize_robot_joints"] = embodiment_terms.randomize_joints_by_gaussian_offset_event(
                robot, _ARM_JOINTS, std=self.arm_joint_reset_noise_std
            )
        events.update(self.get_mdp2_root_pose_events())
        return events


@register_asset
class DroidDifferentialIKEmbodiment(DroidEmbodimentBase):
    """Embodiment for the DROID setup with differential inverse kinematics action controller.

    When ``--presets newton`` is selected, :meth:`configure_physics_backend` applies Newton-specific
    spawn, gripper, and IK overrides before the env is built.
    """

    # TODO(xyao, 2026-12-16): Add MDP2 actions once it exposes the articulation Jacobian.
    registry_name = "droid_differential_ik"

    use_relative_ik_mode: bool = True
    """Whether the arm action takes pose deltas instead of absolute pose targets."""

    arm_action_scale: float = 0.5
    """Scale applied to arm actions."""

    def __init__(
        self,
        enable_cameras: bool = False,
        initial_pose: Pose | None = None,
        initial_joint_pose: list[float] | None = None,
        concatenate_observation_terms: bool = False,
        arm_mode: ArmMode | None = None,
        stand_height_m: float = _DROID_STAND_PRIM.stand_default_height,
        stand_footprint_xy_m: tuple[float, float] | list[float] = _DROID_STAND_PRIM.stand_default_footprint_xy_m,
        placement_bbox_stand_only: bool = False,
        collision_mode: CollisionMode | str | None = None,
    ):
        super().__init__(
            enable_cameras=enable_cameras,
            initial_pose=initial_pose,
            initial_joint_pose=initial_joint_pose,
            concatenate_observation_terms=concatenate_observation_terms,
            arm_mode=arm_mode,
            stand_height_m=stand_height_m,
            stand_footprint_xy_m=stand_footprint_xy_m,
            placement_bbox_stand_only=placement_bbox_stand_only,
            collision_mode=collision_mode,
        )
        self.action_config = DroidDifferentialIKActionsCfg()
        self.action_config.arm_action.controller.use_relative_mode = self.use_relative_ik_mode
        self.action_config.arm_action.scale = self.arm_action_scale

    def _configure_physics_backend(self, backend: PhysicsBackend) -> None:
        """Apply shared Newton spawn setup, then diff-IK-specific Newton tuning."""
        super()._configure_physics_backend(backend)
        if backend is PhysicsBackend.NEWTON:
            self._configure_newton_diff_ik()

    def _configure_newton_diff_ik(self) -> None:
        """Apply Newton-specific differential-IK configuration."""
        self.action_config.arm_action.controller = DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=self.use_relative_ik_mode,
            ik_method="adaptive_dls",
            joint_limit_avoidance_gain=0.10,
            joint_limit_avoidance_margin=0.35,
        )


@register_asset
class DroidAbsoluteDifferentialIKEmbodiment(DroidDifferentialIKEmbodiment):
    """DROID differential IK accepting unscaled root-relative XYZ/XYZW pose targets."""

    registry_name = "droid_abs_ik"
    use_relative_ik_mode = False
    arm_action_scale = 1.0


@register_asset
class DroidRelativeJointPositionEmbodiment(DroidEmbodimentBase):
    """Embodiment for the DROID setup with relative joint position action controller."""

    registry_name = "droid_rel_joint_pos"

    arm_action_scale: float = 0.5
    """Scale applied to arm joint displacements."""

    def __init__(
        self,
        enable_cameras: bool = False,
        initial_pose: Pose | None = None,
        initial_joint_pose: list[float] | None = None,
        concatenate_observation_terms: bool = False,
        arm_mode: ArmMode | None = None,
        stand_height_m: float = _DROID_STAND_PRIM.stand_default_height,
        stand_footprint_xy_m: tuple[float, float] | list[float] = _DROID_STAND_PRIM.stand_default_footprint_xy_m,
        placement_bbox_stand_only: bool = False,
        collision_mode: CollisionMode | str | None = None,
    ):
        super().__init__(
            enable_cameras=enable_cameras,
            initial_pose=initial_pose,
            initial_joint_pose=initial_joint_pose,
            concatenate_observation_terms=concatenate_observation_terms,
            arm_mode=arm_mode,
            stand_height_m=stand_height_m,
            stand_footprint_xy_m=stand_footprint_xy_m,
            placement_bbox_stand_only=placement_bbox_stand_only,
            collision_mode=collision_mode,
        )
        self.action_config = DroidRelativeJointPositionActionsCfg()
        self.action_config.arm_action.scale = self.arm_action_scale

    def get_mdp2_task_cfg(self) -> mdp2.TaskCfg:
        """Apply the scaled displacement to the current arm position at each physics step."""
        robot = mdp2.Entity("robot")
        return self._mdp2_joint_task_cfg(
            mdp2.DirectAction(
                robot.joint_pos_target,
                subset=robot.joints(_ARM_JOINTS),
                scale=self.arm_action_scale,
                offset=robot.joint_pos,
            )
        )


@register_asset
class DroidAbsoluteJointPositionEmbodiment(DroidEmbodimentBase):
    """Embodiment for the DROID setup with absolute joint position actions."""

    registry_name = "droid_abs_joint_pos"
    tags = ["embodiment", "default"]

    def __init__(
        self,
        enable_cameras: bool = False,
        initial_pose: Pose | None = None,
        initial_joint_pose: list[float] | None = None,
        concatenate_observation_terms: bool = False,
        arm_mode: ArmMode | None = None,
        stand_height_m: float = _DROID_STAND_PRIM.stand_default_height,
        stand_footprint_xy_m: tuple[float, float] | list[float] = _DROID_STAND_PRIM.stand_default_footprint_xy_m,
        placement_bbox_stand_only: bool = False,
        collision_mode: CollisionMode | str | None = None,
    ):
        super().__init__(
            enable_cameras=enable_cameras,
            initial_pose=initial_pose,
            initial_joint_pose=initial_joint_pose,
            concatenate_observation_terms=concatenate_observation_terms,
            arm_mode=arm_mode,
            stand_height_m=stand_height_m,
            stand_footprint_xy_m=stand_footprint_xy_m,
            placement_bbox_stand_only=placement_bbox_stand_only,
            collision_mode=collision_mode,
        )
        self.action_config = DroidAbsoluteJointPositionActionsCfg()

    def get_mdp2_task_cfg(self) -> mdp2.TaskCfg:
        """Read the seven arm targets first, then close the gripper if the last command exceeds 0.5."""
        robot = mdp2.Entity("robot")
        return self._mdp2_joint_task_cfg(mdp2.DirectAction(robot.joint_pos_target, subset=robot.joints(_ARM_JOINTS)))


@configclass
class DroidSceneCfg:
    """Additions to the scene configuration coming from the Droid embodiment.

    The robot USD path is overwritten at embodiment construction via
    ``compose_on_stand_usd`` (cached local robot+stand assembly).
    """

    # The robot (stand is baked into the local on-stand USD, not a separate prim).
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=_DROID_ROBOT_PRIM.robot_usd_path,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=64,
                solver_velocity_iteration_count=0,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0, 0, 0),
            rot=(0, 0, 0, 1),
            joint_pos={
                "panda_joint1": 0.0,
                "panda_joint2": -1 / 5 * torch.pi,
                "panda_joint3": 0.0,
                "panda_joint4": -4 / 5 * torch.pi,
                "panda_joint5": 0.0,
                "panda_joint6": 3 / 5 * torch.pi,
                "panda_joint7": 0,
                "finger_joint": 0.0,
                "right_outer.*": 0.0,
                "left_inner.*": 0.0,
                "right_inner.*": 0.0,
            },
        ),
        soft_joint_pos_limit_factor=1,
        actuators={
            "panda_shoulder": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[1-4]"],
                joint_effort_limit=87.0,
                actuator_velocity_limit=2.175,
                stiffness=400.0,
                damping=80.0,
            ),
            "panda_forearm": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[5-7]"],
                joint_effort_limit=12.0,
                actuator_velocity_limit=2.61,
                stiffness=400.0,
                damping=80.0,
            ),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=["finger_joint"],
                joint_effort_limit=_DROID_GRIPPER_EFFORT_LIMIT,
                stiffness=None,
                damping=None,
                actuator_velocity_limit=5.0,
            ),
        },
    )

    ee_frame: FrameTransformerCfg = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                # Offset along +x (the gripper approach axis) from Robotiq base_link to the grasp
                # point — the midpoint between the two finger pads when the gripper is open. Measured
                # in the DROID USD: first estimated visually in Isaac Sim (cube placed between the
                # fingers), then refined from the finger bounding boxes. In this flattened USD,
                # left_inner_finger and right_inner_finger also originate at base_link when open, so
                # the finger-pad frames below reuse the same +x. As the fingers close, the true grasp
                # point moves a negligible amount further along +x.
                prim_path="{ENV_REGEX_NS}/Robot/Gripper/Robotiq_2F_85/base_link",
                name="end_effector",
                offset=OffsetCfg(
                    pos=(0.131, 0.0, 0.0),
                ),
            ),
            # ±y offset to each finger pad from its finger frame (left_inner_finger /
            # right_inner_finger), from the same USD bounding boxes as above.
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/Gripper/Robotiq_2F_85/right_inner_finger",
                name="tool_rightfinger",
                offset=OffsetCfg(
                    pos=(0.131, -0.0414, 0.0),
                ),
            ),
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/Gripper/Robotiq_2F_85/left_inner_finger",
                name="tool_leftfinger",
                offset=OffsetCfg(
                    pos=(0.131, 0.0417, 0.0),
                ),
            ),
        ],
    )

    def __post_init__(self):
        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        self.ee_frame.visualizer_cfg = marker_cfg


@configclass
class BinaryJointPositionZeroToOneActionCfg(BinaryJointPositionActionCfg):
    """Configuration for the binary joint position action term.

    See :class:`BinaryJointPositionAction` for more details.
    """

    class_type = BinaryJointPositionZeroToOneAction


_DROID_DEFAULT_GRIPPER_ACTION_CFG = BinaryJointPositionZeroToOneActionCfg(
    asset_name="robot",
    joint_names=["finger_joint"],
    open_command_expr={"finger_joint": 0.0},
    close_command_expr={"finger_joint": _DROID_PHYSX_GRIPPER_CLOSE_RAD},
)


@configclass
class DroidDifferentialIKActionsCfg:
    """Action specifications for the MDP."""

    arm_action: ActionTermCfg = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        body_name="base_link",
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
        scale=0.5,
    )

    gripper_action: ActionTermCfg = _DROID_DEFAULT_GRIPPER_ACTION_CFG.copy()


@configclass
class DroidRelativeJointPositionActionsCfg:
    """Action specifications for the MDP."""

    arm_action: ActionTermCfg = RelativeJointPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        use_zero_offset=True,  # increment around current joint pos
        scale=0.5,
    )
    gripper_action: ActionTermCfg = _DROID_DEFAULT_GRIPPER_ACTION_CFG.copy()


@configclass
class DroidAbsoluteJointPositionActionsCfg:
    """Absolute joint position actions."""

    arm_action: ActionTermCfg = JointPositionActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        preserve_order=True,
        use_default_offset=False,
    )

    gripper_action: ActionTermCfg = _DROID_DEFAULT_GRIPPER_ACTION_CFG.copy()


@configclass
class DroidObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group with state values."""

        actions = ObsTerm(func=mdp_isaac_lab.last_action)
        robot_joint_pos = ObsTerm(func=mdp_isaac_lab.joint_pos, params={"asset_cfg": SceneEntityCfg("robot")})

        joint_pos = ObsTerm(func=arm_joint_pos)
        gripper_pos = ObsTerm(func=gripper_pos)
        eef_pos = ObsTerm(func=ee_pos)
        eef_quat = ObsTerm(func=ee_quat)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class DroidEventCfg:
    """Manager-based DROID reset events."""

    randomize_franka_joint_state: EventTerm | None = None


@configclass
class DroidCameraCfg(ArenaCameraCfg):
    """Configuration for cameras. DROID cameras are mounted with pre-set poses."""

    external_camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_link0/external_camera",
        height=720,
        width=1280,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=2.1,
            focus_distance=28.0,
            horizontal_aperture=5.376,
            vertical_aperture=3.024,
        ),
        offset=CameraCfg.OffsetCfg(pos=(0.05, 0.57, 0.66), rot=(-0.195, 0.399, 0.805, -0.393), convention="opengl"),
    )
    external_camera_2: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_link0/external_camera_2",
        height=720,
        width=1280,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=2.1,
            focus_distance=28.0,
            horizontal_aperture=5.376,
            vertical_aperture=3.024,
        ),
        offset=CameraCfg.OffsetCfg(pos=(0.05, -0.57, 0.66), rot=(0.399, -0.195, -0.393, 0.805), convention="opengl"),
    )
    wrist_camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Gripper/Robotiq_2F_85/base_link/wrist_camera",
        height=720,
        width=1280,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=2.8,
            focus_distance=28.0,
            horizontal_aperture=5.376,
            vertical_aperture=3.024,
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.011, -0.031, -0.074), rot=(0.570, 0.576, -0.409, -0.420), convention="opengl"
        ),
    )


@clone
def spawn_newton_droid(
    prim_path: str,
    spawner_cfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
):
    """Spawn DROID from USD and apply Newton-specific rigid-body and collision setup."""
    from isaaclab.sim import schemas
    from isaaclab_newton.sim.schemas import MujocoCollisionCfg, MujocoRigidBodyPropertiesCfg
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    prim = spawn_from_usd.__wrapped__(
        prim_path,
        spawner_cfg,
        translation=translation,
        orientation=orientation,
        **kwargs,
    )
    schemas.modify_rigid_body_properties(
        prim_path,
        MujocoRigidBodyPropertiesCfg(gravcomp=1.0),
        prim.GetStage(),
    )
    # Convex pads provide stable contact patches for the shared Newton Robotiq gripper.
    pad_count = 0
    for child in Usd.PrimRange(prim):
        if child.IsA(UsdGeom.Mesh) and "fingertipsstep" in child.GetName():
            UsdPhysics.MeshCollisionAPI.Apply(child).CreateApproximationAttr().Set("convexHull")
            pad_count += 1
    assert pad_count == 2, f"Expected two DROID fingertip meshes, found {pad_count}"
    schemas.apply_collision_properties(
        f"{prim.GetPath()}/Gripper/.*",
        [MujocoCollisionCfg(priority=2, condim=4, solref=(0.002, 1.0), solimp=(0.95, 0.99, 0.001, 0.5, 2.0))],
    )
    joints = {child.GetName(): child for child in Usd.PrimRange(prim) if child.IsA(UsdPhysics.RevoluteJoint)}
    # Author native couplings explicitly: the USD's PhysX mimic defaults are too
    # compliant for the Robotiq linkage under contact loads. Only finger_joint is driven.
    for name, sign in _DROID_NEWTON_GRIPPER_MIMIC_SIGNS.items():
        if name == "finger_joint":
            continue
        joint = joints[name]
        joint.AddAppliedSchema("NewtonMimicAPI")
        joint.CreateRelationship("newton:mimicJoint").SetTargets([joints["finger_joint"].GetPath()])
        joint.CreateAttribute("newton:mimicCoef0", Sdf.ValueTypeNames.Float).Set(0.0)
        joint.CreateAttribute("newton:mimicCoef1", Sdf.ValueTypeNames.Float).Set(sign)
        joint.AddAppliedSchema("MjcEqualityJointAPI")
        joint.CreateAttribute("mjc:solref", Sdf.ValueTypeNames.DoubleArray).Set([0.002, 1.0])
        joint.CreateAttribute("mjc:solimp", Sdf.ValueTypeNames.DoubleArray).Set([0.99, 0.999, 0.001, 0.5, 2.0])
    return prim
