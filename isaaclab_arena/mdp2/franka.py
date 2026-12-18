# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Lab MDP2 control and policy inputs for Franka."""

import torch

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab_arena.mdp2 import embodiment_terms


def joint_action(scale: float, offsets: dict[str, float]) -> mdp2.Action:
    """Apply the per-joint offsets the policy was trained with."""
    robot = mdp2.Entity("robot")
    return mdp2.Action(
        embodiment_terms.offset_joint_position,
        inputs={"joint_ids": robot.joints("panda_joint.*")},
        outputs={"joint_pos_target": robot.joint_pos_target},
        params={"scale": scale, "offsets": tuple(offsets.items())},
    )


def actions(arm: mdp2.Action) -> dict[str, mdp2.Action]:
    """Pair either arm controller with the signed binary gripper."""
    robot = mdp2.Entity("robot")
    return {
        "arm_action": arm,
        "gripper_action": mdp2.Action(
            embodiment_terms.signed_gripper,
            inputs={"joint_ids": robot.joints("panda_finger.*")},
            outputs={"joint_pos_target": robot.joint_pos_target},
            params={"open_position": 0.04, "close_position": 0.0},
        ),
    }


def _gripper_pos(joint_pos: torch.Tensor) -> torch.Tensor:
    return torch.stack((joint_pos[:, -1], -joint_pos[:, -2]), dim=-1)


def observations(embodiment) -> dict[str, mdp2.ObservationGroup]:
    """Match Franka's relative joints, environment-frame tool pose and signed finger positions."""
    robot = mdp2.Entity("robot")
    hand = {"body_link_pose_w": robot.body_link_pose_w, "body_ids": robot.bodies("panda_hand")}
    terms = {"actions": mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action})}
    for name, term in (("joint_pos", mdp.joint_pos_rel), ("joint_vel", mdp.joint_vel_rel)):
        default = "default_" + name
        terms[name] = mdp2.Observation(
            term, inputs={name: getattr(robot, name), default: getattr(robot, default), "joint_ids": robot.joints(".*")}
        )
    terms["eef_pos"] = mdp2.Observation(
        embodiment_terms.end_effector_pos_e,
        inputs={**hand, "env_origins": mdp2.Entity("scene").env_origins},
        params={"offset_z": embodiment.scene_config.ee_frame.target_frames[0].offset.pos[2]},
    )
    terms["eef_quat"] = mdp2.Observation(embodiment_terms.end_effector_quat_w, inputs=hand)
    terms["gripper_pos"] = mdp2.Observation(
        mdp2.Term(torch=_gripper_pos, shape=("worlds", 2)), inputs={"joint_pos": robot.joint_pos}
    )
    return embodiment_terms.policy_observations(embodiment, terms)
