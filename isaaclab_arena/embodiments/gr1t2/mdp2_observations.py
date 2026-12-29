# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""MDP2 observations for GR1 joint-position policies."""

import torch

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab_arena.mdp2 import embodiment_terms


def _hand_position(body_link_pose_w: torch.Tensor, body_ids: torch.Tensor, env_origins: torch.Tensor) -> torch.Tensor:
    return body_link_pose_w[:, body_ids][:, 0, :3] - env_origins


def observations(embodiment) -> dict[str, mdp2.ObservationGroup]:
    """Report root and hand positions relative to each environment's origin."""
    robot = mdp2.Entity("robot")

    def positions(*patterns):
        return mdp2.Observation(
            mdp.joint_pos, inputs={"joint_pos": robot.joint_pos, "joint_ids": robot.joints(*patterns)}
        )

    terms = {
        "actions": mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action}),
        "robot_joint_pos": positions(".*"),
        "robot_root_pos": mdp2.Observation(
            mdp.root_pos_w,
            inputs={"root_link_pose_w": robot.root_link_pose_w, "env_origins": mdp2.Entity("scene").env_origins},
        ),
        "robot_root_rot": mdp2.Observation(
            mdp.root_quat_w,
            inputs={"root_link_pose_w": robot.root_link_pose_w},
            params={"make_quat_unique": False},
        ),
    }
    for side in ("left", "right"):
        hand = {"body_link_pose_w": robot.body_link_pose_w, "body_ids": robot.bodies(f"{side}_hand_roll_link")}
        terms[f"{side}_eef_pos"] = mdp2.Observation(
            mdp2.Term(torch=_hand_position, shape=("worlds", 3)),
            inputs={**hand, "env_origins": mdp2.Entity("scene").env_origins},
        )
        terms[f"{side}_eef_quat"] = mdp2.Observation(embodiment_terms.end_effector_quat_w, inputs=hand)
    terms["hand_joint_state"] = positions("R_.*", "L_.*")
    terms["head_joint_state"] = positions("head_pitch_joint", "head_roll_joint", "head_yaw_joint")
    return embodiment.get_mdp2_observation_cfg(terms, concatenate=embodiment.concatenate_observation_terms)
