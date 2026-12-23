# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""MDP2 observations for GR1 joint-position policies."""

import torch

from isaaclab.utils.math import quat_apply
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp

from isaaclab_arena.mdp2 import embodiment_terms


def _init_link_state(ctx: mdp2.TermContext) -> None:
    robot = ctx.entity("body_link_pose_w")
    ctx.cache["t_B_C"] = robot.data.body_com_pos_b.torch


def _link_state(body_link_pose_w: torch.Tensor, body_com_vel_w: torch.Tensor, cache: dict) -> torch.Tensor:
    # Lab publishes velocity at the center of mass C. The GR1 observation expects
    # the velocity at the link origin B, so subtract the contribution from rotation.
    t_B_C_in_W = quat_apply(body_link_pose_w[..., 3:7], cache["t_B_C"])
    omega_W = body_com_vel_w[..., 3:]
    velocity_W = body_com_vel_w[..., :3] - torch.linalg.cross(omega_W, t_B_C_in_W)
    return torch.cat((body_link_pose_w, velocity_W, omega_W), dim=-1)


def _hand_position(body_link_pose_w: torch.Tensor, body_ids: torch.Tensor, env_origins: torch.Tensor) -> torch.Tensor:
    return body_link_pose_w[:, body_ids][:, 0, :3] - env_origins


def observations(embodiment) -> dict[str, mdp2.ObservationGroup]:
    """Keep links in world coordinates and root and hand positions relative to each environment's origin."""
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
        "robot_links_state": mdp2.Observation(
            mdp2.Term(init=_init_link_state, torch=_link_state, shape=("worlds", "bodies", 13)),
            inputs={"body_link_pose_w": robot.body_link_pose_w, "body_com_vel_w": robot.body_com_vel_w},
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
