# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Apply Isaac Lab's differential IK controller to MDP2 pose actions."""

import torch

from isaaclab.controllers import DifferentialIKController
from isaaclab.utils import math as math_utils
from isaaclab_experimental import mdp2


def _init_ik(ctx: mdp2.TermContext, *, cfg) -> None:
    """Bind the controller to the arm joints and the link that carries the tool."""
    robot = ctx.entity("joint_pos")
    hand = ctx.inputs["body_ids"].item()
    joints = ctx.inputs["joint_ids"]
    device = ctx.inputs["joint_pos"].device
    controller = DifferentialIKController(cfg.controller, ctx.num_worlds, device)
    if cfg.controller.joint_limit_avoidance_gain:
        limits = robot.data.soft_joint_pos_limits.torch[0, joints]
        controller.set_joint_pos_limits(limits[:, 0].clone(), limits[:, 1].clone())
    ctx.cache.update(
        robot=robot,
        controller=controller,
        hand=hand,
        # A fixed root has no Jacobian row. A floating base adds columns before the arm joints.
        row=hand - int(robot.is_fixed_base),
        columns=joints + robot.num_base_dofs,
    )
    if cfg.body_offset is not None:
        ctx.cache["t_H_T"] = torch.tensor(cfg.body_offset.pos, device=device).expand(ctx.num_worlds, 3)
        ctx.cache["q_H_T"] = torch.tensor(cfg.body_offset.rot, device=device).expand(ctx.num_worlds, 4)


def _apply_ik(
    action,
    mask,
    joint_pos,
    joint_ids,
    root_link_pose_w,
    body_link_pose_w,
    episode_length,
    joint_pos_target,
    command_step,
    command_origin,
    cache,
    *,
    cfg,
) -> None:
    """Hold one pose command over all the physics steps of a control step."""
    T_W_H = body_link_pose_w[:, cache["hand"]]
    t_B_H, q_B_H = math_utils.subtract_frame_transforms(
        root_link_pose_w[:, :3], root_link_pose_w[:, 3:], T_W_H[:, :3], T_W_H[:, 3:]
    )
    # The scene has no Jacobian field yet. Read the public articulation data after each physics update.
    J_W = cache["robot"].data.body_link_jacobian_w.torch[:, cache["row"]][:, :, cache["columns"]]
    R_B_W = math_utils.matrix_from_quat(math_utils.quat_inv(root_link_pose_w[:, 3:]))
    linear = R_B_W @ J_W[:, :3]
    angular = R_B_W @ J_W[:, 3:]
    if cfg.body_offset is None:
        t_B_T, q_B_T = t_B_H, q_B_H
    else:
        t_B_T, q_B_T = math_utils.combine_frame_transforms(t_B_H, q_B_H, cache["t_H_T"], cache["q_H_T"])
        linear += torch.linalg.cross(angular, (t_B_T - t_B_H).unsqueeze(-1), dim=1)

    # Reapplying a relative displacement at every physics step would multiply the requested motion.
    first = command_step != episode_length
    command_origin.copy_(torch.where(first[:, None], torch.cat((t_B_T, q_B_T), dim=1), command_origin))
    command_step.copy_(episode_length)
    controller = cache["controller"]
    controller.set_command(action * cfg.scale, command_origin[:, :3], command_origin[:, 3:])
    targets = controller.compute(t_B_T, q_B_T, torch.cat((linear, angular), dim=1), joint_pos[:, joint_ids])
    if mask is not None:
        targets = torch.where(mask[:, None], targets, joint_pos_target[:, joint_ids])
    joint_pos_target[:, joint_ids] = targets


def _pose_term(width: int) -> mdp2.Term:
    # The controller reads the live Jacobian and solves a linear system outside Lab's CUDA graphs.
    return mdp2.Term(
        init=_init_ik,
        torch=_apply_ik,
        shape=("worlds", width),
        state={"command_step": mdp2.State(initial=-1), "command_origin": mdp2.State(("worlds", 7))},
        capturable=False,
    )


relative_pose = _pose_term(6)
absolute_pose = _pose_term(7)


def pose_action(cfg) -> mdp2.Action:
    """Use the embodiment's controller, tool offset and arm joints for pose control."""
    assert (
        cfg.controller.command_type == "pose" and cfg.clip is None and isinstance(cfg.scale, (int, float))
    ), "MDP2 differential IK requires a pose command with scalar scale and no clipping"
    robot = mdp2.Entity(cfg.asset_name)
    return mdp2.Action(
        relative_pose if cfg.controller.use_relative_mode else absolute_pose,
        inputs={
            "joint_pos": robot.joint_pos,
            "joint_ids": robot.joints(*cfg.joint_names),
            "body_ids": robot.bodies(cfg.body_name),
            "root_link_pose_w": robot.root_link_pose_w,
            "body_link_pose_w": robot.body_link_pose_w,
            "episode_length": mdp2.episode_length,
        },
        outputs={"joint_pos_target": robot.joint_pos_target},
        params={"cfg": cfg},
    )
