# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Commanded lift evaluation for the Franka policy trained in Arena."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.utils.math import subtract_frame_transforms
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp
from isaaclab_experimental.mdp2.mdp.commands import uniform_pose_command

from isaaclab_arena.mdp2.task_configs import evaluation_task, object_dropped

if TYPE_CHECKING:
    from isaaclab_arena.tasks.reinforcement_learning.lift_object_task import LiftObjectTaskRL


def _object_position(robot_pose_w, object_pose_w):
    t_R_O, _ = subtract_frame_transforms(robot_pose_w[:, :3], robot_pose_w[:, 3:7], object_pose_w[:, :3])
    return t_R_O


def _at_goal(robot_pose_w, object_pose_w, command, *, tolerance: float):
    error = _object_position(robot_pose_w, object_pose_w) - command[:, :3]
    return (torch.linalg.vector_norm(error, dim=1) < tolerance).float()


def commanded_lift_task(task: LiftObjectTaskRL) -> mdp2.TaskCfg:
    """Sample a goal in the robot base frame and expose the trained policy's ten task inputs."""
    robot = mdp2.Entity(task.embodiment.get_scene_key())
    obj = mdp2.Entity(task.lift_object.name)
    cfg = evaluation_task(
        task.episode_length_s,
        lift_object=mdp2.sequence(object_at_commanded_position=mdp2.Milestone(mdp2.quantities.at_goal)),
    )
    fixed = (0.0, 0.0)
    cfg.commands["object_pose"] = mdp2.Command(
        uniform_pose_command,
        params={
            "pose_range": (task.target_x_range, task.target_y_range, task.target_z_range, fixed, fixed, fixed),
            "make_quat_unique": False,
        },
        resampling_time_range=(5.0, 5.0),
    )
    poses = {"robot_pose_w": robot.root_link_pose_w, "object_pose_w": obj.root_link_pose_w}
    command = mdp2.commands.object_pose
    cfg.quantities["at_goal"] = mdp2.Quantity(
        mdp2.Term(torch=_at_goal),
        inputs={**poses, "command": command},
        params={"tolerance": task.goal_position_tolerance},
    )
    cfg.terminations["object_dropped"] = object_dropped(obj, task.background_scene.object_min_z)
    # Re-read the object pose during observation so an auto-reset returns the next
    # layout paired with the new command, without a stale terminal observation.
    cfg.observations["task_obs"] = mdp2.ObservationGroup(
        terms={
            "target_object_position": mdp2.Observation(mdp.generated_commands, inputs={"command": command}),
            "object_position": mdp2.Observation(mdp2.Term(torch=_object_position, shape=("worlds", 3)), inputs=poses),
        },
        concatenate=True,
    )
    return cfg
