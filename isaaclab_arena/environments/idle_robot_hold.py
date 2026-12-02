# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Keep the robots of idle environments where they are at the joint level."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import warp as wp

if TYPE_CHECKING:
    from isaaclab.managers import ActionManager
    from isaaclab.scene import InteractiveScene


class IdleRobotHold:
    """Holds the robots of idle environments at the joint positions they had when they went idle.

    Every action term ends by writing joint targets, so ``apply`` runs after the action manager applied a
    physics substep's actions and rewrites the idle environments' joint position targets with the stored
    positions and zeroes their joint velocity targets. Effort targets are left to the action terms. The
    articulations held are those an action term commands, whatever the term type, so idle environments
    hold the same way for every policy and the policy only needs to skip inference for them.

    Args:
        scene: Scene that owns the articulations.
        action_manager: Action manager whose terms name the commanded articulations.
        num_envs: Number of environments.
        device: Device of the joint buffers.
    """

    def __init__(self, scene: InteractiveScene, action_manager: ActionManager, num_envs: int, device: str) -> None:
        asset_names = sorted({action_manager.get_term(name).cfg.asset_name for name in action_manager.active_terms})
        self._articulations = [scene.articulations[name] for name in asset_names if name in scene.articulations]
        self._idle_mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._idle_env_mask_wp: wp.array | None = None
        self._held_joint_pos = [
            torch.zeros(num_envs, articulation.num_joints, device=device) for articulation in self._articulations
        ]
        self._zero_joint_vel = [torch.zeros_like(joint_pos) for joint_pos in self._held_joint_pos]

    @property
    def idle_mask(self) -> torch.Tensor:
        """Environments currently held, shape (num_envs,)."""
        return self._idle_mask

    def update(self, active_episode_mask: torch.Tensor) -> None:
        """Hold the environments that just became idle at their current joints and release the active ones.

        Args:
            active_episode_mask: Environments assigned an episode, shape (num_envs,); the others are idle.
        """
        newly_idle = ~active_episode_mask & ~self._idle_mask
        if bool(newly_idle.any()):
            for articulation, held_joint_pos in zip(self._articulations, self._held_joint_pos):
                held_joint_pos[newly_idle] = articulation.data.joint_pos.torch[newly_idle]
        self._idle_mask = ~active_episode_mask
        if bool(self._idle_mask.any()):
            self._idle_env_mask_wp = wp.from_torch(self._idle_mask.contiguous(), dtype=wp.bool)
        else:
            self._idle_env_mask_wp = None

    def apply(self) -> None:
        """Rewrite the held environments' joint targets; a no-op while no environment is idle."""
        if self._idle_env_mask_wp is None:
            return
        for articulation, held_joint_pos, zero_joint_vel in zip(
            self._articulations, self._held_joint_pos, self._zero_joint_vel
        ):
            command = articulation.actuators.target_command
            command.set_position_mask(value=held_joint_pos, env_mask=self._idle_env_mask_wp)
            command.set_velocity_mask(value=zero_joint_vel, env_mask=self._idle_env_mask_wp)
