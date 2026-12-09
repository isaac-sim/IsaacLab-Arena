# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tracked events for the cube-into-bowl-v1 scene."""

import math
import torch

from isaaclab.managers import TerminationTermCfg

from isaaclab_arena.progress_tracking.tracked_event_cfg import TrackedEventCfg
from isaaclab_arena.tasks.predicates.spatial import tilt_axis_aligned

CUBE = "pick_up_object"
BOWL = "destination_location"
TABLE = "table"

BOWL_UPRIGHT_DEG = 15.0
BOWL_TIPPED_DEG = 25.0
BOWL_TIPPED_STEPS = 2
CUBE_LIFT_HEIGHT_M = 0.116
CUBE_LIFT_STEPS = 4
CUBE_LOW_MIN_HEIGHT_M = 0.021
CUBE_LOW_MAX_HEIGHT_M = 0.064
CUBE_BOWL_XY_DISTANCE_M = 0.12
CUBE_LOW_STEPS = 2


def _bowl_tilt_conditions(env) -> tuple[torch.Tensor, torch.Tensor]:
    upright = tilt_axis_aligned(env, BOWL, TABLE, math.radians(BOWL_UPRIGHT_DEG))
    tipped = ~tilt_axis_aligned(env, BOWL, TABLE, math.radians(BOWL_TIPPED_DEG))
    return upright, tipped


def _cube_height_and_distance_conditions(env) -> tuple[torch.Tensor, torch.Tensor]:
    world = env.arena_world
    t_W_C = world.get_position_w(CUBE)
    t_W_T = world.get_position_w(TABLE)
    t_W_B = world.get_position_w(BOWL)
    cube_height_above_table = t_W_C[:, 2] - t_W_T[:, 2]
    cube_bowl_xy_distance = torch.linalg.vector_norm(t_W_C[:, :2] - t_W_B[:, :2], dim=1)
    lifted = cube_height_above_table > CUBE_LIFT_HEIGHT_M
    low = (cube_height_above_table >= CUBE_LOW_MIN_HEIGHT_M) & (cube_height_above_table <= CUBE_LOW_MAX_HEIGHT_M)
    far = cube_bowl_xy_distance > CUBE_BOWL_XY_DISTANCE_M
    return lifted, low & far


class _EventAfterArming:
    """Emit a pulse after the arming condition and the event condition each hold for their required steps."""

    def __init__(self, cfg, env):
        self._last_step = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        self._armed = torch.zeros_like(self._last_step, dtype=torch.bool)
        self._arming_streak = torch.zeros_like(self._last_step)
        self._event_streak = torch.zeros_like(self._last_step)

    def __call__(self, env, *, conditions, arming_steps: int, event_steps: int) -> torch.Tensor:
        arming_condition, event_condition = conditions(env)
        episode_step = env.episode_length_buf
        # A reset restarts the episode step counter for just the affected environments.
        same_episode = episode_step == self._last_step + 1
        armed = self._armed & same_episode
        arming_streak = torch.where(same_episode, self._arming_streak, 0)
        event_streak = torch.where(same_episode, self._event_streak, 0)

        # After a pulse, the next sample can already be the first sample of a new
        # arming streak, even while the tracker is clearing its completed event.
        self._arming_streak = torch.where(~armed & arming_condition, arming_streak + 1, 0)
        self._event_streak = torch.where(armed & event_condition, event_streak + 1, 0)
        occurred = self._event_streak == event_steps
        self._armed = (armed | (self._arming_streak == arming_steps)) & ~occurred
        self._last_step.copy_(episode_step)
        return occurred

    def checkpoint_state(self, env_id: int) -> dict:
        """Save one environment's episode clock and event state."""
        return {
            "last_step": self._last_step[env_id].item(),
            "armed": self._armed[env_id].item(),
            "arming_streak": self._arming_streak[env_id].item(),
            "event_streak": self._event_streak[env_id].item(),
        }

    def restore_checkpoint_state(self, env_id: int, state: dict) -> None:
        """Restore the event state into the destination environment."""
        self._last_step[env_id] = state["last_step"]
        self._armed[env_id] = state["armed"]
        self._arming_streak[env_id] = state["arming_streak"]
        self._event_streak[env_id] = state["event_streak"]


def cube_into_bowl_events(arena_env) -> list[TrackedEventCfg]:
    """Return independent bowl-tip and low cube-return observations for the cube-into-bowl-v1 scene."""
    return [
        TrackedEventCfg(
            name="bowl_tipped",
            predicate_sequence=[
                TerminationTermCfg(
                    func=_EventAfterArming,
                    params={"conditions": _bowl_tilt_conditions, "arming_steps": 1, "event_steps": BOWL_TIPPED_STEPS},
                )
            ],
        ),
        TrackedEventCfg(
            name="cube_returned_low_away_from_bowl",
            predicate_sequence=[
                TerminationTermCfg(
                    func=_EventAfterArming,
                    params={
                        "conditions": _cube_height_and_distance_conditions,
                        "arming_steps": CUBE_LIFT_STEPS,
                        "event_steps": CUBE_LOW_STEPS,
                    },
                )
            ],
        ),
    ]
