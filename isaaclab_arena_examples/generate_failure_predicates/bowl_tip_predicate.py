# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Detect a previously upright YCB bowl tipping during the cube-into-bowl evaluation."""

from __future__ import annotations

import math
import torch
from functools import partial
from typing import TYPE_CHECKING

from isaaclab_arena.progress_tracking.tracked_event_cfg import TrackedEventCfg
from isaaclab_arena.tasks.predicates.spatial import tilt_axis_aligned
from isaaclab_arena.tasks.predicates.temporal import TrueForConsecutiveStepsCfg

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnv


def _bowl_tilted(env: IsaacLabArenaManagerBasedRLEnv, bowl: str) -> torch.Tensor:
    """Check that the bowl's rim axis has tipped more than 45 degrees from the maple tabletop normal."""
    aligned = tilt_axis_aligned(env, bowl, "table", max_tilt_rad=math.radians(45))
    # A missing orientation can also make the axis comparison return False.
    bowl_valid = torch.isfinite(env.arena_world.get_pose_w(bowl)[:, 3:]).all(dim=1)
    table_valid = torch.isfinite(env.arena_world.get_pose_w("table")[:, 3:]).all(dim=1)
    return ~aligned & bowl_valid & table_valid


def bowl_tip_events(arena_environment: IsaacLabArenaEnvironment) -> list[TrackedEventCfg]:
    """Record an upright-to-tipped transition after two consecutive tilted control steps."""
    from isaaclab_arena.tasks.pick_and_place_task import PickAndPlaceTask

    task = arena_environment.task
    assert isinstance(task, PickAndPlaceTask), "bowl_tip_events expects a pick-and-place task."
    assert task.destination_location.registry_name == "bowl_ycb_robolab", "bowl_tip_events expects the YCB bowl."
    assert "table" in arena_environment.scene.assets, "bowl_tip_events requires the maple tabletop reference."
    bowl = task.destination_location.name
    # On these assets local +Z points out of the bowl's open rim and up from the tabletop.
    upright = partial(tilt_axis_aligned, subject_name=bowl, receiver_name="table", max_tilt_rad=math.radians(15))
    return [TrackedEventCfg("bowl_tipped", [upright, TrueForConsecutiveStepsCfg(partial(_bowl_tilted, bowl=bowl), 2)])]
