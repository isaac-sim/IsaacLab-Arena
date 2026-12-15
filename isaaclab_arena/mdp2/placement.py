# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Apply Arena layouts to the MDP2 environments selected for reset.

The sampler chooses a solved layout or replays a recorded one. Both paths write the
same Lab root poses and velocities, leaving the other environments untouched.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Any

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import Term

from isaaclab_arena.assets.deformable_object import DeformableObject
from isaaclab_arena.relations.runtime.placement_sampler import (
    placement_samples_to_pose_tensor,
    sample_placements_for_envs,
)

if TYPE_CHECKING:
    from isaaclab_arena.relations.runtime.placement_sampler import PlacementSampler, RecordedPlacementSampler

LAYOUT_EVENT_NAME = "relation_placement"
"""Name of the reset event that places the movable assets."""


class LayoutPlacement:
    """Write the sampled poses and zero the placed assets' velocities on reset."""

    def __init__(self, sampler: PlacementSampler | RecordedPlacementSampler, scene_keys: list[str]) -> None:
        self.sampler = sampler
        """Source of layouts for the environments being reset."""

        self.scene_keys = scene_keys
        """Scene roots that the hook places, in the order of its ``pose_<k>`` and ``vel_<k>`` outputs."""

    def __call__(self, mask: torch.Tensor, env_origins: torch.Tensor, **fields: Any) -> None:
        """Place assets in the environments selected by ``mask``.

        Args:
            mask: One reset flag per environment.
            env_origins: Each environment's origin in the simulation world.
            fields: The outputs ``pose_<k>`` and ``vel_<k>``, the root pose and velocity of scene root ``k``.
        """
        env_ids = mask.nonzero().flatten()
        if env_ids.numel() == 0:
            return
        samples = sample_placements_for_envs(self.sampler, env_ids, mask.shape[0])
        # Each sampled pose places a scene root R relative to its environment E.
        T_E_R = placement_samples_to_pose_tensor(samples, self.scene_keys, env_origins.device)
        # Lab stores root poses in the simulation world W. All environment axes are aligned with W.
        t_W_E = env_origins[env_ids].unsqueeze(1)
        T_W_R = torch.cat([T_E_R[..., :3] + t_W_E, T_E_R[..., 3:]], dim=-1)
        for k in range(len(self.scene_keys)):
            fields[f"pose_{k}"][env_ids] = T_W_R[:, k]
            fields[f"vel_{k}"][env_ids] = 0.0


def make_layout_event(placement_sampler: PlacementSampler | RecordedPlacementSampler) -> mdp2.Event:
    """Declare the Lab scene fields that the layout event writes on reset.

    Args:
        placement_sampler: The sampler, whose movable assets must not be deformable.

    Returns:
        The event, whose name in the task is ``LAYOUT_EVENT_NAME``.
    """
    for asset in placement_sampler.write_assets:
        assert not isinstance(
            asset, DeformableObject
        ), f"MDP2 places assets by their root poses, but '{asset.name}' is deformable"
    scene_keys = [key for asset in placement_sampler.write_assets for key in asset.get_scene_root_keys()]
    outputs = {}
    for k, key in enumerate(scene_keys):
        entity = mdp2.Entity(key)
        outputs[f"pose_{k}"] = entity.root_link_pose_w
        outputs[f"vel_{k}"] = entity.root_com_vel_w
    # TODO(xyao, 2026-12-14): Make the event capturable. Reading the reset mask on the host costs a GPU sync every
    # step and splits the step into two CUDA graphs. Fixed layouts (resolve_on_reset=False) can be copied from a GPU
    # tensor of each world's layout; live pools need a GPU buffer of solved layouts that the host refills between steps.
    return mdp2.Event(
        Term(torch=LayoutPlacement(placement_sampler, scene_keys), capturable=False),
        inputs={"env_origins": mdp2.Entity("scene").env_origins},
        outputs=outputs,
    )


def get_layout_event_sampler(env: Any) -> PlacementSampler | RecordedPlacementSampler | None:
    """Return the placement sampler of an MDP2 environment's placement event, or None when it places nothing.

    Args:
        env: The unwrapped MDP2 environment.
    """
    event = env.cfg.task.events.get(LAYOUT_EVENT_NAME)
    if event is None:
        return None
    return event.term.torch.compute.sampler
