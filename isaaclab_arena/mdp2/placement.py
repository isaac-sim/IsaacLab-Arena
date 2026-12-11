# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Relation placement in MDP2: a reset event that places the reset worlds' assets with Arena's placement sampler."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Any

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import Term

from isaaclab_arena.relations.placement_asset import PlaceableAsset
from isaaclab_arena.relations.runtime.placement_sampler import (
    placement_samples_to_pose_tensor,
    sample_placements_for_envs,
)

if TYPE_CHECKING:
    from isaaclab_arena.relations.runtime.placement_sampler import PlacementSampler

LAYOUT_EVENT_NAME = "relation_placement"
"""Name of the reset event that places the movable assets."""


class LayoutPlacement:
    """Python hook of the placement reset event: places each reset world's assets from the placement sampler.

    The sampler gives each reset world its next placement sample: the next layout of the world's own queue of solved
    layouts, solving more when a queue runs out, or the world's construction layout when resets keep layouts fixed. The
    hook writes the sample's root poses, relative to the world's origin, and zero root velocities. It reads the reset
    mask on the host, so it runs between the CUDA graphs of a step.
    """

    def __init__(self, sampler: PlacementSampler, scene_keys: list[str]) -> None:
        self.sampler = sampler
        """The sampler that gives each reset world its placement sample."""

        self.scene_keys = scene_keys
        """Scene roots that the hook places, in the order of its ``pose_<k>`` and ``vel_<k>`` outputs."""

    def __call__(self, mask: torch.Tensor, env_origins: torch.Tensor, **fields: Any) -> None:
        """Place the assets of the worlds that ``mask`` selects.

        Args:
            mask: Whether each world resets.
            env_origins: Each world's origin in the simulation world.
            fields: The outputs ``pose_<k>`` and ``vel_<k>``, the root pose and velocity of scene root ``k``, among
                the hook's other arguments.
        """
        env_ids = mask.nonzero().flatten()
        if env_ids.numel() == 0:
            return
        samples = sample_placements_for_envs(self.sampler, env_ids, mask.shape[0])
        for k, key in enumerate(self.scene_keys):
            T_W_R = placement_samples_to_pose_tensor(samples, key, env_origins.device)
            T_W_R[:, :3] += env_origins[env_ids]
            fields[f"pose_{k}"][env_ids] = T_W_R
            fields[f"vel_{k}"][env_ids] = 0.0


def make_layout_event(placement_sampler: PlacementSampler) -> mdp2.Event:
    """Return a reset event that places the movable assets of each reset world with the placement sampler.

    Args:
        placement_sampler: The sampler, whose movable assets the event places. They must place by writing their scene
            roots' poses, as rigid objects and articulations do.

    Returns:
        The event, whose name in the task is ``LAYOUT_EVENT_NAME``.
    """
    for asset in placement_sampler.write_assets:
        assert (
            type(asset).write_scene_root_poses_to_sim is PlaceableAsset.write_scene_root_poses_to_sim
        ), f"MDP2 places assets by their root poses, but '{asset.name}' places another way"
    scene_keys = [key for asset in placement_sampler.write_assets for key in asset.get_scene_root_keys()]
    outputs = {}
    for k, key in enumerate(scene_keys):
        entity = mdp2.Entity(key)
        outputs[f"pose_{k}"] = entity.root_link_pose_w
        outputs[f"vel_{k}"] = entity.root_com_vel_w
    return mdp2.Event(
        Term(torch=LayoutPlacement(placement_sampler, scene_keys), capturable=False),
        inputs={"env_origins": mdp2.Entity("scene").env_origins},
        outputs=outputs,
    )


def get_placement_sampler(env: Any) -> PlacementSampler | None:
    """Return the placement sampler of an MDP2 environment's placement event, or None when it places nothing.

    Args:
        env: The unwrapped MDP2 environment.
    """
    event = env.cfg.task.events.get(LAYOUT_EVENT_NAME)
    if event is None:
        return None
    return event.term.torch.compute.sampler
