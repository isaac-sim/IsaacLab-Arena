# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Relation placement in MDP2: a reset event that places the reset worlds' assets with Arena's placement sampler."""

from __future__ import annotations

import torch
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import Term

from isaaclab_arena.assets.deformable_object import DeformableObject
from isaaclab_arena.relations.runtime.placement_sampler import (
    PlacementSample,
    RecordedPlacementSampler,
    placement_samples_to_pose_tensor,
    sample_placements_for_envs,
    supports_recorded_placement,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from isaaclab_experimental.envs import MDP2RLEnv

    from isaaclab_arena.mdp2.episode_replay import EpisodeReplay
    from isaaclab_arena.relations.runtime.placement_sampler import PlacementSampler

LAYOUT_EVENT_NAME = "relation_placement"
"""Name of the reset event that places the movable assets."""


@contextmanager
def record_mdp2_placements(env: MDP2RLEnv) -> Iterator[Callable[[int], PlacementSample]]:
    """Collect the starting layouts of one episode budget, from before reset through the last step.

    Args:
        env: The unwrapped MDP2 environment with relation placement enabled.

    Yields:
        A lookup by Isaac Lab episode number for ``write_mdp2_episode_records``.
    """
    sampler = get_layout_event_sampler(env)
    assert sampler is not None, "Placement recording requires a relation placement event"
    assert env.cfg.episode_budget is not None, "Placement recording requires an episode budget"
    assert env.state.episode_number is not None, "Placement recording requires episode streams"
    if isinstance(sampler, RecordedPlacementSampler):
        # Captured replay never draws on the host. The original rows already contain the exact layouts.
        layouts = sampler.recorded_samples
        yield lambda number: layouts[number % len(layouts)]
        return

    assert supports_recorded_placement(sampler.assets), "Placement recording requires concrete assets, not object sets"
    samples: dict[int, PlacementSample] = {}
    episode_numbers = env.state.episode_number.torch

    def record(env_ids: torch.Tensor, layouts: list[PlacementSample]) -> None:
        numbers = episode_numbers[env_ids].tolist()
        samples.update(zip(numbers, layouts, strict=True))

    def lookup(number: int) -> PlacementSample:
        assert number in samples, f"No placement for episode {number}. Start recording before env.reset()."
        return samples[number]

    # Lab owns the cache per environment. Only live placement runs on the host and can call this hook.
    cache = env.state.caches[f"events.{LAYOUT_EVENT_NAME}"]
    assert "record_placement" not in cache, "Placement recording is already active"
    cache["record_placement"] = record
    try:
        yield lookup
    finally:
        del cache["record_placement"]


class LayoutPlacement:
    """Torch hook of the placement reset event: writes each reset world's placement sample and zero velocity."""

    def __init__(self, sampler: PlacementSampler | RecordedPlacementSampler, scene_keys: list[str]) -> None:
        self.sampler = sampler
        """The sampler that gives each reset world its placement sample."""

        self.scene_keys = scene_keys
        """Scene roots that the hook places, in the order of its ``pose_<k>`` and ``vel_<k>`` outputs."""

    def __call__(
        self,
        mask: torch.Tensor,
        env_origins: torch.Tensor,
        replay_poses: torch.Tensor | None = None,
        cache: dict[str, Any] | None = None,
        **fields: Any,
    ) -> None:
        """Place the assets of the worlds that ``mask`` selects.

        Args:
            mask: Whether each world resets.
            env_origins: Each world's origin in the simulation world.
            replay_poses: Recorded root poses relative to each world, or None for live placement.
            cache: Lab's per-environment cache with an optional live placement recorder.
            fields: The outputs ``pose_<k>`` and ``vel_<k>``, the root pose and velocity of scene root ``k``.
        """
        if replay_poses is not None:
            # Recorded layouts are already on the device. Keep the whole reset inside the CUDA graph.
            for k in range(len(self.scene_keys)):
                T_E_R = replay_poses[:, k]
                T_W_R = torch.cat([T_E_R[:, :3] + env_origins, T_E_R[:, 3:]], dim=-1)
                pose, velocity = fields[f"pose_{k}"], fields[f"vel_{k}"]
                pose.copy_(torch.where(mask[:, None], T_W_R, pose))
                velocity.masked_fill_(mask[:, None], 0.0)
            return

        env_ids = mask.nonzero().flatten()
        if env_ids.numel() == 0:
            return
        samples = sample_placements_for_envs(self.sampler, env_ids, mask.shape[0])
        if cache and "record_placement" in cache:
            cache["record_placement"](env_ids, samples)
        # Poses of every placed scene root R, relative to each reset world's origin E: (num_resets, num_roots, 7).
        T_E_R = placement_samples_to_pose_tensor(samples, self.scene_keys, env_origins.device)
        # A world's frame E differs from the simulation world W only by the translation of its origin.
        t_W_E = env_origins[env_ids].unsqueeze(1)
        T_W_R = torch.cat([T_E_R[..., :3] + t_W_E, T_E_R[..., 3:]], dim=-1)
        for k in range(len(self.scene_keys)):
            fields[f"pose_{k}"][env_ids] = T_W_R[:, k]
            fields[f"vel_{k}"][env_ids] = 0.0


def make_layout_event(
    placement_sampler: PlacementSampler | RecordedPlacementSampler, replay: EpisodeReplay
) -> mdp2.Event:
    """Return a reset event that places the movable assets of each reset world with the placement sampler.

    Args:
        placement_sampler: The sampler, whose movable assets must not be deformable.
        replay: Shared replay tables for placement and variations.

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
    inputs = {"env_origins": mdp2.Entity("scene").env_origins}
    if isinstance(placement_sampler, RecordedPlacementSampler):
        poses = placement_samples_to_pose_tensor(placement_sampler.recorded_samples, scene_keys, "cpu")
        inputs["replay_poses"] = replay.add_table(poses)
    else:
        # Run after Lab assigns episode numbers and clears lengths, even when placement is the only reset event.
        inputs["episode_length"] = mdp2.episode_length
    # TODO(xyao, 2026-12-14): Make live placement capturable. Reading the reset mask on the host costs a GPU sync every
    # step and splits the step into two CUDA graphs. Fixed layouts (resolve_on_reset=False) can be copied from a GPU
    # tensor of each world's layout; live pools need a GPU buffer of solved layouts that the host refills between steps.
    return mdp2.Event(
        Term(
            torch=LayoutPlacement(placement_sampler, scene_keys),
            capturable=isinstance(placement_sampler, RecordedPlacementSampler),
        ),
        inputs=inputs,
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
