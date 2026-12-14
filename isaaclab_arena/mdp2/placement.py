# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Relation placement in MDP2: a reset event that places the reset worlds' assets from a buffer of solved layouts.

The event runs inside the step's CUDA graph. It takes each reset world's next layout from that world's buffer on the
device, which the host tops up from Arena's placement sampler between the graphs.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Any

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import State, Term

from isaaclab_arena.assets.deformable_object import DeformableObject
from isaaclab_arena.relations.runtime.placement_sampler import (
    placement_samples_to_pose_tensor,
    sample_placements_for_envs,
)

if TYPE_CHECKING:
    from isaaclab_arena.relations.runtime.placement_sampler import PlacementSampler

LAYOUT_EVENT_NAME = "relation_placement"
"""Name of the reset event that places the movable assets."""

LAYOUT_BUFFER_CAPACITY = 4
"""Layouts that each world's buffer holds.

A captured environment tops up the buffers, which waits for the GPU, once every this many steps. Four stays within the
five layouts per environment that the placement pool solves by default, so the first top-up solves no extra layouts.
"""


class LayoutPlacement:
    """Torch hook of the placement reset event: places each reset world's assets at the next layout in its buffer.

    Each world's buffer is a ring of ``capacity`` layouts on the device, in the sampler's order, which ``reserve_reset``
    tops up on the host. The sampler thus gives out layouts, as ``last_results`` shows, before the resets that use them.
    """

    def __init__(
        self, sampler: PlacementSampler, scene_keys: list[str], capacity: int = LAYOUT_BUFFER_CAPACITY
    ) -> None:
        self.sampler = sampler
        """The sampler that gives each world its layouts, in order."""

        self.scene_keys = scene_keys
        """Scene roots that the hook places, in the order of its ``pose_<k>`` and ``vel_<k>`` outputs."""

        self.capacity = capacity
        """Layouts that each world's buffer holds."""

    def __call__(
        self,
        mask: torch.Tensor,
        env_origins: torch.Tensor,
        layouts: torch.Tensor,
        cursor: torch.Tensor,
        cache: dict[str, Any],
        **fields: torch.Tensor,
    ) -> None:
        """Place the assets of the worlds that ``mask`` selects at the next layout in their buffers.

        A CUDA graph captures the hook once and replays its launches. When the hook runs eagerly instead, as in
        ``env.reset()``, it first tops up the buffers if a world could run out.

        Args:
            mask: Whether each world resets.
            env_origins: Each world's origin in the simulation world.
            layouts: The state ``layouts``, each world's buffer: ``(num_worlds, capacity, 7 * num_roots)`` poses
                ``(x, y, z, qx, qy, qz, qw)`` of the scene roots, relative to the world's origin.
            cursor: The state ``cursor``, how many layouts each world has taken from its buffer.
            cache: The event's host objects in this environment.
            fields: The outputs ``pose_<k>`` and ``vel_<k>``, the root pose and velocity of scene root ``k``.
        """
        if not _is_capturing(layouts):
            self.reserve_reset(layouts, cursor, cache)
        num_worlds, _, layout_size = layouts.shape
        slots = torch.remainder(cursor.long(), self.capacity)
        layout = layouts.gather(1, slots.view(num_worlds, 1, 1).expand(num_worlds, 1, layout_size))
        # Poses of every placed scene root R, relative to each world's origin E: (num_worlds, num_roots, 7).
        T_E_R = layout.view(num_worlds, len(self.scene_keys), 7)
        # A world's frame E differs from the simulation world W only by the translation of its origin.
        t_W_E = env_origins.unsqueeze(1)
        T_W_R = torch.cat([T_E_R[..., :3] + t_W_E, T_E_R[..., 3:]], dim=-1)
        reset = mask.unsqueeze(1)
        for k in range(len(self.scene_keys)):
            root_link_pose_w = fields[f"pose_{k}"]
            root_link_pose_w.copy_(torch.where(reset, T_W_R[:, k], root_link_pose_w))
            fields[f"vel_{k}"].masked_fill_(reset, 0.0)
        cursor.add_(mask.to(cursor.dtype))

    def reserve_reset(self, layouts: torch.Tensor, cursor: torch.Tensor, cache: dict[str, Any]) -> None:
        """Make sure that every world's buffer holds a layout for one more reset, topping the buffers up if needed.

        Runs on the host, outside the CUDA graphs. It reads the GPU only when it tops the buffers up.

        Args:
            layouts: The state ``layouts`` of the event.
            cursor: The state ``cursor`` of the event.
            cache: The event's host objects in this environment.
        """
        # Resets that every world can still take from its buffer before the buffers need a top-up.
        if cache.get("resets_left", 0) < 1:
            self._top_up(layouts, cursor, cache)
        cache["resets_left"] -= 1

    def _top_up(self, layouts: torch.Tensor, cursor: torch.Tensor, cache: dict[str, Any]) -> None:
        """Replace the layouts that each world has taken from its buffer with the world's next layouts."""
        # Waits for the queued steps, whose resets take layouts.
        taken = cursor.long().cpu()
        # How many layouts the host has written to each world's buffer. Without a record, as in a new environment or
        # after a task update that rebuilt the event, the buffers hold no layout past those taken.
        written = cache.setdefault("written", taken.clone())
        assert bool((taken <= written).all()), "A world reset more often than its layout buffer holds"
        missing = taken + self.capacity - written
        env_ids_per_round, slots_per_round, layouts_per_round = [], [], []
        # Each round takes one more layout for each world that misses one, which keeps each world's layouts in order.
        for round_index in range(int(missing.max())):
            env_ids = (missing > round_index).nonzero().flatten()
            samples = sample_placements_for_envs(self.sampler, env_ids, len(taken))
            env_ids_per_round.append(env_ids)
            slots_per_round.append((written[env_ids] + round_index) % self.capacity)
            layouts_per_round.append(placement_samples_to_pose_tensor(samples, self.scene_keys, "cpu").flatten(1))
        if env_ids_per_round:
            env_ids = torch.cat(env_ids_per_round).to(layouts.device)
            slots = torch.cat(slots_per_round).to(layouts.device)
            layouts[env_ids, slots] = torch.cat(layouts_per_round).to(layouts.device)
        written += missing
        cache["resets_left"] = self.capacity


def _is_capturing(tensor: torch.Tensor) -> bool:
    """Return whether a CUDA graph is capturing the work on the tensor's device, rather than running it."""
    return tensor.is_cuda and torch.cuda.is_current_stream_capturing()


def make_layout_event(placement_sampler: PlacementSampler) -> mdp2.Event:
    """Return a reset event that places the movable assets of each reset world with the placement sampler.

    The event is capturable. The environment's step must start with the host stage ``top_up_layouts``, which keeps
    the event's layout buffers filled.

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
    placement = LayoutPlacement(placement_sampler, scene_keys)
    # Persistent, so that the buffers and the count of layouts taken outlive the episodes.
    state = {
        "layouts": State(shape=("worlds", placement.capacity, 7 * len(scene_keys)), persistent=True),
        "cursor": State(persistent=True),
    }
    return mdp2.Event(
        Term(torch=placement, state=state),
        inputs={"env_origins": mdp2.Entity("scene").env_origins},
        outputs=outputs,
    )


def top_up_layouts(env: Any) -> None:
    """Top up the layout buffers of the env's placement event if a world could run out of layouts in the next step.

    A host stage that must start each step of an environment with the placement event, before the step's CUDA graph,
    whose reset takes at most one layout from each world's buffer.

    Args:
        env: The unwrapped MDP2 environment.
    """
    placement = env.cfg.task.events[LAYOUT_EVENT_NAME].term.torch.compute
    [op] = [op for op in env.mdp.term_ops if op.compute is placement]
    arguments = env.state.arguments[op.name]
    placement.reserve_reset(arguments["layouts"], arguments["cursor"], arguments["cache"])


def get_layout_event_sampler(env: Any) -> PlacementSampler | None:
    """Return the placement sampler of an MDP2 environment's placement event, or None when it places nothing.

    Args:
        env: The unwrapped MDP2 environment.
    """
    event = env.cfg.task.events.get(LAYOUT_EVENT_NAME)
    if event is None:
        return None
    return event.term.torch.compute.sampler
