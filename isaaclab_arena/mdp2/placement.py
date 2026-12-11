# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Relation placement in MDP2: a reset event that writes layouts from a table on the GPU, and records the row of each
episode's layout. It draws relation-solved layouts per episode as variations draw, by the episode's index in the order
that episodes start, or, to replay recorded episodes, takes recorded layouts in that order."""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import State, Term, TermContext

from isaaclab_arena.mdp2.variations import episode_uniform, recorded_state, replay_rows, start_episodes
from isaaclab_arena.relations.runtime.placement_poses import get_scene_root_poses_from_layout
from isaaclab_arena.relations.runtime.placement_sampler import PlacementSample

if TYPE_CHECKING:
    from isaaclab_arena.relations.placement_asset import PlaceableAsset
    from isaaclab_arena.relations.runtime.placement_sampler import PlacementSampler

LAYOUT_EVENT_NAME = "relation_placement"
"""Name of the reset event that writes relation-solved layouts."""

LAYOUT_ROW = f"{LAYOUT_EVENT_NAME}_row"
"""Recorded quantity, and record column, that holds the row of the layout that each episode started from."""


def _place_layout(
    mask: torch.Tensor,
    pool: torch.Tensor,
    started: torch.Tensor,
    row: torch.Tensor,
    taken: torch.Tensor,
    env_origins: torch.Tensor,
    replay: bool,
    seed: int,
    **poses,
) -> None:
    """Write one layout of the pool per reset world: each ``pose_<k>`` output gets columns ``7k:7k+7`` of the layout."""
    if replay:
        index = replay_rows(mask, pool.shape[0], row, taken)
    else:
        draw = episode_uniform(start_episodes(mask, started), seed, 0.0, float(pool.shape[0]))
        index = draw.long().clamp(max=pool.shape[0] - 1)
        row.copy_(torch.where(mask, index.float(), row))
    layout = pool[index]
    reset = mask[:, None]
    for name, pose in poses.items():
        if not name.startswith("pose_"):
            continue
        k = int(name.removeprefix("pose_"))
        T_W_O = layout[:, 7 * k : 7 * k + 7].clone()
        T_W_O[:, :3] += env_origins
        pose.copy_(torch.where(reset, T_W_O, pose))
        velocity = poses[f"vel_{k}"]
        velocity.copy_(torch.where(reset, torch.zeros_like(velocity), velocity))


def make_layout_pool_term(layouts: torch.Tensor) -> Term:
    """Return a reset event term that writes layouts from a pool, and keeps the row of each world's layout.

    Args:
        layouts: Layouts, one row per layout and ``(x, y, z, qx, qy, qz, qw)`` environment-local root poses of the
            placed assets side by side. They fill the term's pool once, at startup.

    Returns:
        An event term with outputs ``pose_<k>`` and ``vel_<k>``, the root pose and velocity of placed asset ``k``, the
        input ``env_origins``, and the params ``replay``, whether the resets take the layouts in order rather than draw
        them, and ``seed``, the seed of the draws. Its state ``row`` holds the row of each world's layout.
    """
    assert layouts.ndim == 2 and layouts.shape[1] % 7 == 0, "Layouts must hold 7 pose values per placed asset"
    host_layouts = layouts.detach().to("cpu", torch.float32)

    def fill_pool(ctx: TermContext, **_) -> None:
        ctx.state["pool"].copy_(host_layouts.to(ctx.state["pool"].device))

    return Term(
        torch=_place_layout,
        state={
            "pool": State(shape=(host_layouts.shape[0], host_layouts.shape[1]), persistent=True),
            "started": State((1,), persistent=True),
            "row": State(persistent=True),
            "taken": State((1,), persistent=True),
        },
        init=fill_pool,
    )


def solved_layouts(placement_sampler: PlacementSampler, count: int) -> list[PlacementSample]:
    """Return ``count`` layouts drawn from the sampler's pool of relation-solved layouts.

    Args:
        placement_sampler: The live placement sampler, whose pool holds solved layouts.
        count: Number of layouts to draw.

    Returns:
        The layouts, as placement samples of the scene roots of all of the sampler's assets, as manager-based
        environments record them.
    """
    samples = []
    for index, result in enumerate(placement_sampler.placement_pool.sample_with_replacement(count)):
        poses_by_asset = get_scene_root_poses_from_layout(placement_sampler.assets, result)
        poses = {key: pose for root_poses in poses_by_asset.values() for key, pose in root_poses.items()}
        samples.append(PlacementSample(layout_id=f"layout_{index:06d}", poses=poses))
    return samples


def make_layout_event(
    layouts: list[PlacementSample], write_assets: list[PlaceableAsset], seed: int, replay: bool = False
) -> mdp2.Event:
    """Return a reset event that writes layouts of the movable assets, and keeps the row in ``layouts`` of each
    world's layout, which :func:`make_layout_row_quantity` records.

    Args:
        layouts: The layouts of the event's pool, in order.
        write_assets: Movable assets whose scene roots the event writes.
        seed: Seed of the draws, see :func:`~isaaclab_arena.mdp2.variations.variation_seed`.
        replay: Whether the resets take the layouts in order, as a replay of recorded episodes does, rather than draw
            them.

    Returns:
        The event, whose name in the task is :data:`LAYOUT_EVENT_NAME`.
    """
    assert layouts, "Relation placement needs at least one layout"
    scene_keys = [key for asset in write_assets for key in asset.get_scene_root_keys()]
    rows = []
    for layout in layouts:
        row = []
        for key in scene_keys:
            # The root pose in the frame of its world's origin.
            T_E_R = layout.poses[key]
            row += [*T_E_R.position_xyz, *T_E_R.rotation_xyzw]
        rows.append(row)
    outputs = {}
    for k, key in enumerate(scene_keys):
        entity = mdp2.Entity(key)
        outputs[f"pose_{k}"] = entity.root_link_pose_w
        outputs[f"vel_{k}"] = entity.root_com_vel_w
    return mdp2.Event(
        make_layout_pool_term(torch.tensor(rows, dtype=torch.float32)),
        inputs={"env_origins": mdp2.Entity("scene").env_origins},
        outputs=outputs,
        params={"replay": replay, "seed": seed},
    )


def make_layout_row_quantity() -> mdp2.Quantity:
    """Return the recorded quantity :data:`LAYOUT_ROW`: the row of the layout that each episode started from, which
    the event :data:`LAYOUT_EVENT_NAME` keeps."""
    return recorded_state(LAYOUT_EVENT_NAME, "row")
