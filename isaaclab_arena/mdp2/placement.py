# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Relation placement in MDP2: a reset event that places the reset worlds' assets with Arena's placement sampler, and
records the row of each episode's layout.

:class:`RelationPlacement` is that placement as a part of a task, which ``mdp2.compose`` takes beside the objects that
it places."""

from __future__ import annotations

import copy
import torch
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import State, Term

from isaaclab_arena.assets.deformable_object import DeformableObject
from isaaclab_arena.mdp2.variations import recorded_state
from isaaclab_arena.relations.runtime.placement_sampler import (
    RecordedPlacementSampler,
    placement_samples_to_pose_tensor,
    sample_placements_for_envs,
)

if TYPE_CHECKING:
    from isaaclab_arena.assets.asset import Asset
    from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
    from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena.relations.runtime.placement_sampler import PlacementSample, PlacementSampler

LAYOUT_EVENT_NAME = "relation_placement"
"""Name of the reset event that places the movable assets."""

LAYOUT_ROW = f"{LAYOUT_EVENT_NAME}_row"
"""Recorded quantity, and record column, that holds the row of the layout that each episode started from."""


class LayoutPlacement:
    """Torch hook of the placement reset event: writes each reset world's placement sample and zero velocity, and keeps
    the row of the world's layout.

    A recorded sampler gives each reset world the layout of the recorded episode that the replay scheduler assigns it,
    as manager-based environments assign them: finishing episodes release their recorded episodes, and the episodes
    that start take the next ones, in world order.
    """

    def __init__(self, sampler: PlacementSampler | RecordedPlacementSampler, scene_keys: list[str]) -> None:
        self.sampler = sampler
        """The live or recorded sampler that gives each reset world its placement sample."""

        self.scene_keys = scene_keys
        """Scene roots that the hook places, in the order of its ``pose_<k>`` and ``vel_<k>`` outputs."""

        self.layouts: list[PlacementSample] = (
            sampler.recorded_samples if isinstance(sampler, RecordedPlacementSampler) else []
        )
        """Layouts that the rows index: the recorded layouts when replaying, and otherwise every sample the hook
        placed, in order."""

        self._replaying_worlds: set[int] = set()
        """Worlds whose episode the replay scheduler assigned a recorded episode."""

    def __call__(self, mask: torch.Tensor, env_origins: torch.Tensor, row: torch.Tensor, **fields: Any) -> None:
        """Place the assets of the worlds that ``mask`` selects, and keep the row of each one's layout.

        Args:
            mask: Whether each world resets.
            env_origins: Each world's origin in the simulation world.
            row: The row in ``layouts`` of each world's layout.
            fields: The outputs ``pose_<k>`` and ``vel_<k>``, the root pose and velocity of scene root ``k``.
        """
        env_ids = mask.nonzero().flatten()
        if env_ids.numel() == 0:
            return
        env_id_list = env_ids.tolist()
        if isinstance(self.sampler, RecordedPlacementSampler):
            scheduler = self.sampler.scheduler
            scheduler.complete_episodes([env_id for env_id in env_id_list if env_id in self._replaying_worlds])
            scheduler.assign_new_episodes(env_id_list)
            self._replaying_worlds.update(env_id_list)
            samples = sample_placements_for_envs(self.sampler, env_ids, mask.shape[0])
            rows = [scheduler.source_record_index_for_env(env_id) for env_id in env_id_list]
        else:
            samples = sample_placements_for_envs(self.sampler, env_ids, mask.shape[0])
            rows = list(range(len(self.layouts), len(self.layouts) + len(samples)))
            self.layouts.extend(samples)
        row[env_ids] = torch.tensor(rows, dtype=row.dtype, device=row.device)
        # Poses of every placed scene root R, relative to each reset world's origin E: (num_resets, num_roots, 7).
        T_E_R = placement_samples_to_pose_tensor(samples, self.scene_keys, env_origins.device)
        # A world's frame E differs from the simulation world W only by the translation of its origin.
        t_W_E = env_origins[env_ids].unsqueeze(1)
        T_W_R = torch.cat([T_E_R[..., :3] + t_W_E, T_E_R[..., 3:]], dim=-1)
        for k in range(len(self.scene_keys)):
            fields[f"pose_{k}"][env_ids] = T_W_R[:, k]
            fields[f"vel_{k}"][env_ids] = 0.0


def make_layout_event(placement_sampler: PlacementSampler | RecordedPlacementSampler) -> mdp2.Event:
    """Return a reset event that places the movable assets of each reset world with the placement sampler, and keeps
    the row of each world's layout, which ``make_layout_row_quantity()`` records.

    Args:
        placement_sampler: The live or recorded sampler, whose movable assets must not be deformable.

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
        Term(
            torch=LayoutPlacement(placement_sampler, scene_keys),
            state={"row": State(persistent=True)},
            capturable=False,
        ),
        inputs={"env_origins": mdp2.Entity("scene").env_origins},
        outputs=outputs,
    )


def make_layout_row_quantity() -> mdp2.Quantity:
    """Return the recorded quantity ``LAYOUT_ROW``: the row of the layout that each episode started from, which the
    event ``LAYOUT_EVENT_NAME`` keeps."""
    return recorded_state(LAYOUT_EVENT_NAME, "row")


def get_layout_event_sampler(env: Any) -> PlacementSampler | RecordedPlacementSampler | None:
    """Return the placement sampler of an MDP2 environment's placement event, or None when it places nothing.

    Args:
        env: The unwrapped MDP2 environment.
    """
    event = env.cfg.task.events.get(LAYOUT_EVENT_NAME)
    if event is None:
        return None
    return event.term.torch.compute.sampler



class RelationPlacement:
    """Relation placement as a part of an MDP2 task: a reset event that places the movable objects of each reset
    world, and the recorded row of each episode's layout.

    :meth:`solve` solves the relations of a scene's objects and sets the placed objects' spawn poses, so solve before
    composing the objects::

        mug.add_relation(On(table))
        placement = RelationPlacement.solve([background, table, mug, light], num_envs=4, embodiment=robot)
        task_cfg = mdp2.compose(background, table, mug, light, robot, task, placement)
    """

    def __init__(self, sampler: PlacementSampler | RecordedPlacementSampler | None) -> None:
        """Wrap prepared placement as a part of a task.

        Args:
            sampler: The live or recorded placement sampler, whose movable assets the event places, or None when
                nothing moves, which makes the part empty.
        """
        self.sampler = sampler
        self.event = None if sampler is None else make_layout_event(sampler)
        """The reset event, or None when nothing moves."""

    @property
    def layouts(self) -> list[PlacementSample] | None:
        """The layouts that the recorded rows index, or None when nothing moves. A live sampler's layouts are added as
        the event places them."""
        return None if self.event is None else self.event.term.torch.compute.layouts

    @classmethod
    def solve(
        cls,
        objects: Iterable[Asset],
        num_envs: int,
        embodiment: EmbodimentBase | None = None,
        placer_params: ObjectPlacerParams | None = None,
        seed: int = 0,
    ) -> RelationPlacement:
        """Solve the relations of a scene's objects into a pool of layouts that reset worlds draw from.

        Objects with spatial relations or an anchor are placed, and the others are obstacles. The embodiment is
        placed too if it has relations, and its reachability checks layouts when the placer params enable it. Solving
        sets the placed objects' spawn poses, so call it before the objects' task configs are built, as by
        ``mdp2.compose``.

        Args:
            objects: Every object of the scene.
            num_envs: Number of worlds, which sizes the solver's pool of layouts.
            embodiment: The embodiment, for its relations and reachability, or None.
            placer_params: Solver, pool, and validation settings, or None for the defaults without solver output. Not
                changed.
            seed: The placement seed.

        Returns:
            The placement, which is empty if no object moves.
        """
        from isaaclab_arena.environments.relation_solver_interface import prepare_live_relation_placement
        from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
        from isaaclab_arena.relations.placement_asset import PlaceableAsset
        from isaaclab_arena.relations.relation_solver_params import RelationSolverParams

        objects = list(objects)
        placed = []
        for obj in objects:
            if isinstance(obj, PlaceableAsset) and (obj.get_spatial_relations() or obj.is_anchor):
                placed.append(obj)
        if embodiment is not None and embodiment.get_relations():
            placed.append(embodiment)
        if placer_params is None:
            placer_params = ObjectPlacerParams(
                solver_params=RelationSolverParams(verbose=False, save_position_history=False)
            )
        placer_params = copy.copy(placer_params)
        placer_params.placement_seed = seed
        placer_params.reachability_config = copy.copy(placer_params.reachability_config)
        placer_params.reachability_config.embodiment = embodiment
        return cls(prepare_live_relation_placement(placed, num_envs, placer_params, scene_assets=objects))

    def to_task_cfg(self) -> mdp2.TaskCfg:
        """Return the placement's partial MDP2 task config: the reset event ``LAYOUT_EVENT_NAME`` and the recorded
        quantity ``LAYOUT_ROW``, or none if no object moves. Compose it after the objects, whose reset events set the
        defaults that it overrides."""
        if self.event is None:
            return mdp2.TaskCfg()
        return mdp2.TaskCfg(events={LAYOUT_EVENT_NAME: self.event}, quantities={LAYOUT_ROW: make_layout_row_quantity()})
