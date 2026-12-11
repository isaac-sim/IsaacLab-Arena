# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab_arena.relations.runtime.placement_poses import get_base_rotation_xyzw, get_scene_root_poses_from_layout
from isaaclab_arena.relations.runtime.placement_sampler import (
    PlacementSample,
    PlacementSampler,
    RecordedPlacementSampler,
    placement_samples_to_pose_tensor,
    sample_placements_for_envs,
)

if TYPE_CHECKING:
    import gymnasium as gym

    from isaaclab.envs import ManagerBasedEnv

    from isaaclab_arena.relations.placement_asset import PlaceableAsset
    from isaaclab_arena.relations.placement_diagnostics import PlacementDiagnostics
    from isaaclab_arena.relations.placement_result import PlacementResult
    from isaaclab_arena.relations.pooled_object_placer import PooledObjectPlacer

# Name of the reset event term that owns the placement sampler.
PLACEMENT_RESET_EVENT_NAME = "placement_reset"


class PlacementSamplerHandle:
    """Opaque holder for a placement sampler to bypass EventTermCfg param deepcopy/validation errors.

    The sampler may supply live pool draws or recorded replay.
    """

    __slots__ = ("sampler",)
    """Keep runtime state out of the instance dictionary inspected by config validation.

    Recursively validating the sampler reaches placement assets, including embodiments with cyclic scene configs,
    and raises ``RecursionError``.
    """

    def __init__(self, sampler: PlacementSampler | RecordedPlacementSampler) -> None:
        self.sampler = sampler

    @property
    def pool(self) -> PooledObjectPlacer | None:
        """Return the live placement pool, if this is not recorded replay."""
        if isinstance(self.sampler, PlacementSampler):
            return self.sampler.placement_pool
        return None

    @property
    def last_results(self) -> dict[int, PlacementResult]:
        """Return layouts applied by the most recent live reset."""
        if isinstance(self.sampler, PlacementSampler):
            return self.sampler.last_results
        return {}

    def __deepcopy__(self, memo: dict[int, object]) -> PlacementSamplerHandle:
        """Share the sampler across ``copy.deepcopy``.

        A live placement pool may own Warp cache ``wp.Mesh`` BVHs, whose ctypes pointers cannot be pickled.
        """
        memo[id(self)] = self
        return self


def get_placement_sampler(env: gym.Env) -> PlacementSampler | RecordedPlacementSampler | None:
    """Return the sampler of the env's placement reset event, or None when the env places nothing.

    A manager-based env keeps the sampler in its event manager, and an MDP2 env in the hook of its placement event.

    Args:
        env: The gym-wrapped Isaac Lab env; the base env is reached via ``env.unwrapped``.
    """
    base_env = env.unwrapped
    if not hasattr(base_env, "event_manager"):
        from isaaclab_arena.mdp2.placement import get_placement_sampler as get_mdp2_placement_sampler

        return get_mdp2_placement_sampler(base_env)
    try:
        term_cfg = base_env.event_manager.get_term_cfg(PLACEMENT_RESET_EVENT_NAME)
    except ValueError:
        return None
    handle = term_cfg.params.get("placement_sampler")
    assert handle is not None, f"'{PLACEMENT_RESET_EVENT_NAME}' event is missing its placement_sampler parameter."
    return handle.sampler


def get_placement_pool(env: gym.Env) -> PooledObjectPlacer | None:
    """Return the pooled placer of the env's placement reset event, or ``None`` when absent.

    Lets a runtime caller reach the pool (e.g. to run the post-reset settle check) from the env alone,
    without holding the builder.

    Args:
        env: The gym-wrapped Isaac Lab env; the base env is reached via ``env.unwrapped``.
    """
    sampler = get_placement_sampler(env)
    if sampler is None:
        return None
    assert isinstance(
        sampler, PlacementSampler
    ), "Relation placement is using recorded replay, not a live placement pool."
    return sampler.placement_pool


def get_placement_diagnostics(env: gym.Env) -> PlacementDiagnostics | None:
    """Return the diagnostics of the most recent fill of the env's placement pool, or None when it has no live pool.

    An env that solves no relations, or that replays recorded layouts, has no live pool. A reset that refills the pool
    replaces its diagnostics.

    Args:
        env: The gym-wrapped Isaac Lab env; the base env is reached via ``env.unwrapped``.
    """
    sampler = get_placement_sampler(env)
    if not isinstance(sampler, PlacementSampler):
        return None
    return sampler.placement_pool.last_fill_diagnostics


def get_reset_placement_results(env: gym.Env) -> dict[int, PlacementResult]:
    """Return the layouts applied by the most recent pooled placement reset."""
    sampler = get_placement_sampler(env)
    assert sampler is not None, f"The env has no '{PLACEMENT_RESET_EVENT_NAME}' event"
    if not isinstance(sampler, PlacementSampler):
        return {}
    return dict(sampler.last_results)


def get_movable_asset_names(
    assets: list[PlaceableAsset],
    anchor_assets: set[PlaceableAsset],
) -> list[str]:
    """Return scene names for non-anchor placement assets."""
    return [asset.get_scene_key() for asset in assets if asset not in anchor_assets]


def get_base_rotation_per_asset(
    assets: list[PlaceableAsset],
) -> dict[PlaceableAsset, tuple[float, float, float, float]]:
    """Return each asset's RotateAroundSolution rotation, or identity."""
    return {asset: get_base_rotation_xyzw(asset) for asset in assets}


def write_layout_to_sim(
    env: ManagerBasedEnv,
    env_id: int,
    result: PlacementResult,
    anchor_assets: set[PlaceableAsset],
    assets: list[PlaceableAsset],
) -> None:
    """Write one solved layout for offline pool validation."""
    poses_by_asset = get_scene_root_poses_from_layout(assets, result, anchor_assets)
    sample = PlacementSample(
        layout_id="offline_validation",
        poses={scene_key: pose for root_poses in poses_by_asset.values() for scene_key, pose in root_poses.items()},
    )
    env_ids = torch.tensor([env_id], device=env.device)
    write_placement_samples_to_sim(env, env_ids, [sample], list(poses_by_asset))


def solve_and_place_objects(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    placement_sampler: PlacementSamplerHandle,
) -> None:
    """Coordinated reset event that draws placement samples and writes poses.

    Registered as a single EventTermCfg(mode="reset"). Samples are env-indexed:
    one sample is drawn for each requested absolute env id, so partial resets
    only advance the corresponding live pools or recorded replay assignments.

    Args:
        env: The Isaac Lab environment.
        env_ids: 1-D tensor of environment indices being reset.
        placement_sampler: Opaque handle to the sampler supplying placement poses.
            Poses are written to ``placement_sampler.sampler.write_assets``.
    """
    if env_ids is None or len(env_ids) == 0:
        return
    sampler = placement_sampler.sampler
    samples = sample_placements_for_envs(sampler, env_ids, env.scene.env_origins.shape[0])
    write_placement_samples_to_sim(env, env_ids, samples, sampler.write_assets)


def write_placement_samples_to_sim(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    samples: list[PlacementSample],
    assets: list[PlaceableAsset],
) -> None:
    """Write prevalidated placement samples for the selected environments."""
    assert len(samples) == len(env_ids), "Placement sample count must match env_ids"
    for asset in assets:
        root_keys = asset.get_scene_root_keys()
        owned_poses = {
            scene_key: placement_samples_to_pose_tensor(samples, scene_key, env.device) for scene_key in root_keys
        }
        asset.write_scene_root_poses_to_sim(env, env_ids, owned_poses)
