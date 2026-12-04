# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import torch
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from isaaclab_arena.relations.geometry.bounding_box_helpers import has_heterogeneous_objects
from isaaclab_arena.relations.object_placer import ObjectPlacer
from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
from isaaclab_arena.relations.placement_diagnostics import PlacementDiagnostics
from isaaclab_arena.relations.placement_result import PlacementResult
from isaaclab_arena.relations.pooled_placement_snapshot import NamedPlacementResult, PooledPlacementSnapshot
from isaaclab_arena.utils.random import derive_seed, get_rngs
from isaaclab_arena.utils.timer import Timer

if TYPE_CHECKING:
    from isaaclab_arena.relations.geometry.collision_object import CollisionObject
    from isaaclab_arena.relations.placement_asset import PlaceableAsset


REFILL_EXPECTED_VALID_PER_LAYOUT = 1.5
"""Valid candidates a refill expects to find for each layout it needs, at the valid rate of the fill's first batch.

Every refill pays the fixed cost of a solve, so it solves more candidates per layout than the first batch when the
first batch found few valid ones, and avoids a second refill."""

MAX_REFILL_ATTEMPTS_PER_LAYOUT = 128
"""Most candidates a refill solves for each layout it needs."""

REFILL_CANDIDATE_BUDGET_PER_LAYOUT = 10
"""Candidates per pool layout that one refill may solve in total, which is ObjectPlacerParams's former default
``max_placement_attempts``. It bounds a refill that needs many layouts, such as one for a scene no layout satisfies,
while the few envs left short by earlier refills can solve many more candidates each."""


def refill_attempts_per_layout(
    first_batch_valid_rate: float,
    first_batch_attempts: int,
    previous_refill_attempts: int | None,
    num_layouts_needed: int,
    candidate_budget: int,
) -> int:
    """Return the candidates a refill solves for each layout it needs.

    Args:
        first_batch_valid_rate: Fraction of the fill's first batch that was valid.
        first_batch_attempts: Candidates per layout of the first batch, the least a refill solves.
        previous_refill_attempts: Candidates per layout of the fill's previous refill, or None for the first refill.
            An env still short after it solves at least twice as many.
        num_layouts_needed: Layouts the refill has to find over all envs that are short.
        candidate_budget: Most candidates the refill may solve.
    """
    wanted = math.ceil(REFILL_EXPECTED_VALID_PER_LAYOUT / max(first_batch_valid_rate, 1e-3))
    if previous_refill_attempts is not None:
        wanted = max(wanted, 2 * previous_refill_attempts)
    affordable = candidate_budget // max(num_layouts_needed, 1)
    return max(first_batch_attempts, min(MAX_REFILL_ATTEMPTS_PER_LAYOUT, wanted, affordable))


class PlacementPoolFillError(RuntimeError):
    """A fill of a placement pool ended with too few layouts for some environment."""

    def __init__(self, message: str, diagnostics: PlacementDiagnostics) -> None:
        """Create the error.

        Args:
            message: Description of the failure, with a summary of the diagnostics.
            diagnostics: Diagnostics of the failed fill, with every batch it validated.
        """
        super().__init__(message)
        self.diagnostics = diagnostics


@dataclass
class EnvLayoutPool:
    """Unread layout queue for one absolute environment."""

    layouts: list[PlacementResult]
    cursor: int = 0

    @property
    def available(self) -> int:
        return len(self.layouts) - self.cursor

    def discard_consumed(self) -> None:
        self.layouts = self.layouts[self.cursor :]
        self.cursor = 0

    def append(self, layout: PlacementResult) -> None:
        self.layouts.append(layout)

    def extend(self, layouts: list[PlacementResult]) -> None:
        self.layouts.extend(layouts)

    def next(self) -> PlacementResult:
        assert self.cursor < len(self.layouts), "No unread layouts remain in this env pool."
        layout = self.layouts[self.cursor]
        self.cursor += 1
        return layout


class PooledObjectPlacer:
    """Object placer that maintains solved placement layouts.

    Storage is organized as one queue per environment: every layout is solved
    against its env's geometry and bound to that absolute env id.

    Strictly valid layouts are preferred. On the final retry batch, best-loss
    solver results may be kept as a fallback.

    The pool is refilled automatically when an env's queue runs out.

    Args:
        objects: All objects (including anchors) participating in relation solving.
        placer_params: Parameters forwarded to ObjectPlacer for the batched solve.
        pool_size: Number of layouts to solve per batch.
        num_envs: Number of simulation environments.
        collision_objects: Fixed background obstacles avoided during placement but never
            optimized or relation-constrained.
        snapshot: A pool another process filled for the same objects, environments and pool size. When given, the
            pool starts from its layouts instead of solving them, and later refills solve as usual.
    """

    def __init__(
        self,
        objects: list[PlaceableAsset],
        placer_params: ObjectPlacerParams,
        pool_size: int = 100,
        num_envs: int | None = None,
        collision_objects: list[CollisionObject] | None = None,
        snapshot: PooledPlacementSnapshot | None = None,
    ) -> None:
        assert pool_size >= 1, f"pool_size must be >= 1, got {pool_size}"
        assert not (
            has_heterogeneous_objects(objects) and num_envs is None
        ), "num_envs is required for heterogeneous scenes."
        self._num_envs = num_envs if num_envs is not None else 1
        assert self._num_envs >= 1, f"num_envs must be >= 1, got {self._num_envs}"

        self._objects = list(objects)
        self._collision_objects = list(collision_objects) if collision_objects else []
        # Pool construction ranks several candidate layouts per env and applies
        # poses only when a sampled layout is used.
        self._placer = ObjectPlacer(params=replace(placer_params, apply_positions_to_objects=False))
        self._pool_size = pool_size
        self._had_fallbacks = False
        self._last_fill_diagnostics = PlacementDiagnostics(self._num_envs)
        self._allow_best_loss_fallbacks = placer_params.allow_best_loss_fallbacks
        self._base_placement_seed = placer_params.placement_seed
        self._num_seeded_solves = 0
        # Per-env sampling RNG keyed by (placement_seed, env_id): env i's draws are reproducible
        # and independent of other envs.
        self._env_rngs = get_rngs(self._num_envs, placer_params.placement_seed)
        self._env_pools: list[EnvLayoutPool] = [EnvLayoutPool([]) for _ in range(self._num_envs)]

        if snapshot is None:
            self._solve_and_store(pool_size)
        else:
            self._restore_from_snapshot(snapshot)
        for cur_env, pool in enumerate(self._env_pools):
            if not pool.layouts:
                raise RuntimeError(
                    f"Placement pool failed to produce any valid layouts for env {cur_env} "
                    f"from {pool_size} attempts. Check object relations and constraints."
                )

    # ------------------------------------------------------------------
    # Pool storage internals
    # ------------------------------------------------------------------

    def export_snapshot(self) -> PooledPlacementSnapshot:
        """Return the unread layouts and fill state of this pool as plain data another process can load."""
        return PooledPlacementSnapshot(
            asset_names=sorted(asset.name for asset in self._objects),
            num_envs=self._num_envs,
            pool_size=self._pool_size,
            layouts_per_env=[
                [NamedPlacementResult.from_result(layout) for layout in pool.layouts[pool.cursor :]]
                for pool in self._env_pools
            ],
            diagnostics=self._last_fill_diagnostics,
            had_fallbacks=self._had_fallbacks,
            num_seeded_solves=self._num_seeded_solves,
        )

    def _restore_from_snapshot(self, snapshot: PooledPlacementSnapshot) -> None:
        """Start the env pools from the layouts of a snapshot taken from a pool of the same objects."""
        assert snapshot.asset_names == sorted(asset.name for asset in self._objects), (
            f"Placement snapshot was filled for assets {snapshot.asset_names}, "
            f"not {sorted(asset.name for asset in self._objects)}"
        )
        assert (
            snapshot.num_envs == self._num_envs
        ), f"Placement snapshot was filled for {snapshot.num_envs} envs, not {self._num_envs}"
        assert (
            snapshot.pool_size == self._pool_size
        ), f"Placement snapshot was filled for pool size {snapshot.pool_size}, not {self._pool_size}"
        assets_by_name = {asset.name: asset for asset in self._objects}
        self._env_pools = [
            EnvLayoutPool([layout.to_result(assets_by_name) for layout in layouts])
            for layouts in snapshot.layouts_per_env
        ]
        self._last_fill_diagnostics = snapshot.diagnostics
        self._had_fallbacks = snapshot.had_fallbacks
        self._num_seeded_solves = snapshot.num_seeded_solves

    def _available_per_env(self) -> list[int]:
        """Number of unread layouts in each env's pool (length num_envs)."""
        return [pool.available for pool in self._env_pools]

    def _total_available(self) -> int:
        """Total unread layouts across all env pools."""
        return sum(self._available_per_env())

    def _discard_consumed_layouts(self) -> None:
        """Drop consumed layouts from every env pool before appending new layouts."""
        for pool in self._env_pools:
            pool.discard_consumed()

    def _prepare_seeded_solve(self) -> None:
        """Give each seeded refill its own placement seed, so it neither replays this pool nor another seed's pool.

        The first solve keeps the base seed. Later solves derive the seed from (base seed, solve index) rather than
        offsetting it, which would reuse the first batch of a nearby base seed.
        """
        if self._base_placement_seed is None:
            return
        if self._num_seeded_solves == 0:
            self._placer.params.placement_seed = self._base_placement_seed
        else:
            self._placer.params.placement_seed = derive_seed(
                self._base_placement_seed, "pool_refill", self._num_seeded_solves
            )
        self._num_seeded_solves += 1

    def _solve_and_store(self, num_layouts: int) -> None:
        """Solve and store layouts until every env has target_num_layouts_per_env unread layouts.

        The first batch solves candidates for every env; each later batch only for the envs that are still short.
        Bounded by max_pool_fill_batches; raises if the target cannot be met.
        """
        self._discard_consumed_layouts()
        self._last_fill_diagnostics = PlacementDiagnostics(self._num_envs)
        target_num_layouts_per_env = max(1, (num_layouts + self._num_envs - 1) // self._num_envs)
        max_solve_batches = self._placer.params.max_pool_fill_batches

        refill_attempts: int | None = None
        for batch_idx in range(max_solve_batches):
            missing_per_env = [target_num_layouts_per_env - available for available in self._available_per_env()]
            max_missing = max(missing_per_env)
            if max_missing <= 0:
                return

            short_env_ids = [env_id for env_id, missing in enumerate(missing_per_env) if missing > 0]
            batch_size = max_missing * self._num_envs
            allow_fallback = self._allow_best_loss_fallbacks and batch_idx == max_solve_batches - 1
            attempts_per_layout = self._placer.params.max_placement_attempts
            if batch_idx > 0:
                first_batch = self._last_fill_diagnostics.batches[0]
                refill_attempts = refill_attempts_per_layout(
                    first_batch.num_valid / max(first_batch.num_candidates, 1),
                    attempts_per_layout,
                    refill_attempts,
                    max_missing * len(short_env_ids),
                    self._pool_size * REFILL_CANDIDATE_BUDGET_PER_LAYOUT,
                )
                attempts_per_layout = refill_attempts
            with Timer("placement"):
                ranked_results_per_env, layouts_per_env = self._solve_env_ranked_layouts(
                    batch_size, short_env_ids, attempts_per_layout
                )
            self._last_fill_diagnostics.batches.append(self._placer.last_batch_validation_diagnostics)
            self._store_env_matched_results(
                ranked_results_per_env,
                layouts_per_env,
                allow_fallback=allow_fallback,
                target_num_layouts_per_env=target_num_layouts_per_env,
            )

            if min(self._available_per_env()) >= target_num_layouts_per_env:
                return

        raise PlacementPoolFillError(
            f"Placement pool could not fill {target_num_layouts_per_env} layouts per env after "
            f"{max_solve_batches} solve batches. Available per env: {self._available_per_env()}.\n"
            f"{self._last_fill_diagnostics.format_summary()}",
            self._last_fill_diagnostics,
        )

    def _solve_env_ranked_layouts(
        self, num_layouts: int, env_ids: list[int] | None = None, attempts_per_layout: int | None = None
    ) -> tuple[list[list[PlacementResult]], int]:
        """Solve ranked layouts tied to each env's actual object geometry.

        Returns ranked candidate lists per real env so the pool can store
        multiple layouts for each env without treating candidate rows as
        environments. Envs outside ``env_ids`` (None solves every env) get empty lists. Each env solves
        ``attempts_per_layout`` candidates per layout, or ``max_placement_attempts`` when None.
        """
        layouts_per_env = max(1, (num_layouts + self._num_envs - 1) // self._num_envs)
        self._prepare_seeded_solve()

        with torch.inference_mode(False):
            ranked_results_per_env = self._placer.place_ranked_per_env(
                self._objects,
                num_envs=self._num_envs,
                results_per_env=layouts_per_env,
                collision_objects=self._collision_objects,
                env_ids=env_ids,
                attempts_per_result=attempts_per_layout,
            )

        return ranked_results_per_env, layouts_per_env

    def _store_env_matched_results(
        self,
        ranked_results_per_env: list[list[PlacementResult]],
        layouts_per_env: int,
        target_num_layouts_per_env: int,
        allow_fallback: bool = False,
    ) -> None:
        """Store each env's results into its pool, up to target_num_layouts_per_env unread layouts.

        Valid layouts are stored first; when allow_fallback is set, an env that is
        still short of target_num_layouts_per_env fills its remaining slots with
        the batch's best-ranked invalid results.
        """
        fallback_envs = []
        for cur_env in range(self._num_envs):
            env_results = ranked_results_per_env[cur_env][:layouts_per_env]
            valid_results = [r for r in env_results if r.success]
            missing = target_num_layouts_per_env - self._env_pools[cur_env].available
            if missing > 0:
                self._env_pools[cur_env].extend(valid_results[:missing])
            missing_after_valid = missing - len(valid_results)
            if allow_fallback and missing_after_valid > 0:
                fallback = [r for r in env_results if not r.success][:missing_after_valid]
                if fallback:
                    self._env_pools[cur_env].extend(fallback)
                    fallback_envs.append(cur_env)
                    self._had_fallbacks = True

        self._last_fill_diagnostics.fallback_envs.extend(fallback_envs)

        if fallback_envs:
            print(
                f"Falling back to best-loss layouts for envs: {fallback_envs}. Placement diagnostics of this fill:\n"
                f"{self._last_fill_diagnostics.format_summary()}"
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def sample_without_replacement(self, count: int) -> list[PlacementResult]:
        """Return the next count layouts as complete env rounds.

        Layouts are returned as complete rounds of
        [env_0, env_1, ..., env_{num_envs-1}] so each result maps to the
        absolute environment it was solved for.

        Args:
            count: Number of layouts to return. Must be a multiple of num_envs.
        """
        if count % self._num_envs != 0:
            raise ValueError(f"count must be a multiple of num_envs ({self._num_envs}), got {count}")

        layouts_per_env = count // self._num_envs
        if min(self._available_per_env()) < layouts_per_env:
            self._solve_and_store(max(self._pool_size, count))

        results: list[PlacementResult] = []
        for _ in range(layouts_per_env):
            for cur_env in range(self._num_envs):
                pool = self._env_pools[cur_env]
                if pool.available <= 0:
                    raise RuntimeError(
                        f"Placement pool: env {cur_env} has no more valid layouts. "
                        "The solver is not producing enough valid placements."
                    )
                results.append(pool.next())
        return results

    def sample_for_envs(self, env_ids: list[int]) -> dict[int, PlacementResult]:
        """Consume one layout for each requested absolute env id."""
        if any(env_id < 0 or env_id >= self._num_envs for env_id in env_ids):
            raise ValueError(f"env_ids must be in [0, {self._num_envs}); got {env_ids}")

        if any(self._env_pools[env_id].available < 1 for env_id in env_ids):
            self._solve_and_store(max(self._pool_size, len(env_ids)))

        results: dict[int, PlacementResult] = {}
        for env_id in env_ids:
            pool = self._env_pools[env_id]
            if pool.available <= 0:
                raise RuntimeError(
                    f"Placement pool: env {env_id} has no more valid layouts. "
                    "The solver is not producing enough valid placements."
                )
            results[env_id] = pool.next()
        return results

    @property
    def num_envs(self) -> int:
        """Number of environment pools managed by this placer."""
        return self._num_envs

    @property
    def had_fallbacks(self) -> bool:
        """Whether any pool refill accepted best-loss layouts that failed strict validation."""
        return self._had_fallbacks

    @property
    def last_fill_diagnostics(self) -> PlacementDiagnostics:
        """How the most recent fill went: the batches it validated and the environments given best-loss layouts."""
        return self._last_fill_diagnostics

    def sample_with_replacement(self, count: int) -> list[PlacementResult]:
        """Pick count layouts at random with replacement (non-consuming).

        Slot i picks from env i % num_envs's pool so each result matches its
        absolute env, using that env's RNG for a reproducible draw.
        """
        # Reads pool.layouts directly, ignoring the consumption cursor.
        results: list[PlacementResult] = []
        for i in range(count):
            cur_env = i % self._num_envs
            pool = self._env_pools[cur_env].layouts
            assert pool, f"Env {cur_env} has no valid layouts to sample from."
            results.append(self._env_rngs[cur_env].choice(pool))
        return results

    @property
    def remaining(self) -> int:
        """Number of complete env rounds available, i.e. the minimum unread count across env pools."""
        return min(self._available_per_env())

    @property
    def pool_size(self) -> int:
        """Number of layouts solved per batch when the pool is refilled."""
        return self._pool_size

    @property
    def total_remaining(self) -> int:
        """Total unread layouts across all env pools."""
        return self._total_available()

    # ------------------------------------------------------------------
    # Pool introspection for the offline layout validator (sim-free)
    # ------------------------------------------------------------------

    @property
    def objects(self) -> list[PlaceableAsset]:
        """All objects (including anchors) participating in relation solving."""
        return self._objects

    def layouts_per_env(self) -> list[list[PlacementResult]]:
        """Flattened list of every stored layout, grouped by env pool index."""
        return [list(pool.layouts) for pool in self._env_pools]
