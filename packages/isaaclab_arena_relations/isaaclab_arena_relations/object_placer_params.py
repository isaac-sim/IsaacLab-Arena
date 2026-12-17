# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field

from isaaclab_arena_relations.optimization.initializers.placement_initializer_base import InitializerType
from isaaclab_arena_relations.reachability_config import ReachabilityConfig
from isaaclab_arena_relations.relation_solver_params import RelationSolverParams


@dataclass
class ObjectPlacerParams:
    """Configuration parameters for ObjectPlacer."""

    solver_params: RelationSolverParams = field(default_factory=RelationSolverParams)
    """Parameters for the underlying RelationSolver."""

    initializer_type: InitializerType = InitializerType.ON_TREE
    """Which strategy seeds each candidate's starting positions before the solve."""

    random_yaw_init: bool = False
    """If True, give each non-anchor object a random fixed yaw about Z (uniform in [-pi, pi)) for
    scene variety. ClutterOn uses its own random_yaw setting. Not optimized; collision checks use the
    rotated box."""

    max_placement_attempts: int = 10
    """Number of candidate layouts solved and ranked per result. Higher values raise the chance a valid
    layout is found in the batched solve. Also bounds the refill batches in PooledObjectPlacer."""

    apply_positions_to_objects: bool = True
    """If True, automatically set solved positions on objects after placement."""

    verbose: bool = False
    """If True, print progress information and, after each check runs on a batch, its rejections with their measured
    violations. Each batch prints its rejection causes with their counts either way."""

    max_printed_rejections_per_cause: int | None = 3
    """With verbose, the most rejections printed for each cause of each check on a batch; the remaining ones are
    counted on one line. None prints every rejection. The placement diagnostics keep every rejection either way."""

    placement_seed: int | None = None
    """Random seed for reproducible placement. If None, uses current RNG state."""

    on_relation_z_tolerance_m: float = 5e-3
    """Tolerance (meters) for On-relation Z validation. Valid Z band is extended to
    (parent_top - tolerance, parent_top + clearance_m + tolerance]. Default 5e-3 accommodates solver residual."""

    resolve_on_reset: bool = True
    """If True, draw fresh layouts from the placement pool on each environment reset.
    If False, solve initial positions once and reuse them across all resets."""

    min_unique_layouts_per_env: int = 5
    """Number of unique pre-solved layouts per environment in the placement pool.
    The pool stores ``min_unique_layouts_per_env * num_envs`` valid layouts so each
    environment has many distinct configurations to draw from."""

    allow_best_loss_fallbacks: bool = True
    """Whether pooled placement may fill an environment's remaining slots with best-loss layouts when its last
    batch leaves it without enough valid layouts."""

    enabled_checks: set[str] | None = None
    """Check names to evaluate during placement. None runs every registered build-time check.
    Built-in names are PlacementCheck constants; externally-registered validators may add more."""

    required_checks: set[str] | None = None
    """Check names that must pass for a layout to count as valid (gates rejection/refill in the pool).
    None requires every enabled check; otherwise should be a subset of enabled_checks."""

    reachability_config: ReachabilityConfig = field(default_factory=ReachabilityConfig)
    """Tuning for the optional ``ik_reachable`` build-time check. See ReachabilityConfig for more details."""

    debug_visualize: bool = False
    """If True, stream every validated candidate layout to a spawned Rerun viewer window. Off by default."""

    debug_visualize_output_path: str | None = None
    """Path to record the debug visualization to as a Rerun ``.rrd`` file, for headless runs."""

    section_timer: Callable[[str], AbstractContextManager[object]] | None = field(
        default=None, metadata={"allow_config_override": False}
    )
    """Factory of a context manager that times a named section of placement, such as "optimize" or "validate", or
    None to time nothing."""

    def __post_init__(self) -> None:
        self.validate()

    def time_section(self, name: str) -> AbstractContextManager[object]:
        """Return a context manager that times the named placement section with section_timer, if one is set."""
        return nullcontext() if self.section_timer is None else self.section_timer(name)

    def validate(self) -> None:
        """Validate scalar placement controls."""
        assert isinstance(self.max_placement_attempts, int) and not isinstance(self.max_placement_attempts, bool)
        assert self.max_placement_attempts > 0, "max_placement_attempts must be positive"
        assert isinstance(self.min_unique_layouts_per_env, int) and not isinstance(
            self.min_unique_layouts_per_env, bool
        )
        assert self.min_unique_layouts_per_env > 0, "min_unique_layouts_per_env must be positive"
        assert (
            math.isfinite(self.on_relation_z_tolerance_m) and self.on_relation_z_tolerance_m >= 0
        ), "on_relation_z_tolerance_m must be finite and non-negative"
        assert (
            self.max_printed_rejections_per_cause is None or self.max_printed_rejections_per_cause >= 0
        ), "max_printed_rejections_per_cause must be None or non-negative"
        if self.enabled_checks is not None and self.required_checks is not None:
            extra = self.required_checks - self.enabled_checks
            assert not extra, f"required_checks must be a subset of enabled_checks; unexpected: {sorted(extra)}"
        for nested_params in (self.solver_params, self.reachability_config):
            validate = getattr(nested_params, "validate", None)
            if validate is not None:
                validate()
