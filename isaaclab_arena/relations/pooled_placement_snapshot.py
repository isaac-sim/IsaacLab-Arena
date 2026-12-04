# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""A filled placement pool as plain data, so a pool solved in one process can seed the pool of another."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from isaaclab_arena.relations.placement_diagnostics import PlacementDiagnostics
from isaaclab_arena.relations.placement_result import PlacementResult
from isaaclab_arena.relations.validation.types import PlacementValidationResults

if TYPE_CHECKING:
    from isaaclab_arena.relations.placement_asset import PlaceableAsset


@dataclass
class NamedPlacementResult:
    """A PlacementResult whose assets are replaced by their names, which stay valid in another process."""

    validation_results: PlacementValidationResults
    positions: dict[str, tuple[float, float, float]]
    final_loss: float
    attempts: int
    orientations: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_result(cls, result: PlacementResult) -> NamedPlacementResult:
        """Return ``result`` with each asset replaced by its name."""
        return cls(
            validation_results=result.validation_results,
            positions={asset.name: position for asset, position in result.positions.items()},
            final_loss=result.final_loss,
            attempts=result.attempts,
            orientations={asset.name: yaw for asset, yaw in result.orientations.items()},
        )

    def to_result(self, assets_by_name: dict[str, PlaceableAsset]) -> PlacementResult:
        """Return the result with each name replaced by the asset of that name in ``assets_by_name``."""
        return PlacementResult(
            validation_results=self.validation_results,
            positions={assets_by_name[name]: position for name, position in self.positions.items()},
            final_loss=self.final_loss,
            attempts=self.attempts,
            orientations={assets_by_name[name]: yaw for name, yaw in self.orientations.items()},
        )


@dataclass
class PooledPlacementSnapshot:
    """The layouts a pooled placer solved for each environment, with the state that describes that fill."""

    asset_names: list[str]
    """Names of the placed assets; a snapshot only seeds a pool of the same assets."""

    num_envs: int
    """Environments the pool was filled for."""

    pool_size: int
    """Layouts the fill targeted."""

    layouts_per_env: list[list[NamedPlacementResult]]
    """Unread layouts of each environment, in the order they are handed out."""

    diagnostics: PlacementDiagnostics
    """How the fill went."""

    had_fallbacks: bool
    """Whether the fill accepted best-loss layouts that fail a required check."""

    num_seeded_solves: int
    """Seeded solve batches the fill ran, so the next refill derives a seed no earlier batch used."""
