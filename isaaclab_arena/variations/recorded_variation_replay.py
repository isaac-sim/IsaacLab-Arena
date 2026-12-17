# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Bind recorded variation samples to enabled variation samplers."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from isaaclab_arena.variations.recorded_variation_samples import (
    RebuildVariationRecord,
    load_rebuild_variation_record,
    validate_recorded_variation_sample_keys,
)
from isaaclab_arena.variations.variation_base import (
    BuildTimeVariationBase,
    RunTimeVariationBase,
    get_enabled_variations_by_key,
)
from isaaclab_arena.variations.variation_replay_scheduler import VariationReplayScheduler

if TYPE_CHECKING:
    import torch

    from isaaclab_arena.variations.variation_base import VariationBase


def configure_recorded_variation_replay(
    source: str | Path,
    variations: dict[str, list[VariationBase]],
    *,
    build_time_only: bool = False,
) -> VariationReplayScheduler:
    """Bind recorded variation samples and return their shared episode scheduler.

    Args:
        source: Episode-result JSONL containing recorded samples.
        variations: Variations available in the environment.
        build_time_only: Reject recorded layouts and run-time samples before binding any replay sampler.

    Returns:
        Scheduler configured to assign and replay the loaded sample records.
    """
    variation_record = load_validated_variation_record(source, variations)
    enabled = get_enabled_variations_by_key(variations)
    if build_time_only:
        assert not variation_record.has_placement_samples, "MDP2 cannot replay recorded placement yet."
        assert not any(
            record.runtime_samples for record in variation_record.episode_records
        ), "MDP2 can replay build-time variations only. Remove recorded run-time samples from the replay file."
        enabled = {
            key: variation for key, variation in enabled.items() if isinstance(variation, BuildTimeVariationBase)
        }
    scheduler = VariationReplayScheduler(variation_record)
    _bind_variation_replay_samplers(enabled, variation_record, scheduler)
    return scheduler


def load_validated_variation_record(
    source: str | Path,
    variations: dict[str, list[VariationBase]],
) -> RebuildVariationRecord:
    """Load replay records and check their keys and values against the enabled variations.

    Args:
        source: Episode-result JSONL containing recorded samples.
        variations: Environment variations with the Run's overrides already applied.

    Returns:
        Validated records, without binding replay samplers or modifying assets.
    """
    enabled = get_enabled_variations_by_key(variations)
    variation_record = load_rebuild_variation_record(
        source,
        build_time_variation_keys={
            key for key, variation in enabled.items() if isinstance(variation, BuildTimeVariationBase)
        },
    )
    _validate_variation_replay(enabled, variation_record)
    return variation_record


def _validate_variation_replay(
    enabled: dict[str, VariationBase],
    variation_record: RebuildVariationRecord,
) -> None:
    """Validate sample keys, lifecycle phases, and recorded values."""
    validate_recorded_variation_sample_keys(variation_record, set(enabled))
    for variation_key, variation in enabled.items():
        appears_at_runtime = any(
            variation_key in episode_record.runtime_samples for episode_record in variation_record.episode_records
        )
        if isinstance(variation, BuildTimeVariationBase):
            assert not appears_at_runtime, f"Build-time variation {variation_key!r} cannot appear in run-time samples."
            if variation_record.has_placement_samples and variation.changes_object_geometry:
                # Recorded poses were solved for the object geometry of the recording build, so a value drawn live
                # could put an object of another shape at those poses.
                assert variation_key in variation_record.build_time_samples, (
                    f"The replayed record has placement samples but no '{variation_key}' value. Replay a record"
                    f" that holds both, or disable '{variation_key}' if the poses were recorded without it."
                )
        elif isinstance(variation, RunTimeVariationBase):
            assert (
                variation_key not in variation_record.build_time_samples
            ), f"Run-time variation {variation_key!r} cannot appear in build-time samples."

        try:
            if variation_key in variation_record.build_time_samples:
                variation.validate_replay_samples([variation_record.build_time_samples[variation_key]])
            elif appears_at_runtime:
                variation.validate_replay_samples(
                    [record.runtime_samples[variation_key] for record in variation_record.episode_records]
                )
        except Exception as error:
            error.add_note(f"Recorded values of variation {variation_key!r}")
            raise


def _bind_variation_replay_samplers(
    enabled: dict[str, VariationBase],
    variation_record: RebuildVariationRecord,
    scheduler: VariationReplayScheduler,
) -> None:
    """Replay recorded values while leaving absent enabled variations live-sampled."""
    for variation_key, variation in enabled.items():
        if isinstance(variation, BuildTimeVariationBase):
            if variation_key not in variation_record.build_time_samples:
                variation.set_replay_sampler(None)
                continue

            def build_time_replay_sampler(
                _num_samples: int,
                env_ids: torch.Tensor | None,
                *,
                variation_key: str = variation_key,
            ) -> list:
                assert env_ids is None, f"Build-time variation {variation_key!r} received per-env ids."
                return [variation_record.build_time_samples[variation_key]]

            variation.set_replay_sampler(build_time_replay_sampler)
            continue

        is_recorded = all(
            variation_key in episode_record.runtime_samples for episode_record in variation_record.episode_records
        )
        if not is_recorded:
            variation.set_replay_sampler(None)
            continue

        def runtime_replay_sampler(
            _num_samples: int,
            env_ids: torch.Tensor | None,
            *,
            variation_key: str = variation_key,
        ) -> list:
            assert env_ids is not None, f"Run-time variation {variation_key!r} requires per-env ids."
            return scheduler.runtime_sample_for(variation_key, env_ids.tolist())

        variation.set_replay_sampler(runtime_replay_sampler)
