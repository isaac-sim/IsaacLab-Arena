# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Arena's episode results from the episode records of an MDP2 environment."""

from __future__ import annotations

import json
import math
import torch
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from isaaclab_arena.mdp2.placement import LAYOUT_EVENT_NAME, LAYOUT_ROW
from isaaclab_arena.relations.runtime.placement_sampler import supports_recorded_placement
from isaaclab_arena.variations.mdp2_variation import REPLAY_ROW

if TYPE_CHECKING:
    from isaaclab_experimental import mdp2

    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.relations.runtime.placement_sampler import PlacementSample
    from isaaclab_arena.variations.mdp2_variation import MDP2VariationRecord
    from isaaclab_arena.variations.variation_recorder import VariationRecorder


@dataclass
class MDP2EpisodeResults:
    """Convert ``env.episode_records()`` to Arena episode results with replayable placement and variation samples.

    Results include task recorder terms with matching recorded quantities. They omit timestamps and progress.
    """

    seed: int | None
    """Seed of the environment."""

    variations: dict[str, MDP2VariationRecord]
    """Run-time variations by key, ``<asset_name>.<variation_name>``, whose recorded quantities hold their values."""

    build_time_samples: dict[str, Any]
    """Samples of the build-time variations by key, the same for every episode."""

    layouts: list[PlacementSample] | None
    """Layouts that the rows of the placement event's record column index, or None without recordable placement."""

    language_instruction: str | None = None
    """Instruction of the task, the same for every episode."""

    task_terms: tuple[str, ...] = ()
    """Names of the task's episode recorder terms. Each one whose name a record column has holds that column's value."""

    @classmethod
    def from_builder(
        cls,
        builder: ArenaEnvBuilder,
        task_cfg: mdp2.TaskCfg,
        recorder: VariationRecorder,
        variations: dict[str, MDP2VariationRecord],
    ) -> MDP2EpisodeResults:
        """Keep the build-time samples and the layout list that the placement event populates during the run."""
        arena = builder.arena_env
        layouts = None
        placement = task_cfg.events.get(LAYOUT_EVENT_NAME)
        if placement is not None and supports_recorded_placement(arena.get_placement_assets()):
            layouts = placement.term.torch.compute.layouts
        build_time_samples = {}
        for key, record in recorder.records.items():
            if key not in variations:
                sample = record.sample_for_episode(0, 0)
                if sample is not None:
                    build_time_samples[key] = sample.tolist() if isinstance(sample, torch.Tensor) else sample
        return cls(
            seed=builder.cfg.seed,
            variations=variations,
            build_time_samples=build_time_samples,
            layouts=layouts,
            language_instruction=arena.task.get_task_description(),
            task_terms=tuple(arena.task.get_episode_recorder_terms()),
        )

    def from_records(self, records: dict[str, torch.Tensor], job_name: str = "default") -> list[dict[str, Any]]:
        """Return the result of each recorded episode, in the order of the records.

        Args:
            records: The episode records, as ``MDP2RLEnv.episode_records()`` returns them.
            job_name: Name of the job that ran the episodes.

        Returns:
            One JSON-serializable result per episode.
        """
        columns = {name: values.tolist() for name, values in records.items()}
        results = []
        for k in range(len(columns["world"])):
            success = columns.get("termination/success")
            result: dict[str, Any] = {
                "job_name": job_name,
                "env_id": int(columns["world"][k]),
                "episode_in_env": int(columns["episode"][k]),
                "seed": self.seed,
                "success": None if success is None else bool(success[k]),
                "episode_length": int(columns["length"][k]),
                "language_instruction": self.language_instruction,
            }
            if REPLAY_ROW in columns:
                result["replay_source_record_index"] = int(columns[REPLAY_ROW][k])
            if self.layouts is not None:
                result["placement"] = self.layouts[int(columns[LAYOUT_ROW][k])].to_record()
            samples = dict(self.build_time_samples)
            for key, variation in self.variations.items():
                samples[key] = variation.to_sample([columns[column][k] for column in variation.value_columns])
            if samples:
                result["variations"] = samples
            for name in self.task_terms:
                if name in columns:
                    # As the episode recorder writes a term's NaN or infinity.
                    value = columns[name][k]
                    result[name] = value if math.isfinite(value) else None
            results.append(result)
        return results

    def write(
        self, path: str | Path, records: dict[str, torch.Tensor], job_name: str = "default"
    ) -> list[dict[str, Any]]:
        """Write the result of each recorded episode to a JSONL file, one per line, replacing the file.

        Args:
            path: Path of the JSONL file.
            records: The episode records, as ``MDP2RLEnv.episode_records()`` returns them.
            job_name: Name of the job that ran the episodes.

        Returns:
            The results written.
        """
        results = self.from_records(records, job_name)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(result, allow_nan=False) + "\n" for result in results), encoding="utf-8")
        return results
