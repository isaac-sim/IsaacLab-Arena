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

from isaaclab_arena_relations.mdp2.placement import LAYOUT_ROW

if TYPE_CHECKING:
    from isaaclab_arena.mdp2.progress import MDP2Progress
    from isaaclab_arena_relations.mdp2.variations import MDP2Variation
    from isaaclab_arena_relations.runtime.placement_sampler import PlacementSample


@dataclass
class MDP2EpisodeResults:
    """Turns the episode records of an MDP2 environment, ``env.episode_records()``, into Arena's episode results.

    A result holds what a manager-based environment's episode recorder writes for an episode: the core fields
    ``job_name``, ``env_id``, ``episode_in_env``, ``seed``, ``success``, ``episode_length``, ``language_instruction``,
    and, when the episode replayed a recorded one, ``replay_source_record_index``; the layout of relation placement
    under ``placement``; the samples of the variations under ``variations``, so that
    ``ArenaEnvBuilderCfg.recorded_variation_samples_path`` replays them; the task's progress under ``progress``, for a
    task whose MDP2 config mirrors its completion criteria; and each of the task's episode recorder terms that the
    records hold as a recorded quantity of the same name. It holds no ``timestamp``, since the records do not keep when
    each episode ended.
    """

    seed: int
    """Seed of the environment."""

    variations: dict[str, MDP2Variation]
    """Run-time variations by key, ``<asset_name>.<variation_name>``, whose recorded quantities hold their values."""

    build_time_samples: dict[str, Any]
    """Samples of the build-time variations by key, the same for every episode."""

    layouts: list[PlacementSample] | None
    """Layouts that the rows of the placement event's record column index, or None without recordable placement."""

    language_instruction: str | None = None
    """Instruction of the task, the same for every episode."""

    progress: MDP2Progress | None = None
    """Builds the progress of the task's completion criteria, or None for a task whose MDP2 config does not mirror
    them."""

    task_terms: tuple[str, ...] = ()
    """Names of the task's episode recorder terms. Each one whose name a record column has holds that column's value."""

    replay_rows: tuple[str, ...] = ()
    """Record columns that hold the row of the replayed source record that each episode took: the placement row when
    placement replays recorded layouts, and the row of each variation that replays recorded samples. They take the rows
    in the same order, so the columns of an episode agree."""

    def from_records(
        self,
        records: dict[str, torch.Tensor],
        job_name: str = "default",
        events: dict[str, dict[str, torch.Tensor]] | None = None,
    ) -> list[dict[str, Any]]:
        """Return the result of each recorded episode, in the order of the records.

        Args:
            records: The episode records, as ``MDP2RLEnv.episode_records()`` returns them.
            job_name: Name of the job that ran the episodes.
            events: The times that tasks that repeat were done, as ``MDP2RLEnv.episode_events()`` returns them. Needed
                when the task has tracked events.

        Returns:
            One JSON-serializable result per episode.
        """
        from isaaclab_arena.mdp2.progress import tracked_events_by_episode

        columns = {name: values.tolist() for name, values in records.items()}
        tracked_events = None
        if self.progress is not None and self.progress.tracked_event_names:
            assert events is not None, "The task has tracked events: pass MDP2RLEnv.episode_events()"
            tracked_events = tracked_events_by_episode(
                {name: events[name] for name in self.progress.tracked_event_names}
            )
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
            if self.replay_rows:
                source_rows = {int(columns[name][k]) for name in self.replay_rows}
                assert (
                    len(source_rows) == 1
                ), f"Episode {k} took rows of different source records: {sorted(source_rows)}"
                result["replay_source_record_index"] = source_rows.pop()
            if self.layouts is not None:
                result["placement"] = self.layouts[int(columns[LAYOUT_ROW][k])].to_record()
            samples = dict(self.build_time_samples)
            for key, variation in self.variations.items():
                samples[key] = variation.to_sample(*(columns[column][k] for column in variation.value_columns))
            if samples:
                result["variations"] = samples
            if self.progress is not None:
                episode = (result["env_id"], result["episode_in_env"])
                episode_events = None if tracked_events is None else tracked_events.get(episode, [])
                result["progress"] = self.progress.episode_progress(columns, k, episode_events)
            for name in self.task_terms:
                if name in columns:
                    # As the episode recorder writes a term's NaN or infinity.
                    value = columns[name][k]
                    result[name] = value if math.isfinite(value) else None
            results.append(result)
        return results

    def write(
        self,
        path: str | Path,
        records: dict[str, torch.Tensor],
        job_name: str = "default",
        events: dict[str, dict[str, torch.Tensor]] | None = None,
    ) -> list[dict[str, Any]]:
        """Write the result of each recorded episode to a JSONL file, one per line, replacing the file.

        Args:
            path: Path of the JSONL file.
            records: The episode records, as ``MDP2RLEnv.episode_records()`` returns them.
            job_name: Name of the job that ran the episodes.
            events: The times that tasks that repeat were done, see ``from_records()``.

        Returns:
            The results written.
        """
        results = self.from_records(records, job_name, events)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(result, allow_nan=False) + "\n" for result in results), encoding="utf-8")
        return results
