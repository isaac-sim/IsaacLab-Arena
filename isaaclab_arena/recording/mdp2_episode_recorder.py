# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Combine Lab's completed episodes with metrics sampled before automatic reset."""

from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING, Any

from isaaclab_experimental import mdp2

from isaaclab_arena.recording.episode_results import append_episode_record, episode_record
from isaaclab_arena.recording.mdp2_episode_progress import MDP2EpisodeProgress, tasks_with_paths

if TYPE_CHECKING:
    from pathlib import Path

    from isaaclab_experimental.envs import MDP2RLEnv, MDP2RLEnvCfg

    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.mdp2_evaluation import MDP2EpisodeState
    from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderManager


def episode_metrics_cfg(builder: ArenaEnvBuilder | None, cfg: MDP2RLEnvCfg) -> object | None:
    """Configure Arena metrics that the Lab task does not already record as quantities."""
    if builder is None:
        return None
    from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderTermCfg
    from isaaclab_arena.utils.configclass import make_configclass

    task_terms = builder.arena_env.task.get_episode_recorder_terms()
    environment_terms = builder.arena_env.episode_recorder_terms
    recorded = {key for key, term in cfg.task.quantities.items() if term and term.record}
    duplicates = environment_terms.keys() & (task_terms.keys() | recorded)
    assert not duplicates, f"Duplicate episode metrics: {duplicates}"
    terms = {key: term for key, term in task_terms.items() if key not in recorded}
    terms.update(environment_terms)
    if not terms:
        return None
    fields = [(name, EpisodeRecorderTermCfg, term) for name, term in terms.items()]
    return make_configclass("EpisodeRecorderManagerCfg", fields)()


class MDP2EpisodeRecorder:
    """Join terminal samples with the corresponding Lab outcome and write one result per episode."""

    def __init__(
        self, env: MDP2RLEnv, state: MDP2EpisodeState, job_name: str, path: Path, metrics: EpisodeRecorderManager | None
    ):
        self.env = env
        self.state = state
        self.job_name = job_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
        self.path = path
        self.metrics = metrics
        self.progress = MDP2EpisodeProgress(env)
        self._terminal_metrics: dict[int, dict] = {}
        self._terminal_progress: dict[int, dict] = {}
        self._step_records: list[dict] = []
        self.quantity_names = [op.name.split(".", 1)[1] for op in env.mdp.ops[mdp2.Phase.QUANTITIES] if op.record]
        # Lab stores recorded quantities alongside the episode identity and duration.
        # By the time Arena reads a row, a duplicate key has already replaced the original value.
        lab_fields = {"world", "episode", "length", "terminated", "truncated"}
        if env.cfg.episode_budget is not None:
            if env.state.episode_number is not None:
                lab_fields.add("episode_number")
            if env.state.revision is not None:
                lab_fields.add("revision")
        for name in self.quantity_names:
            assert name not in lab_fields, f"Recorded quantity '{name}' would replace a Lab episode field. Rename it."
        self.timeout_name = next(
            (
                f"{path}.{key}" if path else key
                for path, task in tasks_with_paths(env.cfg.task)
                for key, term in task.terminations.items()
                if isinstance(term, mdp2.TimeLimit)
            ),
            None,
        )

    def before_reset(self) -> None:
        """Sample the outgoing episode while its scene and task state are still available."""
        lab = self.env
        done = lab.transition.done.torch
        if self.progress.repeated_paths and not self.progress.use_lab_events:
            self.progress.record_occurrences(lab, self.state.active_episode_mask, done)
        if self.metrics:
            self.metrics.post_step()
        if self.state.budgeted and not self.metrics and not self.progress.needs_terminal_values:
            return
        ended = done.nonzero().flatten()
        if not len(ended):
            return
        for env_id in ended.tolist():
            if self.metrics:
                episode = self.state.episode_before_reset(env_id)
                self._terminal_metrics[env_id] = self.metrics.term_values(env_id, episode)
            if self.progress.needs_terminal_values:
                self._terminal_progress[env_id] = self.progress.terminal_values(lab, env_id)
        if self.metrics:
            self.metrics.reset(ended)
        if not self.state.budgeted:
            self._step_records = _step_limited_records(lab, ended, self.progress, self.state)

    def write_completed(self, count: int) -> list[dict]:
        """Write only this step's finished episodes and return their rows for trajectory export."""
        if self.state.budgeted:
            # Lab appends one row per completed world, including worlds retiring on this step.
            rows = _rows({key: col[-count:] for key, col in self.env.episode_records().items()})
        else:
            rows, self._step_records = self._step_records, []
        assert len(rows) == count, "Each completed environment must have one episode record"
        if self.progress.use_lab_events:
            self.progress.read_episode_events(self.env.episode_events(), rows)
        results = []
        for raw in rows:
            row = self._report_row(raw)
            append_episode_record(self.path, row)
            results.append(row)
        return results

    def _report_row(self, raw: dict) -> dict:
        """Translate one Lab outcome into the common Arena result format."""
        lab = self.env
        env_id, episode = int(raw["world"]), int(raw["episode"])
        raw.update(self._terminal_progress.pop(env_id, {}))
        success = raw.get("termination/success")
        row = episode_record(
            job_name=self.job_name,
            env_id=env_id,
            episode_in_env=episode,
            seed=lab.cfg.seed,
            success=None if success is None else bool(success),
            episode_length=int(raw["length"]),
            language_instruction=self.state.get_language_instruction(),
        )
        row.update(terminated=bool(raw["terminated"]), truncated=bool(raw["truncated"]))
        reasons = [
            key.removeprefix("termination/") for key, value in raw.items() if key.startswith("termination/") and value
        ]
        if self.timeout_name and raw["truncated"] and row["episode_length"] >= lab.max_episode_length:
            reasons.append(self.timeout_name)
        row["termination_reasons"] = reasons
        reserved = set(row) | {"progress"}
        for key in self.quantity_names:
            assert key not in reserved, f"Recorded quantity '{key}' would replace an Arena episode field"
            row[key] = raw[key] if math.isfinite(raw[key]) else None
        metrics = self._terminal_metrics.pop(env_id, {})
        collisions = (reserved | row.keys()) & metrics.keys()
        assert not collisions, f"Duplicate episode metrics: {collisions}"
        row.update(metrics)
        progress = self.progress.episode_result(raw, env_id, lab.step_dt)
        if progress is not None:
            row["progress"] = progress
        return row


def _step_limited_records(
    lab: MDP2RLEnv, ended: torch.Tensor, progress: MDP2EpisodeProgress, state: MDP2EpisodeState
) -> list[dict]:
    """Read the same fields as episode_records() for runs without a fixed episode budget.

    TODO(peterd, IsaacLab#9821): Replace with Lab's per-step outcomes once available.
    Lab only allocates episode_records() when the number of episodes is known. Read the current
    step's completed environments before reset so memory stays bounded for long step-based runs.
    """
    columns = {
        "world": ended,
        "length": lab.episode_length_buf[ended],
        "terminated": lab.transition.terminated.torch[ended],
        "truncated": lab.transition.truncated.torch[ended],
    }
    for index, op in enumerate(lab.mdp.ops[mdp2.Phase.TERMINATIONS]):
        columns["termination/" + op.name.split(".", 1)[1]] = lab.transition.termination_terms.torch[ended, index]
    for op in lab.mdp.ops[mdp2.Phase.QUANTITIES]:
        if op.record:
            columns[op.name.split(".", 1)[1]] = lab.state.arrays[op.writes[0]].torch[ended]
    for path in progress.completed_paths:
        columns["progress/" + (path or "task")] = lab.state.arrays[mdp2.progress_field(path, "done_at")].torch[ended]
    if "" in progress.completed_paths:
        columns["progress/score"] = lab.state.arrays[mdp2.progress_field("", "score")].torch[ended]
    rows = _rows(columns)
    for row in rows:
        row["episode"] = state.get_episode_index(row["world"])
    return rows


def _rows(columns: dict[str, torch.Tensor]) -> list[dict[str, Any]]:
    """Copy Lab's per-column tensors to one report row per completed episode."""
    return [
        dict(zip(columns, values, strict=True))
        for values in zip(*(col.tolist() for col in columns.values()), strict=True)
    ]
