# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Aggregate recorded evaluation artifacts into the report's data model.

This module is intentionally leaf-only: it reads JSONL records and filenames without importing the
evaluation, video, policy, environment, Isaac Sim, or Isaac Lab stacks.
"""

from __future__ import annotations

import functools
import math
import pathlib
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from isaaclab_arena.evaluation.episode_results_files import (
    DataIssue,
    find_episode_results_files,
    find_episode_video_files,
    parse_episode_results_filename,
    parse_episode_video_filename,
    read_episode_results,
)

COMPLETED_STATUS = "completed"
FAILED_STATUS = "failed"
DEFAULT_POLICY_SUFFIXES = ()

# Record fields rendered explicitly elsewhere, so excluded from per-episode metadata.
_METADATA_EXCLUDED_FIELDS = frozenset({"env_id", "episode_in_env", "success", "job_name", "progress"})
_PREDICATE_ARGUMENTS_PATTERN = re.compile(r"\(.*\)$")
_CONSECUTIVE_STEPS_PATTERN = re.compile(r"TrueForConsecutiveStepsCfg\((?P<predicate>.*), required_steps=\d+\)")
_SUBTASK_CRITERIA_PATTERN = re.compile(r"^subtask_(?P<index>\d+)/(?P<family>.+)$")
UNGROUPED_TASK = "(ungrouped)"


@dataclass(frozen=True)
class EpisodeIdentity:
    result_source: str
    rebuild_index: int
    env_index: int
    recorder_episode_index: int


@dataclass
class EpisodeSummary:
    identity: EpisodeIdentity
    episode_index: int
    video_by_camera: dict[str, str]
    record: dict[str, Any] = field(default_factory=dict)

    @property
    def env_index(self) -> int:
        return self.identity.env_index

    @property
    def rebuild_index(self) -> int:
        return self.identity.rebuild_index

    @property
    def success(self) -> bool | None:
        success = self.record.get("success")
        return success if isinstance(success, bool) else None

    @property
    def progress_fraction(self) -> float | None:
        # overall_score is recorded already normalized to [0, 1] by the progress tracker.
        score = _as_float(_progress(self.record).get("overall_score"))
        return None if score is None else max(0.0, min(1.0, score))

    @property
    def all_criteria_complete(self) -> bool | None:
        progress = self.record.get("progress")
        if not isinstance(progress, dict) or "all_complete" not in progress:
            return None
        all_complete = progress.get("all_complete")
        return all_complete if isinstance(all_complete, bool) else None

    @property
    def outcome_disagrees_with_progress(self) -> bool:
        success, complete = self.success, self.all_criteria_complete
        return success is not None and complete is not None and success != complete

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in self.record.items()
            if key not in _METADATA_EXCLUDED_FIELDS and value is not None
        }

    @property
    def tracked_event_occurrences(self) -> dict[str, list[int]]:
        """Read recurring observations, including configured events with zero occurrences."""
        progress = _progress(self.record)
        occurrences_by_event = {}
        names = progress.get("tracked_event_names", [])
        if isinstance(names, list):
            for name in names:
                if isinstance(name, str):
                    occurrences_by_event.setdefault(name, [])
        events = progress.get("tracked_events", [])
        if isinstance(events, list):
            for event in events:
                if not isinstance(event, dict):
                    continue
                name = event.get("name")
                step = _as_int(event.get("step"))
                if isinstance(name, str) and step is not None and step >= 0:
                    occurrences_by_event.setdefault(name, []).append(step)
        return occurrences_by_event

    @property
    def control_step_dt(self) -> float | None:
        """Return recorded simulation seconds per control step, when available."""
        value = _as_float(_progress(self.record).get("control_step_dt"))
        return value if value is not None and math.isfinite(value) and value > 0 else None

    @property
    def consecutive_step_summaries(self) -> list[ConsecutiveStepSummary]:
        """Read recorded temporal requirements for this episode's completion summary."""
        summaries = []
        requirements = _progress(self.record).get("consecutive_step_summary", [])
        if not isinstance(requirements, list):
            return summaries
        for requirement in requirements:
            if not isinstance(requirement, dict):
                continue
            count = _as_int(requirement.get("consecutive_steps"))
            required = _as_int(requirement.get("required_steps"))
            index = _as_int(requirement.get("predicate_index"))
            status = requirement.get("status")
            if (
                count is None
                or required is None
                or index is None
                or not 0 <= count <= required
                or required <= 0
                or index < 0
                or status not in ("waiting", "active", "completed")
            ):
                continue
            step = _as_int(requirement.get("first_satisfied_step"))
            summaries.append(
                ConsecutiveStepSummary(
                    criteria_name=str(requirement.get("criteria_name", "")),
                    sequence_name=str(requirement.get("sequence_name", "")),
                    predicate_index=index,
                    predicate_name=_base_predicate_name(requirement.get("predicate_name", "")),
                    consecutive_steps=count,
                    required_steps=required,
                    status=status,
                    first_satisfied_step=step if step is not None and step >= 0 else None,
                )
            )
        return summaries


@dataclass
class ConsecutiveStepSummary:
    """One temporal completion requirement recorded at the end of an episode."""

    criteria_name: str
    sequence_name: str
    predicate_index: int
    predicate_name: str
    consecutive_steps: int
    required_steps: int
    status: str
    first_satisfied_step: int | None


@dataclass
class FunnelStage:
    index: int
    name: str
    num_reached: int


@dataclass
class CompletionCriteriaFunnel:
    name: str
    num_instances: int
    stages: list[FunnelStage]


@dataclass
class PredicateSignal:
    index: int
    name: str
    triggered: bool
    step: int | None = None
    detail: str = ""
    blocked: bool = False


@dataclass
class CompletionCriteriaProgress:
    name: str
    family: str
    score: float
    """Recorded progress in [0, 1], normalized within the criteria."""
    is_complete: bool
    signals: list[PredicateSignal]
    blocked_predicates: list[str] = field(default_factory=list)

    @property
    def num_triggered(self) -> int:
        return sum(1 for signal in self.signals if signal.triggered)


@dataclass(frozen=True)
class RunExecutionReport:
    """Record whether one Run process completed and its process exit code."""

    run_name: str
    status: object
    process_exit_code: int


@dataclass
class JobSummary:
    name: str
    task: str
    policy: str
    cameras: list[str]
    episodes: list[EpisodeSummary]
    issues: list[DataIssue] = field(default_factory=list)

    _criteria_family_by_name: dict[str, str] = field(init=False, repr=False)
    _family_sequences: dict[str, dict[str, dict[int, str]]] = field(init=False, repr=False)
    """Predicate names by index, per sequence name, per criteria family."""
    _criteria_sequences: dict[str, dict[str, dict[int, str]]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._criteria_family_by_name, family_issues = _build_criteria_family_map(self.name, self.episodes)
        self._family_sequences, sequence_issues = _build_family_sequences(
            self.name, self.episodes, self._criteria_family_by_name
        )
        # Episode rows use only this exact criterion's observations across episodes.
        self._criteria_sequences, _ = _build_family_sequences(self.name, self.episodes, {})
        self.issues.extend(family_issues)
        self.issues.extend(sequence_issues)

    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    @property
    def num_successes(self) -> int:
        return sum(1 for episode in self.episodes if episode.success is True)

    @property
    def num_scored_episodes(self) -> int:
        return sum(1 for episode in self.episodes if episode.success is not None)

    @property
    def success_rate(self) -> float | None:
        return success_rate_from_values(episode.success for episode in self.episodes)

    @property
    def progress_fractions(self) -> list[float]:
        """Per-episode progress fractions, skipping episodes recorded without a progress score."""
        return [episode.progress_fraction for episode in self.episodes if episode.progress_fraction is not None]

    @property
    def mean_progress(self) -> float | None:
        return _mean(self.progress_fractions)

    @property
    def num_videos(self) -> int:
        return sum(len(episode.video_by_camera) for episode in self.episodes)

    @property
    def has_incomplete_sequence_data(self) -> bool:
        """Return whether any criterion attempt lacks names for its recorded sequence count."""
        for episode in self.episodes:
            names_by_criteria = _sequence_names_by_criteria(episode.record)
            for name, detail in _progress_criteria(episode.record).items():
                names = names_by_criteria[name]
                total = _as_int(detail.get("total_sequences"))
                if not names or (total is not None and len(names) < total):
                    return True
        return False

    @functools.cached_property
    def funnels(self) -> list[CompletionCriteriaFunnel]:
        instances_by_sequence: dict[tuple[str, str], set[tuple[int, int, str]]] = defaultdict(set)
        reached_by_sequence_index: dict[tuple[str, str, int], set[tuple[int, int, str]]] = defaultdict(set)
        for episode in self.episodes:
            for criteria_name, sequence_names in _sequence_names_by_criteria(episode.record).items():
                family = self._criteria_family_by_name.get(criteria_name, criteria_name)
                instance = (episode.env_index, episode.episode_index, criteria_name)
                for sequence_name in sequence_names:
                    instances_by_sequence[(family, sequence_name)].add(instance)
            for criteria_name, sequence_name, index, _ in _indexed_events(episode.record):
                family = self._criteria_family_by_name.get(criteria_name, criteria_name)
                instance = (episode.env_index, episode.episode_index, criteria_name)
                reached_by_sequence_index[(family, sequence_name, index)].add(instance)

        funnels = []
        for family in sorted(self._family_sequences):
            sequences = self._family_sequences[family]
            for sequence_name in sorted(sequences):
                predicate_names = sequences[sequence_name]
                stages = [
                    FunnelStage(
                        index=index,
                        name=predicate_names[index],
                        num_reached=len(reached_by_sequence_index[(family, sequence_name, index)]),
                    )
                    for index in sorted(predicate_names)
                ]
                funnels.append(
                    CompletionCriteriaFunnel(
                        name=family if len(sequences) == 1 else f"{family}/{sequence_name}",
                        num_instances=len(instances_by_sequence[(family, sequence_name)]),
                        stages=stages,
                    )
                )
        return funnels

    def criteria_for(self, episode: EpisodeSummary) -> list[CompletionCriteriaProgress]:
        criteria_by_name = _progress_criteria(episode.record)
        sequence_names_by_criteria = _sequence_names_by_criteria(episode.record)
        names = list(criteria_by_name) if criteria_by_name else sorted(sequence_names_by_criteria)
        results = []
        fired = {
            (criteria_name, sequence_name, index): event
            for criteria_name, sequence_name, index, event in _indexed_events(episode.record)
        }
        for name in names:
            detail = criteria_by_name.get(name, {}) if criteria_by_name else {}
            family = self._criteria_family_by_name.get(name, name)
            sequences = self._criteria_sequences.get(name, {})
            show_sequence_names = len(self._family_sequences.get(family, {})) > 1
            active_predicates = detail.get("active_predicates") or {}
            signals = []
            blocked_predicates = []
            for sequence_name in sorted(sequence_names_by_criteria[name]):
                predicate_names = sequences[sequence_name]
                active_predicate = active_predicates.get(sequence_name)
                active_name = _base_predicate_name(active_predicate) if active_predicate else None
                label_prefix = f"{sequence_name}/" if show_sequence_names else ""
                matched_blocked = False
                for index in sorted(predicate_names):
                    event = fired.get((name, sequence_name, index))
                    blocked = event is None and predicate_names[index] == active_name
                    matched_blocked = matched_blocked or blocked
                    signals.append(
                        PredicateSignal(
                            index=index,
                            name=label_prefix + predicate_names[index],
                            triggered=event is not None,
                            step=_as_int(event.get("step")) if event is not None else None,
                            detail=str(event.get("predicate_name", "")) if event is not None else "",
                            blocked=blocked,
                        )
                    )
                if active_name is not None and not matched_blocked:
                    blocked_predicates.append(label_prefix + active_name)
            results.append(
                CompletionCriteriaProgress(
                    name=name,
                    family=family,
                    score=_as_float(detail.get("score")) or 0.0 if isinstance(detail, dict) else 0.0,
                    is_complete=bool(detail.get("is_complete", False)) if isinstance(detail, dict) else False,
                    signals=signals,
                    blocked_predicates=blocked_predicates,
                )
            )
        return results


@dataclass
class TaskSummary:
    name: str
    jobs: list[JobSummary]

    def job_for_policy(self, policy: str) -> JobSummary | None:
        for job in self.jobs:
            if job.policy == policy:
                return job
        return None

    @property
    def num_episodes(self) -> int:
        return sum(job.num_episodes for job in self.jobs)


@dataclass
class ExperimentSummary:
    title: str
    tasks: list[TaskSummary]
    policies: list[str]
    run_executions: list[RunExecutionReport] = field(default_factory=list)
    grouping_source: str = "none"
    issues: list[DataIssue] = field(default_factory=list)

    @property
    def jobs(self) -> list[JobSummary]:
        return [job for task in self.tasks for job in task.jobs]

    @property
    def num_episodes(self) -> int:
        return sum(job.num_episodes for job in self.jobs)

    @property
    def num_videos(self) -> int:
        return sum(job.num_videos for job in self.jobs)

    @property
    def is_grouped(self) -> bool:
        return self.grouping_source != "none" and bool(self.policies)

    def success_rate_for_policy(self, policy: str) -> float | None:
        jobs = [job for job in self.jobs if job.policy == policy]
        scored = sum(job.num_scored_episodes for job in jobs)
        return None if scored == 0 else sum(job.num_successes for job in jobs) / scored

    def mean_progress_for_policy(self, policy: str) -> float | None:
        return _mean([fraction for job in self.jobs if job.policy == policy for fraction in job.progress_fractions])

    def num_episodes_for_policy(self, policy: str) -> int:
        return sum(job.num_episodes for job in self.jobs if job.policy == policy)

    @property
    def overall_success_rate(self) -> float | None:
        scored = sum(job.num_scored_episodes for job in self.jobs)
        return None if scored == 0 else sum(job.num_successes for job in self.jobs) / scored

    @property
    def overall_mean_progress(self) -> float | None:
        return _mean([fraction for job in self.jobs for fraction in job.progress_fractions])

    @property
    def num_progress_episodes(self) -> int:
        return sum(len(job.progress_fractions) for job in self.jobs)


@dataclass
class _ScannedJob:
    name: str
    cameras: list[str]
    episodes: list[EpisodeSummary]
    issues: list[DataIssue]


def run_status_to_lowercase_string(status: object) -> str:
    """Return a run status string or enum value as a lowercase string."""
    value = getattr(status, "value", status)
    return str(value).lower()


def is_failed_execution(execution: RunExecutionReport) -> bool:
    """Return whether a run execution record describes a failed run."""
    return run_status_to_lowercase_string(execution.status) == FAILED_STATUS


def is_completed_execution(execution: RunExecutionReport) -> bool:
    """Return whether a run execution record describes a completed run."""
    return run_status_to_lowercase_string(execution.status) == COMPLETED_STATUS


def _base_predicate_name(predicate_name: object) -> str:
    """Extract the underlying predicate name from a recorded progress description."""
    predicate_description = str(predicate_name)
    temporal_requirement = _CONSECUTIVE_STEPS_PATTERN.fullmatch(predicate_description)
    if temporal_requirement is not None:
        predicate_description = temporal_requirement.group("predicate")
    return _PREDICATE_ARGUMENTS_PATTERN.sub("", predicate_description)


def _candidate_family_name(criteria_name: str) -> str:
    match = _SUBTASK_CRITERIA_PATTERN.match(criteria_name)
    return criteria_name if match is None else match.group("family")


def _build_criteria_family_map(
    job_name: str,
    episodes: list[EpisodeSummary],
) -> tuple[dict[str, str], list[DataIssue]]:
    exact_names = sorted(_criteria_names(episodes))
    candidates: dict[str, list[str]] = defaultdict(list)
    for name in exact_names:
        candidates[_candidate_family_name(name)].append(name)

    issues = []
    family_by_name: dict[str, str] = {}
    for candidate, names in sorted(candidates.items()):
        if len(names) == 1:
            family_by_name[names[0]] = names[0]
            continue
        if _criteria_names_are_compatible(episodes, names):
            for name in names:
                family_by_name[name] = candidate
        else:
            issues.append(
                DataIssue(
                    job_name or ".",
                    f"completion criteria family '{candidate}' has conflicting predicate sequences; showing exact"
                    " criteria",
                )
            )
            for name in names:
                family_by_name[name] = name
    return family_by_name, issues


def _build_family_sequences(
    job_name: str,
    episodes: list[EpisodeSummary],
    family_by_name: dict[str, str],
) -> tuple[dict[str, dict[str, dict[int, str]]], list[DataIssue]]:
    sequences: dict[str, dict[str, dict[int, str]]] = defaultdict(dict)
    names_by_sequence_index: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    for episode in episodes:
        for criteria_name, sequence_names in _sequence_names_by_criteria(episode.record).items():
            family = family_by_name.get(criteria_name, criteria_name)
            for sequence_name in sequence_names:
                sequences[family].setdefault(sequence_name, {})
        for criteria_name, sequence_name, index, event in _indexed_events(episode.record):
            family = family_by_name.get(criteria_name, criteria_name)
            names_by_sequence_index[(family, sequence_name, index)].add(
                _base_predicate_name(event.get("predicate_name", ""))
            )

    issues = []
    for (family, sequence_name, index), names in names_by_sequence_index.items():
        if len(names) > 1:
            issues.append(
                DataIssue(
                    job_name or ".",
                    f"completion criteria family '{family}' sequence '{sequence_name}' has multiple predicate names"
                    f" at index {index}: {sorted(names)}",
                )
            )
        sequences[family][sequence_name][index] = sorted(names)[0]
    return dict(sequences), issues


def _criteria_names_are_compatible(episodes: list[EpisodeSummary], criteria_names: list[str]) -> bool:
    names_by_sequence_index: dict[tuple[str, int], set[str]] = defaultdict(set)
    criteria_name_set = set(criteria_names)
    for episode in episodes:
        for criteria_name, sequence_name, index, event in _indexed_events(episode.record):
            if criteria_name in criteria_name_set:
                names_by_sequence_index[(sequence_name, index)].add(
                    _base_predicate_name(event.get("predicate_name", ""))
                )
    return all(len(names) <= 1 for names in names_by_sequence_index.values())


def _progress(record: dict[str, Any]) -> dict[str, Any]:
    progress = record.get("progress")
    return progress if isinstance(progress, dict) else {}


def _progress_criteria(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    criteria_by_name = _progress(record).get("criteria_by_name")
    return criteria_by_name if isinstance(criteria_by_name, dict) else {}


def _progress_events(record: dict[str, Any]) -> list[dict[str, Any]]:
    events = _progress(record).get("events")
    return [event for event in events if isinstance(event, dict)] if isinstance(events, list) else []


def _criteria_names(episodes: list[EpisodeSummary]) -> set[str]:
    names = set()
    for episode in episodes:
        names.update(_sequence_names_by_criteria(episode.record))
    return names


class _IndexedEvent(NamedTuple):
    """A predicate transition identified by criterion, sequence, and position."""

    criteria_name: str
    sequence_name: str
    predicate_index: int
    event: dict[str, Any]


def _indexed_events(record: dict[str, Any]) -> Iterator[_IndexedEvent]:
    """Yield (criteria name, sequence name, predicate index, event) for events that record all three keys.

    Args:
        record: Episode record containing named predicate events.
    """
    for event in _progress_events(record):
        criteria_name = event.get("criteria_name")
        sequence_name = event.get("sequence_name")
        index = _as_int(event.get("predicate_index"))
        if criteria_name is not None and sequence_name is not None and index is not None:
            yield _IndexedEvent(str(criteria_name), str(sequence_name), index, event)


def _sequence_names_by_criteria(record: dict[str, Any]) -> dict[str, set[str]]:
    """Map each criteria name to its sequence names, including sequences that emitted no event.

    Args:
        record: Episode record containing criterion progress and predicate events.
    """
    sequence_names = {
        name: set(detail.get("active_predicates") or {}) for name, detail in _progress_criteria(record).items()
    }
    for criteria_name, sequence_name, _, _ in _indexed_events(record):
        sequence_names.setdefault(criteria_name, set()).add(sequence_name)
    return sequence_names


def success_rate_from_values(success_values: Iterable[bool | None]) -> float | None:
    """Return the fraction of successful episodes among those recorded with a success value.

    Args:
        success_values: Each episode's success value; None means the episode was recorded without one.

    Returns:
        The success rate, or None when no episode has a success value.
    """
    scored_success_values = [success for success in success_values if success is not None]
    if not scored_success_values:
        return None
    return sum(success is True for success in scored_success_values) / len(scored_success_values)


def subtask_completion(record: dict[str, Any]) -> dict[int, bool]:
    """Return whether each subtask of a composite task was completed in an episode, keyed by subtask index.

    A subtask counts as completed when all its ``subtask_<i>/...`` criteria sets are complete. A record of a task
    without subtasks gives an empty dict.

    Args:
        record: One episode's record from the episode results.
    """
    completion_by_subtask: dict[int, bool] = {}
    for criteria_name, criteria in _progress_criteria(record).items():
        match = _SUBTASK_CRITERIA_PATTERN.match(criteria_name)
        if match is None:
            continue
        subtask_index = int(match.group("index"))
        criteria_is_complete = isinstance(criteria, dict) and criteria.get("is_complete") is True
        completion_by_subtask[subtask_index] = completion_by_subtask.get(subtask_index, True) and criteria_is_complete
    return completion_by_subtask


def subtask_success_rates(records: Iterable[dict[str, Any]]) -> dict[int, float | None]:
    """Return each subtask's success rate over the episodes, keyed by subtask index in ascending order.

    An episode that did not record a subtask does not count toward that subtask's rate. Records of tasks without
    subtasks give an empty dict.

    Args:
        records: The episodes' records from the episode results.
    """
    completion_by_episode = [subtask_completion(record) for record in records]
    subtask_indices: set[int] = set()
    for completion_by_subtask in completion_by_episode:
        subtask_indices.update(completion_by_subtask)
    return {
        subtask_index: success_rate_from_values(
            completion_by_subtask.get(subtask_index) for completion_by_subtask in completion_by_episode
        )
        for subtask_index in sorted(subtask_indices)
    }


def _mean(values: list[float]) -> float | None:
    """Return the mean of ``values``, or None when there is nothing to average."""
    return None if not values else sum(values) / len(values)


def _as_int(value: object) -> int | None:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None


def _as_float(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _job_name_for_path(path: pathlib.Path, root: pathlib.Path) -> str:
    relative = path.relative_to(root)
    return "" if relative.parent == pathlib.Path(".") else str(relative.parent)


def _validate_record(record: dict[str, Any], path: pathlib.Path, root: pathlib.Path) -> tuple[int, int] | DataIssue:
    display_path = str(path.relative_to(root))
    env_id = _as_int(record.get("env_id"))
    episode = _as_int(record.get("episode_in_env"))
    if env_id is None:
        return DataIssue(display_path, "record missing integer env_id")
    if episode is None:
        return DataIssue(display_path, "record missing integer episode_in_env")
    return env_id, episode


def _scan_results(root: pathlib.Path) -> tuple[dict[str, dict[EpisodeIdentity, dict[str, Any]]], list[DataIssue]]:
    results: dict[str, dict[EpisodeIdentity, dict[str, Any]]] = defaultdict(dict)
    issues: list[DataIssue] = []
    for path in find_episode_results_files(root):
        parsed = parse_episode_results_filename(path.name)
        assert parsed is not None, f"'{path.name}' was matched as a results file but did not parse"
        job = _job_name_for_path(path, root)
        source = str(path.relative_to(root)) if parsed.rank_index is not None else ""
        records, read_issues = read_episode_results(path, root)
        issues.extend(read_issues)
        for record in records:
            validated = _validate_record(record, path, root)
            if isinstance(validated, DataIssue):
                issues.append(validated)
                continue
            env_id, episode_in_env = validated
            identity = EpisodeIdentity(source, parsed.rebuild_index, env_id, episode_in_env)
            if identity in results[job]:
                issues.append(DataIssue(str(path.relative_to(root)), "duplicate episode record ignored"))
                continue
            results[job][identity] = record
    return dict(results), issues


def _scan_videos(
    root: pathlib.Path,
) -> tuple[dict[str, dict[tuple[int, int, int], dict[str, str]]], dict[str, list[str]]]:
    videos: dict[str, dict[tuple[int, int, int], dict[str, str]]] = defaultdict(lambda: defaultdict(dict))
    cameras_by_job: dict[str, list[str]] = defaultdict(list)
    for path in find_episode_video_files(root):
        parsed = parse_episode_video_filename(path.name)
        assert parsed is not None, f"'{path.name}' was matched as a video file but did not parse"
        job = _job_name_for_path(path, root)
        key = (parsed.rebuild_index, parsed.env_index, parsed.episode_index)
        videos[job][key][parsed.camera_name] = str(path.relative_to(root))
        if parsed.camera_name not in cameras_by_job[job]:
            cameras_by_job[job].append(parsed.camera_name)
    return {job: dict(entries) for job, entries in videos.items()}, dict(cameras_by_job)


def _scan_jobs(root: pathlib.Path) -> tuple[list[_ScannedJob], list[DataIssue]]:
    root = pathlib.Path(root)
    results, result_issues = _scan_results(root)
    videos, cameras_by_job = _scan_videos(root)
    issues = list(result_issues)
    jobs = []
    for job in sorted(set(results) | set(videos)):
        job_results = results.get(job, {})
        job_videos = videos.get(job, {})
        result_keys_by_video_key: dict[tuple[int, int, int], list[EpisodeIdentity]] = defaultdict(list)
        for identity in job_results:
            result_keys_by_video_key[
                (identity.rebuild_index, identity.env_index, identity.recorder_episode_index)
            ].append(identity)

        episodes_by_env: dict[int, list[tuple[EpisodeIdentity, dict[str, Any], dict[str, str]]]] = defaultdict(list)
        consumed_video_keys: set[tuple[int, int, int]] = set()
        for identity, record in job_results.items():
            video_key = (identity.rebuild_index, identity.env_index, identity.recorder_episode_index)
            same_record_keys = result_keys_by_video_key[video_key]
            if len(same_record_keys) == 1:
                video_by_camera = job_videos.get(video_key, {})
                consumed_video_keys.add(video_key)
            else:
                video_by_camera = {}
                issues.append(
                    DataIssue(
                        job or ".",
                        "multiple rank records share one video key; leaving videos unpaired for that key",
                    )
                )
            episodes_by_env[identity.env_index].append((identity, record, video_by_camera))

        for video_key, video_by_camera in job_videos.items():
            if video_key in consumed_video_keys:
                continue
            rebuild_index, env_index, recorder_episode_index = video_key
            identity = EpisodeIdentity("", rebuild_index, env_index, recorder_episode_index)
            episodes_by_env[env_index].append((identity, {}, video_by_camera))

        episodes = []
        for env_index in sorted(episodes_by_env):
            env_entries = sorted(
                episodes_by_env[env_index],
                key=lambda item: (
                    item[0].rebuild_index,
                    item[0].recorder_episode_index,
                    item[0].result_source,
                ),
            )
            for display_episode_index, (identity, record, video_by_camera) in enumerate(env_entries):
                episodes.append(
                    EpisodeSummary(
                        identity=identity,
                        episode_index=display_episode_index,
                        video_by_camera=video_by_camera,
                        record=record,
                    )
                )
        jobs.append(
            _ScannedJob(
                name=job,
                cameras=sorted(cameras_by_job.get(job, [])),
                episodes=episodes,
                issues=[issue for issue in issues if issue.path == (job or ".")],
            )
        )
    return jobs, issues


def _infer_task_and_policy_labels_with_source(
    job_names: list[str],
    policy_suffixes: tuple[str, ...] = DEFAULT_POLICY_SUFFIXES,
) -> tuple[dict[str, tuple[str, str]] | None, str]:
    labels = _infer_labels_from_explicit_suffixes(job_names, policy_suffixes)
    if labels is not None:
        return labels, "policy_suffixes"
    labels = _infer_labels_from_repeated_final_tokens(job_names)
    if labels is not None:
        return labels, "run_names"
    return None, "none"


def _infer_labels_from_explicit_suffixes(
    job_names: list[str],
    policy_suffixes: tuple[str, ...],
) -> dict[str, tuple[str, str]] | None:
    labels: dict[str, tuple[str, str]] = {}
    suffixes = tuple(sorted((suffix for suffix in policy_suffixes if suffix), key=len, reverse=True))
    if not suffixes:
        return None
    for job_name in job_names:
        for suffix in suffixes:
            marker = f"_{suffix}"
            if job_name.endswith(marker) and len(job_name) > len(marker):
                labels[job_name] = (job_name[: -len(marker)], suffix)
                break
        else:
            return None
    return labels if labels else None


def _infer_labels_from_repeated_final_tokens(job_names: list[str]) -> dict[str, tuple[str, str]] | None:
    final_tokens: dict[str, int] = defaultdict(int)
    split_names: dict[str, tuple[str, str]] = {}
    for job_name in job_names:
        task, separator, policy = job_name.rpartition("_")
        if not separator or not task or not policy:
            return None
        split_names[job_name] = (task, policy)
        final_tokens[policy] += 1
    if len(final_tokens) < 2:
        return None
    policies_by_task: dict[str, set[str]] = defaultdict(set)
    for task, policy in split_names.values():
        policies_by_task[task].add(policy)
    if not any(len(policies) > 1 for policies in policies_by_task.values()):
        return None
    return split_names


def _resolve_job_labels(
    job_names: list[str],
    policy_suffixes: tuple[str, ...] = DEFAULT_POLICY_SUFFIXES,
) -> tuple[dict[str, tuple[str, str]], str]:
    inferred, source = (
        _infer_task_and_policy_labels_with_source(job_names, policy_suffixes) if job_names else (None, "none")
    )
    if inferred is None:
        return {job_name: (job_name or UNGROUPED_TASK, "") for job_name in job_names}, "none"

    labels = {job_name: (job_name or UNGROUPED_TASK, "") for job_name in job_names}
    labels.update(inferred)
    return labels, source


def build_experiment_summary(
    root: str | pathlib.Path,
    title: str,
    run_executions: list[RunExecutionReport] | None = None,
    policy_suffixes: tuple[str, ...] = DEFAULT_POLICY_SUFFIXES,
) -> ExperimentSummary:
    """Scan ``root`` and aggregate recorded results into the report's data model."""
    root = pathlib.Path(root)
    scanned, issues = _scan_jobs(root)
    run_executions = list(run_executions or [])
    failed_run_names = {
        run_execution.run_name for run_execution in run_executions if is_failed_execution(run_execution)
    }
    scanned = [entry for entry in scanned if entry.name not in failed_run_names]

    labels, grouping_source = _resolve_job_labels([entry.name for entry in scanned], policy_suffixes)
    jobs_by_task: dict[str, list[JobSummary]] = {}
    for scanned_job in scanned:
        task, policy = labels[scanned_job.name]
        jobs_by_task.setdefault(task, []).append(
            JobSummary(
                name=scanned_job.name,
                task=task,
                policy=policy,
                cameras=scanned_job.cameras,
                episodes=scanned_job.episodes,
                issues=scanned_job.issues,
            )
        )

    tasks = [
        TaskSummary(name=task, jobs=sorted(jobs_by_task[task], key=lambda job: (job.policy, job.name)))
        for task in sorted(jobs_by_task)
    ]
    policies = sorted({job.policy for task in tasks for job in task.jobs if job.policy})
    return ExperimentSummary(
        title=title,
        tasks=tasks,
        policies=policies,
        run_executions=run_executions,
        grouping_source=grouping_source,
        issues=issues,
    )
