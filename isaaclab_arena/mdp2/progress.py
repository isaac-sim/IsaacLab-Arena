# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Arena's task progress in MDP2 environments: the ``progress`` of each episode result, as manager-based environments
record it, from the steps at which MDP2 records that each subtask was done.

A task's MDP2 config mirrors each of its completion criteria as a subtask named after the criterion: a sequence of
milestones, one per predicate, named after the predicate's function, and, for named predicate sequences, one sequence
per name. The scores, names, and events then follow from the task's completion criteria, as Arena's progress tracker
computes them. Tracked events are subtasks beside the criteria that repeat and are tracked, ``mdp2.Milestone(...,
repeat=True, tracked=True)``, whose occurrences ``MDP2RLEnv.episode_events()`` holds.
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import State, Term

from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria, CriteriaCompletionMode
from isaaclab_arena.progress_tracking.progress_tracking_utils import DEFAULT_SEQUENCE_NAME, _predicate_repr
from isaaclab_arena.tasks.predicates.temporal import TrueForConsecutiveStepsCfg


@dataclass(frozen=True)
class ProgressPredicate:
    """A predicate of a completion criterion and the milestone that mirrors it in an MDP2 task."""

    name: str
    """The predicate as Arena's progress tracker names it in events and active predicates."""

    weight: float
    """Score of the predicate in its sequence, normalized so that the scores of a sequence sum to one."""

    path: str
    """Path of the milestone in the MDP2 task, whose record column ``progress/<path>`` holds the step it was done at."""

    required_steps: int | None
    """Consecutive steps that a ``TrueForConsecutiveStepsCfg`` predicate must hold, or None for another predicate."""


@dataclass(frozen=True)
class ProgressCriteria:
    """A completion criterion of a task, with the milestones of its predicates."""

    name: str
    """Name of the criterion, and of the subtask that mirrors it."""

    weight: float
    """Weight of the criterion in the task's overall score."""

    required_sequences: int
    """Sequences whose scores the criterion's score averages, the best ones: all of them, one, or K."""

    sequences: dict[str, tuple[ProgressPredicate, ...]]
    """Predicates of each of the criterion's sequences, in order, by sequence name."""


def milestone_names(predicates: Sequence[Any]) -> list[str]:
    """Return the names of the milestones that mirror a predicate sequence in an MDP2 task: the name of each
    predicate's function, that of the predicate it holds for a ``TrueForConsecutiveStepsCfg``, numbered from the second
    time it repeats."""
    names = []
    for predicate in predicates:
        inner = predicate.predicate if isinstance(predicate, TrueForConsecutiveStepsCfg) else predicate
        name = getattr(getattr(inner, "func", inner), "__name__", type(inner).__name__)
        names.append(name if name not in names else f"{name}_{names.count(name) + 1}")
    return names


def progress_criteria(criteria: Sequence[CompletionCriteria]) -> tuple[ProgressCriteria, ...]:
    """Describe a task's completion criteria with the paths of the milestones that mirror their predicates.

    Args:
        criteria: The completion criteria of the task, as its ``get_termination_cfg().success`` holds them.

    Returns:
        The criteria, their sequences, and their predicates, in order.
    """
    described = []
    for criterion in criteria:
        num_sequences = len(criterion.sequence_names)
        required = {
            CriteriaCompletionMode.ALL: num_sequences,
            CriteriaCompletionMode.ANY: 1,
            CriteriaCompletionMode.CHOOSE: criterion.K,
        }[criterion.logical]
        sequences = {}
        for sequence_name in criterion.sequence_names:
            sequence = criterion.get_sequence(sequence_name)
            prefix = criterion.name if sequence_name == DEFAULT_SEQUENCE_NAME else f"{criterion.name}.{sequence_name}"
            names = milestone_names([predicate for predicate, _ in sequence])
            sequences[sequence_name] = tuple(
                ProgressPredicate(
                    name=_predicate_repr(predicate),
                    weight=float(weight),
                    path=f"{prefix}.{name}",
                    required_steps=(
                        predicate.required_steps if isinstance(predicate, TrueForConsecutiveStepsCfg) else None
                    ),
                )
                for (predicate, weight), name in zip(sequence, names)
            )
        described.append(
            ProgressCriteria(
                name=criterion.name, weight=criterion.score, required_sequences=required, sequences=sequences
            )
        )
    return tuple(described)


def task_path(task: mdp2.TaskCfg, path: str) -> mdp2.TaskCfg | None:
    """Return the subtask of an MDP2 task at a dotted path, or None if it has none there."""
    for name in path.split("."):
        task = task.subtasks.get(name)
        if task is None:
            return None
    return task


def streak_quantity(path: str) -> str:
    """Return the name of the recorded quantity that holds the consecutive steps of a milestone at an episode's end."""
    return f"progress_streak__{path.replace('.', '__')}"


def _streak(value: torch.Tensor, active: torch.Tensor, done: torch.Tensor, streak: torch.Tensor) -> torch.Tensor:
    # As Arena's consecutive-step counters: they count while the predicate holds at its position, and keep their count
    # once the predicate is done.
    holding = (value > 0.5) & active
    streak.copy_(torch.where(done, streak, torch.where(holding, streak + 1.0, torch.zeros_like(streak))))
    return streak.clone()


streak = Term(torch=_streak, state={"streak": State()})
"""The consecutive steps at which ``value`` held while a milestone ran, kept once the milestone is done."""


def streak_quantities(task: mdp2.TaskCfg, criteria: Sequence[ProgressCriteria]) -> dict[str, mdp2.Quantity]:
    """Return recorded quantities that count the consecutive steps of each ``TrueForConsecutiveStepsCfg`` predicate's
    milestone in an MDP2 task.

    Args:
        task: The MDP2 task, whose milestones mirror the criteria.
        criteria: The task's completion criteria, see :func:`progress_criteria`.

    Returns:
        The quantities by :func:`streak_quantity` name.
    """
    quantities = {}
    for criterion in criteria:
        for predicates in criterion.sequences.values():
            for predicate in predicates:
                if predicate.required_steps is None:
                    continue
                milestone = task_path(task, predicate.path)
                quantities[streak_quantity(predicate.path)] = mdp2.Quantity(
                    streak,
                    inputs={
                        "value": milestone.done,
                        "active": mdp2.progress_field(predicate.path, "active"),
                        "done": mdp2.progress_field(predicate.path, "done"),
                    },
                    record=True,
                )
    return quantities


@dataclass(frozen=True)
class MDP2Progress:
    """Builds the ``progress`` of Arena's episode results from MDP2 episode records."""

    criteria: tuple[ProgressCriteria, ...]
    """The task's completion criteria, see :func:`progress_criteria`."""

    control_step_dt: float
    """Duration of a control step [s], which the progress of tracked events holds."""

    tracked_event_names: tuple[str, ...] = ()
    """Names of the task's tracked events, the subtasks that ``TaskBase.get_mdp2_tracked_events()`` returns."""

    def episode_progress(
        self, columns: dict[str, list[float]], k: int, tracked_events: list[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        """Return the progress of the ``k``-th recorded episode.

        Args:
            columns: The episode records, as lists by column.
            k: Row of the episode.
            tracked_events: The episode's tracked events, as ``{"name", "step"}`` in the order they occurred. Needed
                when the task has tracked events.

        Returns:
            The progress, as manager-based environments record it.
        """
        criteria_by_name, events, summary = {}, [], []
        weighted_score, total_weight = 0.0, 0.0
        for criterion in self.criteria:
            scores, active_predicates, completed = [], {}, 0
            for sequence_name, predicates in criterion.sequences.items():
                done_at = [int(columns[f"progress/{predicate.path}"][k]) for predicate in predicates]
                position = next((index for index, step in enumerate(done_at) if step < 0), len(predicates))
                scores.append(sum(predicate.weight for predicate in predicates[:position]))
                completed += position == len(predicates)
                active_predicates[sequence_name] = predicates[position].name if position < len(predicates) else None
                for index, (predicate, step) in enumerate(zip(predicates, done_at)):
                    if step >= 0:
                        events.append({
                            "step": step,
                            "criteria_name": criterion.name,
                            "sequence_name": sequence_name,
                            "predicate_index": index,
                            "predicate_name": predicate.name,
                            "score_delta": predicate.weight,
                        })
                    if predicate.required_steps is not None:
                        status = "completed" if index < position else "active" if index == position else "waiting"
                        summary.append({
                            "criteria_name": criterion.name,
                            "sequence_name": sequence_name,
                            "predicate_index": index,
                            "predicate_name": predicate.name,
                            "consecutive_steps": int(columns[streak_quantity(predicate.path)][k]),
                            "required_steps": predicate.required_steps,
                            "status": status,
                            "first_satisfied_step": step if step >= 0 else None,
                        })
            score = sum(sorted(scores, reverse=True)[: criterion.required_sequences]) / criterion.required_sequences
            criteria_by_name[criterion.name] = {
                "score": score,
                "is_complete": completed >= criterion.required_sequences,
                "completed_sequences": completed,
                "total_sequences": len(criterion.sequences),
                "active_predicates": active_predicates,
            }
            weighted_score += criterion.weight * score
            total_weight += criterion.weight
        progress: dict[str, Any] = {
            "overall_score": max(0.0, min(1.0, weighted_score / total_weight)) if total_weight > 0 else 0.0,
            "all_complete": int(columns["progress/task"][k]) >= 0,
            "criteria_by_name": criteria_by_name,
            # In the order the predicates were done, as the tracker emits them.
            "events": sorted(events, key=lambda event: event["step"]),
        }
        if self.tracked_event_names:
            assert tracked_events is not None, "The task has tracked events: pass the episode's tracked events"
            # As the tracker lists them: every tracked event of the task, whether or not it occurred.
            progress |= {
                "tracked_event_names": list(self.tracked_event_names),
                "tracked_events": tracked_events,
                "control_step_dt": self.control_step_dt,
            }
        if summary:
            progress["consecutive_step_summary"] = summary
        return progress


def tracked_events_by_episode(events: dict[str, dict[str, torch.Tensor]]) -> dict[tuple[int, int], list[dict]]:
    """Return the tracked events of each episode, by ``(world, episode)``, in the order they occurred.

    Args:
        events: The times that tasks that repeat were done, as ``MDP2RLEnv.episode_events()`` returns them.

    Returns:
        ``{"name", "step"}`` per occurrence, by the world and the episode they occurred in.
    """
    by_episode: dict[tuple[int, int], list[dict]] = {}
    for name, rows in events.items():
        for world, episode, step in zip(rows["world"].tolist(), rows["episode"].tolist(), rows["step"].tolist()):
            by_episode.setdefault((int(world), int(episode)), []).append({"name": name, "step": int(step)})
    for occurrences in by_episode.values():
        occurrences.sort(key=lambda occurrence: occurrence["step"])
    return by_episode
