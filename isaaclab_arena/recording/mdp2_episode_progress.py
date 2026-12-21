# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Translate Lab's task progress into Arena's episode report format.

Lab decides when a milestone is complete. Arena uses those completion steps to
build the same timelines and per-criterion summaries as a manager-based run.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator

from isaaclab_experimental import mdp2


def tasks_with_paths(task: mdp2.TaskCfg, path: str = "") -> Iterator[tuple[str, mdp2.TaskCfg]]:
    """Yield the root and its descendants using Lab's dotted progress paths."""
    yield path, task
    for name, child in task.subtasks.items():
        yield from tasks_with_paths(child, f"{path}.{name}" if path else name)


# TODO(peterd, 2026-12-21): Remove this check and terminal_values once IsaacLab#9821 supplies activation.
def needs_progress_before_reset(cfg) -> bool:
    """Capture only progress details that Lab will discard on reset."""
    records_events = cfg.episode_budget is not None and cfg.record_episode_events
    for _, task in tasks_with_paths(cfg.task):
        if task.hold > 1 or (task.repeat and not records_events):
            return True
    return any(_milestone_paths(cfg.task)) or sum(not child.tracked for child in cfg.task.subtasks.values()) > 1


def _milestone_paths(task: mdp2.TaskCfg, path: str = "") -> Iterator[str]:
    """Yield milestones in task order, excluding events tracked independently of success."""
    if task.tracked:
        return
    if task.done is not None and path:
        yield path
    for name, child in task.subtasks.items():
        yield from _milestone_paths(child, f"{path}.{name}" if path else name)


class MDP2EpisodeProgress:
    """Map Lab's task paths to Arena criteria, sequences and predicates.

    A path such as ``pick_and_place.object_on_destination`` identifies a predicate
    in the pick_and_place criterion. Build that mapping once, then collect only
    the per-episode details that would be lost on reset.
    """

    def __init__(self, lab):
        self.events = [[] for _ in range(lab.num_envs)]
        self.criteria = [name for name, task in lab.cfg.task.subtasks.items() if not task.tracked]
        self.completed_paths = list(dict.fromkeys(path for tree in lab.mdp.tasks for path in sorted(tree.completes)))
        self.repeated_paths = list(
            dict.fromkeys(node.path for tree in lab.mdp.tasks for node in tree.nodes if node.repeat)
        )
        # Lab's optional event log reserves one row per possible step, episode and repeat.
        # Reuse it when enabled. Otherwise keep only occurrences in the current episodes.
        self.use_lab_events = (
            bool(self.repeated_paths)
            and lab.cfg.episode_budget is not None
            and lab.cfg.record_episode_events
            and not getattr(lab.cfg, "record_step_results", False)
        )
        self.milestones = {}
        indices = Counter()
        tasks = dict(tasks_with_paths(lab.cfg.task))
        paths = list(_milestone_paths(lab.cfg.task))
        name_counts = Counter((path.partition(".")[0], path.rpartition(".")[2]) for path in paths)
        for path in paths:
            criterion, _, relative_path = path.partition(".")
            parent, _, predicate = path.rpartition(".")
            if parent and tasks[parent].mode is mdp2.TaskMode.SEQUENCE:
                # When the criterion itself is a sequence, there is no nested sequence name.
                sequence_name = parent.partition(".")[2] or "default_sequence"
            else:
                # Sibling milestones in a parallel Lab task can progress independently.
                sequence_name = relative_path or predicate
            # The report matches active milestones by name within each criterion.
            if name_counts[criterion, predicate] > 1:
                predicate = relative_path
            # Reports key a signal by criterion and index. Two nested sequences can both
            # start at zero, so give each leaf a stable index across its whole criterion.
            self.milestones[path] = (criterion, sequence_name, predicate, indices[criterion])
            indices[criterion] += 1
        self.holds = {path: tasks[path].hold for path in self.milestones if tasks[path].hold > 1}
        self.tracked_once = [path for path, task in tasks.items() if task.tracked and not task.repeat]

    def read_step_events(self, events: dict) -> None:
        """Append this step's occurrences before a completed world's report is written."""
        for path, steps in events.items():
            for world in steps.nonzero().flatten().tolist():
                self.events[world].append({"name": path, "step": int(steps[world])})

    def read_episode_events(self, events: dict, rows: list[dict]) -> None:
        """Join Lab's event history to the episodes that finished on this step."""
        for path, columns in events.items():
            for row in rows:
                world = int(row["world"])
                # The history also contains earlier episodes and worlds still running.
                match = (columns["world"] == world) & (columns["episode"] == int(row["episode"]))
                for step in columns["step"][match].tolist():
                    self.events[world].append({"name": path, "step": step})

    def record_occurrences(self, lab, active, done):
        """Keep the step of each repeat so the report can show more than an event count."""
        # Lab may already have marked an environment idle on the step of its final event.
        active = active | done
        for path in self.repeated_paths:
            occurred = lab.state.arrays[mdp2.progress_field(path, "occurred")].torch
            for world in (occurred & active).nonzero().flatten().tolist():
                self.events[world].append({"name": path or "task", "step": int(lab.episode_length_buf[world])})

    @property
    def needs_terminal_values(self) -> bool:
        """Lab's episode records include the root score but omit activation, per-child scores and partial holds."""
        return bool(self.milestones) or len(self.criteria) > 1

    def terminal_values(self, lab, world: int) -> dict:
        """Read activation, partial holds and criterion scores before Lab resets the task."""
        row = {}
        for path in self.milestones:
            row[f"progress/{path}/active"] = bool(lab.state.arrays[mdp2.progress_field(path, "active")].torch[world])
        for path in self.holds:
            row["progress/" + path + "/streak"] = int(
                lab.state.arrays[mdp2.progress_field(path, "streak")].torch[world]
            )
        for name in self.criteria:
            if name in self.completed_paths:
                row["progress/" + name + "/score"] = float(
                    lab.state.arrays[mdp2.progress_field(name, "score")].torch[world]
                )
        return row

    def episode_result(self, raw: dict, world: int, step_dt: float) -> dict | None:
        """Translate recorded completion steps and outstanding milestones into the Arena report schema."""
        if "progress/task" not in raw and not self.repeated_paths and not self.tracked_once:
            return None

        milestones = []
        streaks = []
        active_predicates = {}
        unfinished = set()
        for path, (criterion, sequence, predicate, index) in self.milestones.items():
            step = int(raw.get("progress/" + path, -1))
            active = active_predicates.setdefault(criterion, {})
            active.setdefault(sequence, None)
            # A downstream sequence can be waiting even when all its leaves are unfinished.
            if step < 0:
                unfinished.add((criterion, sequence))
                if raw[f"progress/{path}/active"]:
                    active[sequence] = predicate
            if path in self.holds:
                status = "completed" if step >= 0 else "active" if raw[f"progress/{path}/active"] else "waiting"
                streaks.append(
                    dict(
                        criteria_name=criterion,
                        sequence_name=sequence,
                        predicate_name=predicate,
                        predicate_index=index,
                        required_steps=self.holds[path],
                        status=status,
                        consecutive_steps=self.holds[path] if step >= 0 else raw["progress/" + path + "/streak"],
                        first_satisfied_step=step if step >= 0 else None,
                    )
                )
            if step >= 0:
                milestones.append(
                    dict(
                        step=step,
                        criteria_name=criterion,
                        sequence_name=sequence,
                        predicate_name=predicate,
                        predicate_index=index,
                    )
                )
        for path in self.tracked_once:
            step = int(raw.get("progress/" + path, -1))
            if step >= 0:
                self.events[world].append({"name": path, "step": step})
        progress = dict(
            events=sorted(milestones, key=lambda item: item["step"]),
            control_step_dt=step_dt,
            tracked_event_names=[*self.repeated_paths, *self.tracked_once],
            tracked_events=sorted(self.events[world], key=lambda event: event["step"]),
        )
        if streaks:
            progress["consecutive_step_summary"] = streaks
        self.events[world] = []
        if "progress/score" in raw:
            score, complete = raw["progress/score"], raw["progress/task"] >= 0
            criteria = {}
            for name in self.criteria:
                key = "progress/" + name
                if key in raw:
                    active = active_predicates.get(name, {})
                    criteria[name] = dict(
                        score=raw.get(key + "/score", score),
                        is_complete=raw[key] >= 0,
                        active_predicates=active,
                        total_sequences=len(active),
                        completed_sequences=sum((name, sequence) not in unfinished for sequence in active),
                        max_score=1.0,
                    )
            progress.update(overall_score=score, all_complete=complete, criteria_by_name=criteria)
        return progress
