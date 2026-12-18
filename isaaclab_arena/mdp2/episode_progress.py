# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Translate Lab's task progress into Arena's episode report format.

Lab decides when a milestone is complete. Arena uses those completion steps to
build the same timelines and per-criterion summaries as a manager-based run.
"""

from __future__ import annotations

from collections.abc import Iterator

from isaaclab_experimental import mdp2


def tasks_with_paths(task: mdp2.TaskCfg, path: str = "") -> Iterator[tuple[str, mdp2.TaskCfg]]:
    """Yield the root and its descendants using Lab's dotted progress paths."""
    yield path, task
    for name, child in task.subtasks.items():
        yield from tasks_with_paths(child, f"{path}.{name}" if path else name)


def needs_progress_before_reset(cfg) -> bool:
    """Capture only progress details that Lab will discard on reset."""
    records_events = cfg.episode_budget is not None and cfg.record_episode_events
    for _, task in tasks_with_paths(cfg.task):
        if task.hold > 1 or (task.repeat and not records_events):
            return True
    return sum(not subtask.tracked for subtask in cfg.task.subtasks.values()) > 1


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
            bool(self.repeated_paths) and lab.cfg.episode_budget is not None and lab.cfg.record_episode_events
        )
        self.leaves = tuple(_milestone_paths(lab.cfg.task))
        self.sequences = {}
        tasks = dict(tasks_with_paths(lab.cfg.task))
        for path in self.leaves:
            criterion = path.split(".", 1)[0]
            parent, _, predicate = path.rpartition(".")
            if parent and tasks[parent].mode is mdp2.TaskMode.SEQUENCE:
                # When the criterion itself is a sequence, there is no nested sequence name.
                sequence_name = parent.partition(".")[2] or "default_sequence"
            else:
                # Sibling milestones in a parallel Lab task can progress independently.
                sequence_name = path.partition(".")[2] or predicate
            self.sequences[path] = (criterion, sequence_name)
        self.holds = {
            path: task.hold for path, task in tasks_with_paths(lab.cfg.task) if path in self.leaves and task.hold > 1
        }
        self.tracked_once = [path for path, task in tasks_with_paths(lab.cfg.task) if task.tracked and not task.repeat]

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
        """Lab's episode records include the root score but omit per-child scores and partial holds."""
        return bool(self.holds) or len(self.criteria) > 1

    def terminal_values(self, lab, world: int) -> dict:
        """Capture partial holds and criterion scores before Lab clears them for the next episode."""
        row = {}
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
        sequence_indices = {}
        # Lab records -1 for an unfinished milestone. The first unfinished predicate in
        # each sequence is the one the report shows as active when the episode ended.
        for path in self.leaves:
            criterion, sequence = self.sequences[path]
            sequence_key = (criterion, sequence)
            index = sequence_indices.get(sequence_key, 0)
            sequence_indices[sequence_key] = index + 1
            step = int(raw.get("progress/" + path, -1))
            predicate = path.rsplit(".", 1)[-1]
            active = active_predicates.setdefault(criterion, {})
            active.setdefault(sequence, None)
            if step < 0 and active[sequence] is None:
                active[sequence] = predicate
            if path in self.holds:
                status = "completed" if step >= 0 else "active" if active[sequence] == predicate else "waiting"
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
                        predicate_name=path.rsplit(".", 1)[-1],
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
                        completed_sequences=sum(predicate is None for predicate in active.values()),
                    )
            progress.update(overall_score=score, all_complete=complete, criteria_by_name=criteria)
        return progress
