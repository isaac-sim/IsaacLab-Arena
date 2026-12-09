# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Definitions for recurring observations independent of task success."""

from dataclasses import dataclass
from importlib import import_module
from typing import TYPE_CHECKING

from isaaclab_arena.progress_tracking.progress_tracking_utils import Predicate, _is_predicate

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment


@dataclass
class TrackedEventCfg:
    """Record an ordered predicate sequence each time it completes during an episode."""

    name: str
    """Unique name within the task, used in recorded event occurrences."""

    predicate_sequence: list[Predicate]
    """Nonempty ordered predicates; use a one-element list for a single condition.

    Earlier predicates need not remain true when the sequence completes. The final
    predicate must become false before this event resets and can occur again.
    """

    def __post_init__(self):
        assert isinstance(self.name, str) and self.name.strip(), "Tracked events require a nonempty name."
        assert (
            isinstance(self.predicate_sequence, list) and self.predicate_sequence
        ), "predicate_sequence must be a nonempty list."
        for predicate in self.predicate_sequence:
            assert _is_predicate(
                predicate
            ), "Each entry must be a predicate; (predicate, score) pairs are not supported."
            assert not isinstance(
                predicate, type
            ), "Configure predicate classes with TerminationTermCfg(func=MyPredicate)."


@dataclass(frozen=True)
class TrackedEventOccurrence:
    """One completed occurrence, retained until the environment starts a new episode."""

    env_idx: int
    """Index of the parallel environment."""

    name: str
    """Name of the event that occurred."""

    step: int
    """Episode control step when the event occurred."""


def events_from_factories(factories: list[str], arena_env: "IsaacLabArenaEnvironment") -> list[TrackedEventCfg]:
    """Build extra observations for this environment using factories named in the user's run configuration."""
    events = []
    for path in factories:
        module_name, separator, function_name = path.partition(":")
        assert (
            separator and function_name.isidentifier()
        ), f"Expected module:function for tracked event factory {path!r}"
        factory = getattr(import_module(module_name), function_name)
        new_events = factory(arena_env)
        assert isinstance(new_events, list) and all(
            isinstance(event, TrackedEventCfg) for event in new_events
        ), f"Tracked event factory {path!r} must return a list of TrackedEventCfg instances"
        events.extend(new_events)
    return events
