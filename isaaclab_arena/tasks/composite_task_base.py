# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import warnings
from functools import partial
from typing import TYPE_CHECKING, Any

from isaaclab.envs.common import ViewerCfg
from isaaclab.envs.mimic_env_cfg import MimicEnvCfg, SubTaskConfig

from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderTermCfg
from isaaclab_arena.tasks.common.mimic_default_params import MIMIC_DATAGEN_CONFIG_DEFAULTS
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena.utils.configclass import (
    check_configclass_field_duplicates,
    combine_configclass_instances,
    transform_configclass_instance,
)

if TYPE_CHECKING:
    from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
    from isaaclab_arena.progress_tracking.tracked_event_cfg import TrackedEventCfg


class CompositeTaskBase(TaskBase):
    """Combine a flat list of tasks, optionally requiring completion in order.

    Args:
        subtasks: List of TaskBase instances representing the subtasks that compose this composite task.
        episode_length_s: Maximum duration of a single episode in seconds. Defaults to the sum of the
            subtasks' configured timeouts, giving one overall budget for completing the task.
        task_description: (Optional) Natural-language summary of the overall composite task.
        desired_subtask_success_state: (Optional) Precise success state for each subtask during the final time step.
            True or False requires recorded completion and a matching current final condition.
            None entries exclude that subtask from the success check.
        subtasks_are_sequential: Whether each subtask waits for the preceding subtask to complete.
            Defaults to False, allowing subtasks to complete in any order.
        minimum_successful_subtasks: Required number of successful parallel subtasks. None requires all
            participating subtasks. Each counted subtask must also satisfy its requested final state.
    """

    def __init__(
        self,
        subtasks: list[TaskBase],
        episode_length_s: float | None = None,
        task_description: str | None = None,
        desired_subtask_success_state: list[bool | None] | None = None,
        subtasks_are_sequential: bool = False,
        minimum_successful_subtasks: int | None = None,
    ):
        assert len(subtasks) > 0, "Composite task requires at least one subtask"
        assert not any(
            isinstance(subtask, CompositeTaskBase) for subtask in subtasks
        ), "Nested composite tasks are not supported; provide a flat list of tasks."
        # Default task length is the summation of the lengths of the subtasks.
        if episode_length_s is None:
            episode_length_s = self._sum_subtask_episode_lengths_s(subtasks)
        super().__init__(episode_length_s, task_description)
        self.subtasks = subtasks
        self.subtasks_are_sequential = subtasks_are_sequential

        if desired_subtask_success_state is not None:
            assert len(desired_subtask_success_state) == len(
                subtasks
            ), "Desired subtask success state must be the same length as the number of subtasks"
            assert all(
                s is None or isinstance(s, bool) for s in desired_subtask_success_state
            ), "Desired subtask success state entries must each be True, False, or None"
        self.desired_subtask_success_state = desired_subtask_success_state
        if minimum_successful_subtasks is not None:
            assert not subtasks_are_sequential, "A success threshold requires parallel subtasks."
            assert type(minimum_successful_subtasks) is int, "The success threshold must be an integer."
            eligible_subtasks = len(subtasks)
            if desired_subtask_success_state is not None:
                eligible_subtasks = sum(state is not None for state in desired_subtask_success_state)
            assert (
                1 <= minimum_successful_subtasks <= eligible_subtasks
            ), "The success threshold must be between one and the number of eligible subtasks."
        self.minimum_successful_subtasks = minimum_successful_subtasks

    @staticmethod
    def _sum_subtask_episode_lengths_s(subtasks: list[TaskBase]) -> float:
        """Return the sum of the subtasks' configured timeouts, in seconds."""
        total_timeout_s = 0.0
        for subtask in subtasks:
            subtask_timeout_s = subtask.get_termination_cfg().timeout_s
            assert (
                subtask_timeout_s is not None
            ), "Set episode_length_s explicitly for a composite task when a subtask has no timeout."
            total_timeout_s += subtask_timeout_s
        return total_timeout_s

    def get_viewer_cfg(self) -> ViewerCfg:
        """Use the first subtask's viewport framing (e.g. pick-and-place look-at-object)."""
        return self.subtasks[0].get_viewer_cfg()

    def apply_reachability_constraints(self) -> None:
        """Apply RequiresReachability relations to each subtask's reachability targets."""
        for subtask in self.subtasks:
            subtask.apply_reachability_constraints()

    def configure_for_embodiment(self, embodiment: EmbodimentBase) -> None:
        """Configure every child task for the same embodiment."""
        for subtask in self.subtasks:
            subtask.configure_for_embodiment(embodiment)

    @staticmethod
    def _add_suffix_configclass_transform(fields: list[tuple], suffix: str) -> list[tuple]:
        "Config transformation to add a suffix to all field names."
        return [(f"{name}{suffix}", ftype, value) for name, ftype, value in fields]

    def get_scene_cfg(self) -> Any:
        "Make combined scene cfg from all subtasks."
        # Check for duplicate fields across subtask scene configs and warn if found
        duplicates = check_configclass_field_duplicates(*(subtask.get_scene_cfg() for subtask in self.subtasks))
        if duplicates:
            warnings.warn(
                f"\n[WARNING] Duplicate scene config fields found across subtasks: {duplicates}. "
                "Duplicates will be ignored.\n",
                UserWarning,
            )

        scene_cfg = combine_configclass_instances("SceneCfg", *(subtask.get_scene_cfg() for subtask in self.subtasks))
        return scene_cfg

    def get_events_cfg(self) -> Any:
        "Make combined events cfg from all subtasks."
        # Collect events_cfgs from subtasks with renamed fields to avoid collisions
        renamed_events_cfgs = []
        for i, subtask in enumerate(self.subtasks):
            subtask_events_cfg = subtask.get_events_cfg()
            if subtask_events_cfg is None:
                continue
            renamed_cfg = transform_configclass_instance(
                subtask_events_cfg, partial(self._add_suffix_configclass_transform, suffix=f"_subtask_{i}")
            )
            assert renamed_cfg is not None, f"Renaming dropped subtask {i}'s events cfg"
            renamed_events_cfgs.append(renamed_cfg)

        events_cfg = combine_configclass_instances("EventsCfg", *renamed_events_cfgs)

        return events_cfg

    def get_episode_recorder_terms(self) -> dict[str, EpisodeRecorderTermCfg]:
        """Collect every subtask's episode recorder terms, suffixed with ``_subtask_<i>``."""
        terms: dict[str, EpisodeRecorderTermCfg] = {}
        for subtask_index, subtask in enumerate(self.subtasks):
            for name, term_cfg in subtask.get_episode_recorder_terms().items():
                terms[f"{name}_subtask_{subtask_index}"] = term_cfg
        return terms

    def get_termination_cfg(self) -> TaskTerminationCfg:
        """Collect flat subtask criteria sets, ordering, final conditions, failures, and one timeout."""
        success_criteria = []
        failures = {}
        for subtask_index, subtask in enumerate(self.subtasks):
            subtask_termination = subtask.get_termination_cfg()
            assert isinstance(subtask_termination, TaskTerminationCfg), "Subtasks must return TaskTerminationCfg."
            assert subtask_termination.success, f"Subtask {subtask_index} must define success criteria."
            assert (
                not subtask_termination.subtasks_are_sequential
                and subtask_termination.desired_subtask_success_state is None
                and subtask_termination.minimum_successful_subtasks is None
                and all(criteria.parent_subtask_idx is None for criteria in subtask_termination.success)
            ), "Nested subtask composition is not supported."
            success_criteria.extend(
                dataclasses.replace(
                    criteria,
                    name=f"subtask_{subtask_index}/{criteria.name}",
                    parent_subtask_idx=subtask_index,
                )
                for criteria in subtask_termination.success
            )
            for failure_name, failure_term in subtask_termination.failures.items():
                failures[f"{failure_name}_subtask_{subtask_index}"] = failure_term

        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=success_criteria,
            failures=failures,
            subtasks_are_sequential=self.subtasks_are_sequential,
            desired_subtask_success_state=self.desired_subtask_success_state,
            minimum_successful_subtasks=self.minimum_successful_subtasks,
        )

    def get_tracked_events(self) -> list[TrackedEventCfg]:
        """Collect observations from every subtask, independently of success ordering."""
        tracked_events = []
        for index, subtask in enumerate(self.subtasks):
            for event_cfg in subtask.get_tracked_events():
                tracked_events.append(dataclasses.replace(event_cfg, name=f"subtask_{index}/{event_cfg.name}"))
        return tracked_events

    def _validate_consistent_mimic_eef_names(self, arm_mode: ArmMode) -> set[str]:
        "Check that all subtasks have the same Mimic eef_names."
        mimic_eef_names = set(self.subtasks[0].get_mimic_env_cfg(arm_mode).subtask_configs.keys())
        for i, subtask in enumerate(self.subtasks[1:], start=1):
            subtask_eef_names_set = set(subtask.get_mimic_env_cfg(arm_mode).subtask_configs.keys())
            if subtask_eef_names_set != mimic_eef_names:
                raise ValueError(
                    f"All subtasks must have the same Mimic eef_names.\nSubtask 0 has eef_names: {mimic_eef_names}, but"
                    f" subtask {i} has eef_names: {subtask_eef_names_set}."
                )
        return mimic_eef_names

    def combine_mimic_subtask_configs(self, arm_mode: ArmMode) -> dict[str, list[SubTaskConfig]]:
        "Combine the Mimic subtask configs for all subtasks."
        mimic_eef_names = self._validate_consistent_mimic_eef_names(arm_mode)

        combined_mimic_subtask_configs = {eef_name: [] for eef_name in mimic_eef_names}

        # Combine the "Mimic subtask" cfgs from all subtasks
        for i, subtask in enumerate(self.subtasks):
            # Get the Mimic env cfg for the subtask
            mimic_env_cfg = subtask.get_mimic_env_cfg(arm_mode)
            for eef_name in mimic_eef_names:
                # For each eef, get the "Mimic subtask" cfgs for the subtask, update the term signal name,
                # and add it to the combined "Mimic subtask" list
                for mimic_subtask in mimic_env_cfg.subtask_configs[eef_name]:
                    if not mimic_subtask.subtask_term_signal:
                        # The last Mimic subtasks may not have an explicit term signal name
                        # so give it a default name if it doesn't already have one.
                        mimic_subtask.subtask_term_signal = f"subtask_{i}_{eef_name}_last_mimic_subtask"
                    else:
                        mimic_subtask.subtask_term_signal = (
                            f"subtask_{i}_{eef_name}_{mimic_subtask.subtask_term_signal}"
                        )
                    combined_mimic_subtask_configs[eef_name].append(mimic_subtask)

        return combined_mimic_subtask_configs

    def get_mimic_env_cfg(self, arm_mode: ArmMode) -> MimicEnvCfg:
        "Get the Mimic environment configuration for the sequential task."
        mimic_env_cfg = MimicEnvCfg()

        # Assign all default config values to mimic_env_cfg.datagen_config
        for key, value in MIMIC_DATAGEN_CONFIG_DEFAULTS.items():
            setattr(mimic_env_cfg.datagen_config, key, value)

        mimic_env_cfg.subtask_configs = self.combine_mimic_subtask_configs(arm_mode)
        return mimic_env_cfg
