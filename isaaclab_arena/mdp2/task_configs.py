# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared MDP2 definitions for Arena evaluation tasks."""

from dataclasses import replace

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import mdp


def evaluation_task(episode_length_s: float, **criteria: mdp2.TaskCfg) -> mdp2.TaskCfg:
    """End on timeout or when Lab reports completion of all required criteria."""
    return mdp2.TaskCfg(
        subtasks=criteria,
        terminations={
            "time_out": mdp2.TimeLimit(episode_length_s=episode_length_s),
            "success": mdp2.Termination(mdp.is_true, inputs={"value": mdp2.progress.done}),
        },
    )


def object_dropped(asset: mdp2.Entity, minimum_height: float) -> mdp2.Termination:
    """End the episode if the object falls below the scene's lower bound."""
    return mdp2.Termination(
        mdp.root_height_below_minimum,
        inputs={"root_link_pose_w": asset.root_link_pose_w},
        params={"minimum_height": minimum_height},
    )


def object_pose_task(
    episode_length_s: float, object_name: str, criterion: str, predicate: str, term: mdp2.Term, params: dict
) -> mdp2.TaskCfg:
    """Check one pose condition and keep the object's peak linear speed for the report."""
    from isaaclab_arena.mdp2.task_terms import peak_speed

    asset = mdp2.Entity(object_name)
    milestone = mdp2.Milestone(getattr(mdp2.quantities, predicate))
    task = evaluation_task(episode_length_s, **{criterion: mdp2.sequence(**{predicate: milestone})})
    task.quantities[predicate] = mdp2.Quantity(term, inputs={"root_link_pose_w": asset.root_link_pose_w}, params=params)
    task.quantities["object_peak_speed"] = mdp2.Quantity(
        peak_speed, inputs={"root_com_vel_w": asset.root_com_vel_w}, record=True
    )
    return task


def add_subtask(parent: mdp2.TaskCfg, index: int, child: mdp2.TaskCfg) -> None:
    """Gate only milestone progress on the parent's sequence.

    The second object's initial height, reset pose, failure checks and episode metrics
    matter from step one, even while the robot is working on the first object.
    """
    assert len(child.subtasks) == 1, "Each Arena subtask must define one success criterion"
    assert not (
        child.actions or child.observations or child.commands or child.rewards
    ), "Composite evaluation tasks share the embodiment's controls and observations"
    suffix = f"_subtask_{index}"

    def scoped(selector):
        if isinstance(selector, mdp2.FieldSelector) and not selector.scene and selector.entity == "quantities":
            return replace(selector, field=selector.field + suffix)
        return selector

    def milestone_tree(node):
        children = {key: milestone_tree(value) for key, value in node.subtasks.items()}
        return replace(node, done=scoped(node.done), subtasks=children)

    for name, term in child.quantities.items():
        inputs = {key: scoped(value) for key, value in term.inputs.items()}
        parent.quantities[name + suffix] = replace(term, inputs=inputs)
    for name, event in child.events.items():
        parent.events[name + suffix] = event
    for name, term in child.terminations.items():
        if name not in ("time_out", "success"):
            inputs = {key: scoped(value) for key, value in term.inputs.items()}
            parent.terminations[name + suffix] = replace(term, inputs=inputs)
    criterion, progress = next(iter(child.subtasks.items()))
    parent.subtasks[f"subtask_{index}/{criterion}"] = milestone_tree(progress)


def set_final_conditions(task: mdp2.TaskCfg, desired: list[bool | None]) -> None:
    """Require the requested state of each completed subtask at the end of the episode."""
    assert len(desired) == len(task.subtasks), "Expected a final condition for each Arena subtask"
    assert any(state is not None for state in desired), "At least one subtask must contribute to success"
    for subtask, state in zip(task.subtasks.values(), desired, strict=True):
        assert state is None or isinstance(state, bool), "Final conditions must be true, false or null"
        # In Arena a null entry excludes the subtask. Lab's final=None still requires
        # historical completion, so use a tracked branch for excluded subtasks.
        assert (
            state is not None or task.mode == mdp2.TaskMode.TOGETHER
        ), "Lab cannot skip a required stage of a sequence. Use a parallel task for optional subtasks."
        subtask.final = state
        subtask.tracked = state is None
