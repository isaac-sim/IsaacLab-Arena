# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build Isaac Lab MDP2 environment configs from Arena environments."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from isaaclab_arena.environments.control_rate import ARENA_DECIMATION, ARENA_SIM_DT
from isaaclab_arena.utils.physics_backend import PhysicsBackend

if TYPE_CHECKING:
    from isaaclab.sim import SimulationCfg
    from isaaclab_experimental import mdp2
    from isaaclab_experimental.envs import MDP2RLEnvCfg

    from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.relations.runtime.placement_sampler import PlacementSampler, RecordedPlacementSampler
    from isaaclab_arena.tasks.task_base import TaskBase


def build_mdp2_env_cfg(
    embodiment: EmbodimentBase,
    task: TaskBase,
    scene_cfg: Any,
    placement_sampler: PlacementSampler | RecordedPlacementSampler | None,
    seed: int | None,
) -> MDP2RLEnvCfg:
    """Build the MDP2 environment config from the configured embodiment, task, and merged scene config.

    Args:
        embodiment: The embodiment, configured for the build.
        task: The task, configured for the embodiment.
        scene_cfg: The merged scene config of the scene, embodiment, and task.
        placement_sampler: Live or recorded layouts, or None when no relations place objects.
        seed: The environment seed.

    Returns:
        The environment config for ``MDP2RLEnv``.
    """
    from isaaclab_experimental.envs import MDP2RLEnvCfg

    return MDP2RLEnvCfg(
        sim=build_mdp2_sim_cfg(),
        scene=scene_cfg,
        task=build_mdp2_task_cfg(embodiment, task, placement_sampler),
        decimation=ARENA_DECIMATION,
        seed=seed,
    )


def build_mdp2_sim_cfg() -> SimulationCfg:
    """Build the simulation config of an MDP2 environment: Newton at Arena's physics step, rendering once per step."""
    import isaaclab.sim as sim_utils

    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import ArenaPhysicsCfg

    return sim_utils.SimulationCfg(dt=ARENA_SIM_DT, render_interval=ARENA_DECIMATION, physics=ArenaPhysicsCfg().newton)


def build_mdp2_task_cfg(
    embodiment: EmbodimentBase, task: TaskBase, placement_sampler: PlacementSampler | RecordedPlacementSampler | None
) -> mdp2.TaskCfg:
    """Combine the embodiment, task and relation placement into one MDP2 task.

    Args:
        embodiment: The embodiment, configured for the build.
        task: The task, configured for the embodiment.
        placement_sampler: Live or recorded layouts, or None when no relations place objects.
    """
    from isaaclab_experimental import mdp2

    embodiment_part = build_embodiment_task_cfg(embodiment)
    task_part = task.get_mdp2_task_cfg()
    # Without the task's terminations and time limit, episodes would never end.
    assert task_part is not None, f"The task '{type(task).__name__}' has no MDP2 version"
    tracked = task.get_mdp2_tracked_events()
    if tracked:
        assert all(child.tracked for child in tracked.values()), "A tracked event must have tracked=True"
        assert (
            task_part.mode is mdp2.TaskMode.TOGETHER
        ), "Independent events need a parallel root task. Put the success sequence in a named subtask."
        assert (
            not tracked.keys() & task_part.subtasks.keys()
        ), "Tracked events and success subtasks must have distinct names"
        task_part = replace(task_part, subtasks={**task_part.subtasks, **tracked})
    for event in task.get_tracked_events():
        native_event = task_part.subtasks.get(event.name)
        assert (
            native_event and native_event.tracked and native_event.repeat
        ), f"Define an MDP2 tracked event for '{event.name}' to record this Arena event during an MDP2 rollout"
    parts = [embodiment_part, task_part]
    if placement_sampler is not None:
        placement = build_placement_task_cfg(placement_sampler)
        # Keep sampling next to Arena's host-side scene resets when the robot resets independently.
        # If a task resets objects or placement moves the robot, apply the layout after those defaults.
        if task_part.events or embodiment in placement_sampler.write_assets:
            parts.append(placement)
        else:
            parts.insert(0, placement)
    return mdp2.compose(*parts)


def build_embodiment_task_cfg(embodiment: EmbodimentBase) -> mdp2.TaskCfg:
    """Build the partial MDP2 task config of the embodiment's actions, observations, and events.

    Args:
        embodiment: The embodiment, which must have MDP2 actions.
    """
    from isaaclab_experimental import mdp2

    actions = embodiment.get_mdp2_actions()
    assert actions is not None, f"The embodiment '{embodiment.name}' has no MDP2 version"
    return mdp2.TaskCfg(
        actions=actions, observations=embodiment.get_mdp2_observations(), events=embodiment.get_mdp2_events()
    )


def build_placement_task_cfg(placement_sampler: PlacementSampler | RecordedPlacementSampler) -> mdp2.TaskCfg:
    """Build the partial MDP2 task config of relation placement: a reset event that places each reset world's assets.

    Args:
        placement_sampler: Supplies each reset world's next live or recorded layout.
    """
    from isaaclab_experimental import mdp2

    from isaaclab_arena.mdp2.placement import LAYOUT_EVENT_NAME, make_layout_event

    return mdp2.TaskCfg(events={LAYOUT_EVENT_NAME: make_layout_event(placement_sampler)})


def assert_mdp2_buildable(builder: ArenaEnvBuilder) -> None:
    """Assert that the builder's Arena environment and options can be built as an MDP2 environment."""
    # TODO(xyao, 2026-12-14): Enable OvPhysX, which Isaac Lab's MDP2 also runs on.
    assert builder.resolved_physics_backend is PhysicsBackend.NEWTON, "Arena builds MDP2 environments on Newton only"
    arena_env = builder.arena_env
    assert (
        arena_env.embodiment is not None and arena_env.task is not None
    ), "An MDP2 environment needs an embodiment and a task"


def configure_mdp2_cameras(scene_cfg: Any) -> None:
    """Validate all cameras after scene overrides and convert Arena light intensity for Newton Warp."""
    from isaaclab.sensors import CameraCfg
    from isaaclab_newton.renderers import NewtonWarpRendererCfg

    from isaaclab_arena.utils.isaaclab_utils.newton_warp_renderer import configure_arena_newton_warp_renderer

    cameras = []
    for name, camera_cfg in vars(scene_cfg).items():
        if isinstance(camera_cfg, CameraCfg) and not isinstance(camera_cfg.renderer_cfg, NewtonWarpRendererCfg):
            cameras.append(name)
    assert not cameras, (
        "MDP2 captures each step, physics included, in CUDA graphs, but the cameras"
        f" {cameras} do not render with Newton Warp. Isaac RTX synchronizes the GPU stream on every physics step to"
        " update its transforms. Set cameras.renderer to 'newton_warp'."
    )
    configure_arena_newton_warp_renderer(scene_cfg)
