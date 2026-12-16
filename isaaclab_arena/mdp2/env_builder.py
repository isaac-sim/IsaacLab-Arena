# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build a Lab MDP2RLEnvCfg from Arena's scene, robot and task.

Lab takes the simulation and scene configs directly. Its TaskCfg also describes how
the robot acts and observes, and how the scene resets between episodes.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from isaaclab_arena.environments.control_rate import ARENA_DECIMATION, ARENA_SIM_DT
from isaaclab_arena.utils.physics_backend import PhysicsBackend

if TYPE_CHECKING:
    from isaaclab.sim import SimulationCfg
    from isaaclab_experimental import mdp2
    from isaaclab_experimental.envs import MDP2RLEnvCfg

    from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.mdp2.arena_resets import EpisodeSamples
    from isaaclab_arena.relations.runtime.placement_sampler import PlacementSampler, RecordedPlacementSampler
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.tasks.task_base import TaskBase
    from isaaclab_arena.variations.variation_base import VariationBase


def build_mdp2_env_cfg(
    scene: Scene,
    embodiment: EmbodimentBase,
    task: TaskBase,
    scene_cfg: Any,
    placement_sampler: PlacementSampler | RecordedPlacementSampler | None,
    seed: int | None,
    env_cfg_callback: Callable[[MDP2RLEnvCfg], MDP2RLEnvCfg] | None = None,
    *,
    variations: dict[str, list[VariationBase]] | None = None,
    episode_samples: EpisodeSamples | None = None,
    env_cfg_override: dict[str, Any] | None = None,
) -> MDP2RLEnvCfg:
    """Build the MDP2 environment config from the configured embodiment, task, and merged scene config.

    Args:
        scene: The Arena scene.
        embodiment: The embodiment, configured for the build.
        task: The task, configured for the embodiment.
        scene_cfg: The merged scene config of the scene, embodiment, and task.
        placement_sampler: Live or recorded layouts, or None when no relations place objects.
        seed: The environment seed.
        env_cfg_callback: The environment's callback that tunes the config, or None.
        variations: Scene variations whose runtime samples are applied after placement.
        episode_samples: Tracks sampled layouts and variations across automatic resets.
        env_cfg_override: Per-run settings applied after the environment callback.

    Returns:
        The environment config for ``MDP2RLEnv``, after the callback and run overrides.
    """
    from isaaclab_experimental.envs import MDP2RLEnvCfg
    from isaaclab_newton.physics import NewtonCfg

    from isaaclab_arena.assets.background import Background
    from isaaclab_arena.environment_spec.env_cfg_override import apply_env_cfg_override
    from isaaclab_arena.mdp2.arena_resets import add_arena_reset_events
    from isaaclab_arena.utils.isaaclab_utils.newton_warp_renderer import configure_arena_newton_warp_renderer

    env_cfg = MDP2RLEnvCfg(
        sim=build_mdp2_sim_cfg(),
        scene=scene_cfg,
        task=build_mdp2_task_cfg(embodiment, task, placement_sampler),
        decimation=ARENA_DECIMATION,
        seed=seed,
    )
    # The task and robot must be capturable. Arena's scene resets may need the live
    # simulator and run on the host between graphs, just like relation placement.
    env_cfg.task = add_arena_reset_events(env_cfg.task, scene, variations or {}, episode_samples)
    if env_cfg_callback is not None:
        env_cfg = env_cfg_callback(env_cfg)
        assert isinstance(env_cfg.sim.physics, NewtonCfg), "Environment callback changed the physics away from Newton."
    if env_cfg_override:
        env_cfg = apply_env_cfg_override(env_cfg, env_cfg_override)
        assert isinstance(env_cfg.sim.physics, NewtonCfg), "Environment overrides changed the physics away from Newton."
    # Overrides can change how many copies of a background's shared lights will spawn.
    for asset in scene.assets.values():
        if isinstance(asset, Background):
            asset.validate_mdp2_lighting(env_cfg.scene.num_envs)
    _assert_cameras_can_be_captured(env_cfg.scene)
    # Arena's lights are set for Isaac RTX; light every Newton Warp camera with them converted to radiance.
    configure_arena_newton_warp_renderer(env_cfg.scene)
    return env_cfg


def build_mdp2_sim_cfg() -> SimulationCfg:
    """Use Arena's Newton settings and render once per control step."""
    import isaaclab.sim as sim_utils

    from isaaclab_arena.environments.simulation import ArenaPhysicsCfg

    return sim_utils.SimulationCfg(dt=ARENA_SIM_DT, render_interval=ARENA_DECIMATION, physics=ArenaPhysicsCfg().newton)


def build_mdp2_task_cfg(
    embodiment: EmbodimentBase, task: TaskBase, placement_sampler: PlacementSampler | RecordedPlacementSampler | None
) -> mdp2.TaskCfg:
    """Combine robot controls, task progress and optional placement in one Lab task.

    Only the Arena task defines what counts as success. The other parts contribute
    actions, observations, reset events and checks for invalid robot state.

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
    # Catch recurring events omitted when porting a manager-based task to MDP2.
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
    task_cfg = mdp2.compose(*parts)
    _assert_terms_capturable(task_cfg)
    return task_cfg


def build_embodiment_task_cfg(embodiment: EmbodimentBase) -> mdp2.TaskCfg:
    """Build the partial MDP2 task config of the embodiment's actions, observations, and events.

    Args:
        embodiment: The embodiment, which must have MDP2 actions.
    """
    from isaaclab_experimental import mdp2

    actions = embodiment.get_mdp2_actions()
    assert actions is not None, f"The embodiment '{embodiment.name}' has no MDP2 version"
    return mdp2.TaskCfg(
        actions=actions,
        observations=embodiment.get_mdp2_observations(),
        events=embodiment.get_mdp2_events(),
        terminations=embodiment.get_mdp2_terminations(),
    )


def build_placement_task_cfg(placement_sampler: PlacementSampler | RecordedPlacementSampler) -> mdp2.TaskCfg:
    """Expose Arena's placement sampler as a Lab reset event.

    Args:
        placement_sampler: Supplies a live or recorded layout for each environment that resets.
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


def apply_arena_overrides(env_cfg: MDP2RLEnvCfg, override: dict[str, Any]) -> dict[str, Any]:
    """Apply Arena graph settings that live in a different place in Lab's MDP2 config.

    Return the remaining overrides for the usual typed validation. A graph can be
    reused across runs, so edits here must not change the original mapping.
    """
    import copy
    import warnings

    from isaaclab_experimental import mdp2
    from isaaclab_newton.physics import NewtonCfg

    from isaaclab_arena.mdp2.task_configs import set_final_conditions

    values = copy.deepcopy(override)
    task = env_cfg.task
    if "episode_length_s" in values:
        seconds = values.pop("episode_length_s")
        assert seconds > 0, "episode_length_s must be positive"
        task.terminations["time_out"] = mdp2.TimeLimit(episode_length_s=float(seconds))
    for name, changes in values.pop("terminations", {}).items():
        term = task.terminations.get(name)
        assert isinstance(term, mdp2.Termination), f"Unknown MDP2 termination '{name}'"
        assert (
            changes.keys() == {"params"} and changes["params"].keys() <= term.params.keys()
        ), f"Expected existing parameters for termination '{name}'"
        term.params.update(changes["params"])
    if "task_progress" in values:
        progress = values.pop("task_progress")
        assert progress.keys() == {"desired_subtask_success_state"}, f"Unsupported MDP2 progress settings: {progress}"
        set_final_conditions(task, progress["desired_subtask_success_state"])
    if "viewer" in values:
        view = values.pop("viewer")
        assert view.keys() <= {"eye", "lookat"}, f"Unsupported MDP2 viewer settings: {view}"
        configs = env_cfg.sim.visualizer_cfgs
        for cfg in configs if isinstance(configs, list) else [configs]:
            for field, xyz in view.items():
                assert len(xyz) == 3, f"viewer.{field} requires three coordinates"
                setattr(cfg, field, tuple(xyz))
    # Some shared scene YAMLs set PhysX iteration limits. Newton has a different
    # solver, so leave its settings intact and make the skipped fields visible.
    physics = values.get("sim", {}).get("physics", {})
    if isinstance(env_cfg.sim.physics, NewtonCfg):
        skipped = physics.keys() & {"max_position_iteration_count", "max_velocity_iteration_count"}
        if skipped:
            warnings.warn(f"Newton ignores PhysX solver settings {sorted(skipped)}", stacklevel=2)
            for key in skipped:
                physics.pop(key)
    return values


def _assert_terms_capturable(task_cfg: mdp2.TaskCfg) -> None:
    """Assert that MDP2 can capture every term of the task config in CUDA graphs, except relation placement's event."""
    from isaaclab_arena.mdp2.placement import LAYOUT_EVENT_NAME

    uses_by_name = {}
    for kind in ("actions", "commands", "quantities", "rewards", "terminations", "events"):
        for name, use in getattr(task_cfg, kind).items():
            uses_by_name[f"{kind}/{name}"] = use
    for group_name, group in task_cfg.observations.items():
        group_terms = group if isinstance(group, dict) else group.terms
        for name, use in group_terms.items():
            uses_by_name[f"observations/{group_name}/{name}"] = use
    # TODO(xyao, 2026-12-15): Remove the exception once relation placement's event is capturable.
    known_exceptions = {f"events/{LAYOUT_EVENT_NAME}"}
    not_capturable = []
    for name, use in uses_by_name.items():
        # Direct actions and time limits have no term; MDP2 generates their kernels.
        term = getattr(use, "term", None)
        if term is not None and not term.capturable and name not in known_exceptions:
            not_capturable.append(name)
    for subtask in task_cfg.subtasks.values():
        _assert_terms_capturable(subtask)
    assert not not_capturable, f"MDP2 runs the terms {not_capturable} on the host between the CUDA graphs"


def _assert_cameras_can_be_captured(scene_cfg: Any) -> None:
    """Assert that every camera of the scene renders with Newton Warp, which MDP2 can capture in CUDA graphs."""
    from isaaclab.sensors import CameraCfg
    from isaaclab_newton.renderers import NewtonWarpRendererCfg

    cameras = []
    for name, camera_cfg in vars(scene_cfg).items():
        if isinstance(camera_cfg, CameraCfg) and not isinstance(camera_cfg.renderer_cfg, NewtonWarpRendererCfg):
            cameras.append(name)
    assert not cameras, (
        "MDP2 captures each step, physics included, in CUDA graphs, but the cameras"
        f" {cameras} do not render with Newton Warp. Isaac RTX synchronizes the GPU stream on every physics step to"
        " update its transforms. Set cameras.renderer to 'newton_warp'."
    )
