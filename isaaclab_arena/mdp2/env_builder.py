# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build Isaac Lab MDP2 environment configs from Arena environments."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp as mdp2_mdp

from isaaclab_arena.environment_spec.env_cfg_override import apply_env_cfg_override
from isaaclab_arena.environments.control_rate import ARENA_DECIMATION, ARENA_SIM_DT
from isaaclab_arena.mdp2.episode_replay import EpisodeReplay
from isaaclab_arena.utils.physics_backend import PhysicsBackend
from isaaclab_arena.variations.mdp2_variation import build_runtime_variations_task_cfg

if TYPE_CHECKING:
    from isaaclab.sim import SimulationCfg

    from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.relations.runtime.placement_sampler import PlacementSampler
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.tasks.task_base import TaskBase
    from isaaclab_arena.variations.recorded_variation_samples import EpisodeVariationRecord
    from isaaclab_arena.variations.variation_base import RunTimeVariationBase


def build_mdp2_env_cfg(
    scene: Scene,
    embodiment: EmbodimentBase,
    task: TaskBase,
    scene_cfg: Any,
    placement_sampler: PlacementSampler | None,
    runtime_variations: dict[str, RunTimeVariationBase],
    seed: int | None,
    env_cfg_callback: Callable[[MDP2RLEnvCfg], MDP2RLEnvCfg] | None = None,
    episode_records: Sequence[EpisodeVariationRecord] = (),
    env_cfg_override: dict[str, Any] | None = None,
) -> MDP2RLEnvCfg:
    """Build the MDP2 environment config from the configured embodiment, task, and merged scene config.

    Args:
        scene: The Arena scene, after its build-time variations.
        embodiment: The embodiment, configured for the build.
        task: The task, configured for the embodiment.
        scene_cfg: The merged scene config of the scene, embodiment, and task.
        placement_sampler: The live placement sampler, or None when no relations place objects.
        runtime_variations: Enabled run-time variations by key, in reset order.
        seed: The environment seed.
        env_cfg_callback: The environment's callback that tunes the config, or None.
        episode_records: Validated replay rows, empty for live sampling.
        env_cfg_override: Experiment settings applied after the environment callback.

    Returns:
        The environment config for ``MDP2RLEnv``, after ``env_cfg_callback`` tunes it.
    """
    from isaaclab.visualizers import VisualizerCfg
    from isaaclab_newton.physics import NewtonCfg

    _assert_scene_resets_supported(scene)
    assert not task.get_recorder_term_cfg() and not embodiment.get_recorder_term_cfg(), (
        "Custom manager-based trajectory recorder terms cannot run in MDP2. "
        "Use environment_builder.record_trajectories for the standard trajectory dataset."
    )
    replay = EpisodeReplay(episode_records)
    runtime_variations_cfg = build_runtime_variations_task_cfg(runtime_variations, replay)
    env_cfg = MDP2RLEnvCfg(
        sim=build_mdp2_sim_cfg(),
        scene=scene_cfg,
        task=build_mdp2_task_cfg(embodiment, task, placement_sampler, runtime_variations_cfg),
        # All random terms share this policy. Toggling a variation must preserve other terms' streams.
        episode_streams=True,
        decimation=ARENA_DECIMATION,
        seed=seed,
    )
    # MDP2 takes the viewport from the simulation, while Arena tasks still supply a ViewerCfg.
    viewer = task.get_viewer_cfg()
    view = VisualizerCfg(eye=viewer.eye, lookat=viewer.lookat)
    view.window.size = viewer.resolution
    env_cfg.sim.visualizer_cfgs = [view]
    if env_cfg_callback is not None:
        env_cfg = env_cfg_callback(env_cfg)
        assert isinstance(env_cfg.sim.physics, NewtonCfg), "Environment callback changed the physics away from Newton."
    if env_cfg_override:
        env_cfg = apply_env_cfg_override(env_cfg, env_cfg_override)
        assert isinstance(env_cfg.sim.physics, NewtonCfg), "Environment overrides changed the physics away from Newton."
    replay.configure_reset(env_cfg)
    _assert_cameras_can_be_captured(env_cfg.scene)
    return env_cfg


def build_mdp2_sim_cfg() -> SimulationCfg:
    """Build the simulation config of an MDP2 environment: Newton at Arena's physics step, rendering once per step."""
    import isaaclab.sim as sim_utils

    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import ArenaPhysicsCfg

    return sim_utils.SimulationCfg(dt=ARENA_SIM_DT, render_interval=ARENA_DECIMATION, physics=ArenaPhysicsCfg().newton)


def build_mdp2_task_cfg(
    embodiment: EmbodimentBase,
    task: TaskBase,
    placement_sampler: PlacementSampler | None,
    runtime_variations_cfg: mdp2.TaskCfg,
) -> mdp2.TaskCfg:
    """Combine the MDP2 task parts in the order their reset events should run.

    Args:
        embodiment: The embodiment, configured for the build.
        task: The task, configured for the embodiment.
        placement_sampler: The live placement sampler, or None when no relations place objects.
        runtime_variations_cfg: Runtime variation events and quantities to apply after placement.
    """

    embodiment_part = embodiment.get_mdp2_task_cfg()
    assert embodiment_part is not None, f"The embodiment '{embodiment.name}' has no MDP2 version"
    task_part = task.get_mdp2_task_cfg()
    assert task_part is not None, f"The task '{type(task).__name__}' has no MDP2 version"
    # Catch recurring events omitted when porting a manager-based task to MDP2.
    for event in task.get_tracked_events():
        native_event = task_part.subtasks.get(event.name)
        assert (
            native_event and native_event.tracked and native_event.repeat
        ), f"Define an MDP2 tracked event for '{event.name}' to record this Arena event during an MDP2 rollout"

    terminations: dict[str, mdp2.TimeLimit | mdp2.Termination] = {
        "time_out": mdp2.TimeLimit(episode_length_s=task.get_episode_length_s()),
        **embodiment.get_mdp2_articulation_terminations(),
    }
    if _has_completion(task_part):
        terminations["success"] = mdp2.Termination(mdp2_mdp.is_true, inputs={"value": mdp2.progress.done})
    parts = [embodiment_part, task_part, mdp2.TaskCfg(terminations=terminations)]
    if placement_sampler is not None:
        # After the reset events that set the defaults of the assets.
        parts.append(build_placement_task_cfg(placement_sampler))
    # Apply variations after placement so it cannot move a disappeared object back into the scene.
    task_cfg = mdp2.compose(*parts, runtime_variations_cfg)
    _assert_terms_capturable(task_cfg)
    return task_cfg


def _has_completion(task: mdp2.TaskCfg) -> bool:
    """Check for a goal on the task or its subtasks, ignoring tracked events."""
    return task.done is not None or any(
        _has_completion(subtask) for subtask in task.subtasks.values() if not subtask.tracked
    )


def build_placement_task_cfg(placement_sampler: PlacementSampler) -> mdp2.TaskCfg:
    """Build the partial MDP2 task config of relation placement: a reset event that places each reset world's assets.

    Args:
        placement_sampler: The live placement sampler, which gives each reset world its next solved layout.
    """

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


def _assert_scene_resets_supported(scene: Scene) -> None:
    """Assert that the scene has no reset events that MDP2 builds drop, other than the pose resets of anchors.

    MDP2 builds drop every scene reset event. They allow dropping an anchor's pose reset, since relation placement
    never moves anchors, but an anchor that the robot moves is not moved back on reset.
    """
    from isaaclab_arena.relations.placement_asset import PlaceableAsset

    dropped = []
    for asset in scene.assets.values():
        allowed_event_cfg = None
        if isinstance(asset, PlaceableAsset) and asset.is_anchor:
            allowed_event_cfg = asset.get_pose_reset_event_cfg()
        for event_name, event_cfg in asset.get_event_cfgs():
            if event_cfg is not allowed_event_cfg:
                dropped.append(event_name)
    # TODO(xyao, 2026-12-14): Remove once MDP2 builds run the scene's reset events.
    assert not dropped, f"MDP2 builds do not run the scene's reset events {dropped} yet"
    # TODO(xyao, 2026-12-14): Remove once MDP2 builds reset the physics of backgrounds.
    assert not scene.get_background_physics_paths(), "MDP2 builds do not reset the physics of backgrounds yet"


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
        f" {cameras} do not render with Newton Warp. Set cameras.renderer to 'newton_warp'."
    )
