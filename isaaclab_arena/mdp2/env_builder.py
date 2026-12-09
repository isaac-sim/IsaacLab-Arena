# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build Isaac Lab MDP2 environment configs from Arena environments."""

from __future__ import annotations

import torch
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

from isaaclab_arena.relations.runtime.placement_sampler import RecordedPlacementSampler, supports_recorded_placement
from isaaclab_arena.utils.camera_renderer import CameraRenderer
from isaaclab_arena.utils.configclass import combine_configclass_instances
from isaaclab_arena.utils.physics_backend import PhysicsBackend
from isaaclab_arena.variations.recorded_variation_replay import configure_recorded_variation_replay
from isaaclab_arena.variations.variation_base import RunTimeVariationBase, VariationBase, get_enabled_variations_by_key
from isaaclab_arena.variations.variation_recorder import VariationRecorder

if TYPE_CHECKING:
    from isaaclab.sim import SimulationCfg
    from isaaclab_experimental import mdp2
    from isaaclab_experimental.envs import MDP2RLEnvCfg

    from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.mdp2.episode_results import MDP2EpisodeResults
    from isaaclab_arena.mdp2.progress import ProgressCriteria
    from isaaclab_arena.mdp2.variations import MDP2Variation
    from isaaclab_arena.relations.runtime.placement_sampler import PlacementSample, PlacementSampler
    from isaaclab_arena.tasks.task_base import TaskBase
    from isaaclab_arena.variations.variation_replay_scheduler import VariationReplayScheduler


@dataclass(frozen=True)
class _MDP2VariationSetup:
    """The variations of an MDP2 build, set up before anything is built."""

    enabled: dict[str, VariationBase]
    """The enabled variations, by key, with the builder's Hydra overrides."""

    scheduler: VariationReplayScheduler | None
    """The replay of recorded variation samples, or None when the build draws its variations' values."""

    recorder: VariationRecorder
    """Records the build-time draws. The episode records hold the run-time ones, which the MDP2 events draw."""


@dataclass(frozen=True)
class _MDP2TaskRecording:
    """What the parts of an MDP2 task record in the episode records, which the episode results read."""

    runtime_variations: dict[str, MDP2Variation]
    """The MDP2 run-time variations, by key."""

    layouts: list[PlacementSample] | None
    """The layouts that relation placement writes, or None when it places nothing or its layouts are not recorded."""

    replay_rows: tuple[str, ...]
    """Record columns that hold the row of the replayed source record that each episode took."""

    criteria: tuple[ProgressCriteria, ...]
    """The task's completion criteria, when its MDP2 task config mirrors them and records their progress, or none."""

    tracked_events: dict[str, mdp2.TaskCfg]
    """The task's tracked events, by name, whose occurrences the episode events record."""


def build_mdp2_env_cfg(
    builder: ArenaEnvBuilder, layout_pool_size: int = 256
) -> tuple[MDP2RLEnvCfg, MDP2EpisodeResults]:
    """Build the Isaac Lab MDP2 environment config of the builder's Arena environment, and its episode results.

    The scene comes from the scene, embodiment, and task. The MDP is assembled from parts: the embodiment's MDP2
    actions, observations, and events form one part of the task, the task's partial MDP2 task config,
    ``get_mdp2_task_cfg()``, another, and ``mdp2.compose`` merges the parts entry by entry. Only the task returns a task
    config: relation placement returns a reset event, which writes solved layouts from a table on the GPU, and becomes a
    part here.

    The builder's Hydra overrides enable and tune the variations, build-time variations change the assets before the
    scene config is built, and ``cfg.recorded_variation_samples_path`` replays recorded samples. Each enabled run-time
    variation becomes a reset event after placement, from the variation's ``get_mdp2_variation()``. Placement and
    run-time variations record what each episode drew, or the row of the recorded episode it replayed, in its episode
    record, which the episode results turn into Arena's episode results. A task whose MDP2 config mirrors its completion
    criteria, see ``isaaclab_arena.mdp2.progress``, also records their progress, and the occurrences of its tracked
    events.

    The cameras keep the size and renderer that the environment and the builder's ``cfg.camera_renderer`` select, and
    the Newton Warp cameras convert the lights' intensities, after build-time variations, to radiance, since Arena sets
    them for Isaac RTX. Every enabled variation must run in MDP2 environments, see
    ``VariationBase.assert_supported_in_mdp2()``.

    Args:
        builder: The builder whose Arena environment and options to build.
        layout_pool_size: Number of relation-solved layouts that reset worlds draw from, when they do not replay
            recorded layouts.

    Returns:
        The environment config, for ``MDP2RLEnv``, after the environment's ``env_cfg_callback`` tunes it, and the
        episode results, which turn the environment's episode records into Arena's episode results.
    """
    from isaaclab_experimental.envs import MDP2RLEnvCfg, ResetStep

    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import ARENA_DECIMATION
    from isaaclab_arena.utils.isaaclab_utils.newton_warp_renderer import render_newton_warp_cameras_with_arena_lighting

    _assert_mdp2_buildable(builder)
    variation_setup = _set_up_mdp2_variations(builder)
    embodiment, task = builder.arena_env.embodiment, builder.arena_env.task
    # Build-time variations can change object geometry, so relation placement runs after them.
    builder._apply_build_time_variations()
    placement_sampler = builder._prepare_relation_placement(variation_setup.scheduler)
    embodiment.configure_physics_backend(PhysicsBackend.NEWTON)
    # Fit the cameras and select their renderer before embodiment.get_scene_cfg() reads them.
    builder._apply_camera_resolution_mode()
    builder._apply_camera_renderer()
    task.configure_for_embodiment(embodiment)
    scene_cfg = build_mdp2_scene_cfg(builder)
    task_cfg, recording = build_mdp2_task_cfg(builder, placement_sampler, variation_setup, layout_pool_size)
    build_time_samples = _get_build_time_samples(variation_setup.recorder, recording.runtime_variations)
    env_cfg = MDP2RLEnvCfg(
        sim=build_mdp2_sim_cfg(),
        scene=scene_cfg,
        task=task_cfg,
        decimation=ARENA_DECIMATION,
        seed=builder.cfg.seed,
        # Render again after resets, so that the first images of an episode show its new layout.
        reset_step=[ResetStep.EVENTS, ResetStep.COMMIT, ResetStep.RENDER, ResetStep.OBSERVE],
        # The episode results list when each tracked event occurred.
        record_episode_events=bool(recording.tracked_events),
    )
    arena_env = builder.arena_env
    if arena_env.env_cfg_callback is not None:
        env_cfg = arena_env.env_cfg_callback(env_cfg)
    # Arena's lights are set for Isaac RTX; light every Newton Warp camera with them converted to radiance, including
    # the cameras that the environment callback adds.
    render_newton_warp_cameras_with_arena_lighting(env_cfg.scene)
    return env_cfg, _get_mdp2_episode_results(builder, env_cfg, recording, build_time_samples)


def build_mdp2_sim_cfg() -> SimulationCfg:
    """Build the simulation config of an MDP2 environment: Newton at Arena's physics step.

    The cameras render once per control step.
    """
    import isaaclab.sim as sim_utils

    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import (
        ARENA_DECIMATION,
        ARENA_SIM_DT,
        ArenaPhysicsCfg,
    )

    return sim_utils.SimulationCfg(dt=ARENA_SIM_DT, render_interval=ARENA_DECIMATION, physics=ArenaPhysicsCfg().newton)


def build_mdp2_scene_cfg(builder: ArenaEnvBuilder) -> Any:
    """Build the scene config of the builder's Arena environment, and assert that MDP2 can capture its cameras.

    It merges the scene configs of the builder, the scene, the embodiment, and the task. Their scene configs depend on
    the embodiment's physics backend and cameras, and on the task's configuration for the embodiment, so set those
    first.

    Args:
        builder: The builder whose Arena environment and options to build.
    """
    arena_env = builder.arena_env
    scene_cfg = combine_configclass_instances(
        "SceneCfg",
        builder.interactive_scene_cfg,
        arena_env.scene.get_scene_cfg(),
        arena_env.embodiment.get_scene_cfg(),
        arena_env.task.get_scene_cfg(),
    )
    _assert_cameras_can_be_captured(scene_cfg, builder.cfg.camera_renderer)
    return scene_cfg


def build_mdp2_task_cfg(
    builder: ArenaEnvBuilder,
    placement_sampler: PlacementSampler | RecordedPlacementSampler | None,
    variation_setup: _MDP2VariationSetup,
    layout_pool_size: int,
) -> tuple[mdp2.TaskCfg, _MDP2TaskRecording]:
    """Build the MDP2 task config of the builder's Arena environment from its parts, merged by ``mdp2.compose``.

    The parts are the embodiment's, the task's, the one that records the progress of the task's completion criteria,
    relation placement's, and those of the enabled run-time variations, in this order. The embodiment and the task
    must be configured for the build first, as for the scene config.

    Args:
        builder: The builder whose Arena environment and options to build.
        placement_sampler: The live or recorded placement sampler, or None when no relations place objects.
        variation_setup: The build's variations.
        layout_pool_size: Number of relation-solved layouts that reset worlds draw from, when they do not replay
            recorded layouts.

    Returns:
        The task config, and what its parts record in the episode records.
    """
    from isaaclab_experimental import mdp2

    from isaaclab_arena.mdp2.placement import LAYOUT_ROW, solved_layouts

    arena_env = builder.arena_env
    embodiment, task = arena_env.embodiment, arena_env.task
    # The task gathers the embodiment's actions, observations, and events into one part, before its own.
    embodiment_part = build_embodiment_task_cfg(embodiment)
    task_part = task.get_mdp2_task_cfg()
    parts = [part for part in (embodiment_part, task_part) if part is not None]
    # A task whose MDP2 config mirrors its completion criteria also records their progress.
    criteria = _get_mirrored_progress_criteria(task, task_part)
    if criteria:
        parts.append(build_progress_task_cfg(task_part, criteria))
    tracked_events = task.get_mdp2_tracked_events() if task_part is not None else {}
    layouts = None
    replay_rows = []
    if placement_sampler is not None:
        replay = isinstance(placement_sampler, RecordedPlacementSampler)
        if replay:
            layouts = placement_sampler.recorded_samples
        else:
            layouts = solved_layouts(placement_sampler, layout_pool_size)
        placement_seed = builder.cfg.seed if builder.cfg.placement_seed is None else builder.cfg.placement_seed
        # After the reset events that set the defaults of the assets.
        parts.append(build_placement_task_cfg(placement_sampler, layouts, placement_seed, replay))
        if replay:
            replay_rows.append(LAYOUT_ROW)
        # Poses alone do not say which member of an object set a layout placed, so such layouts are not recorded.
        if not supports_recorded_placement(arena_env.get_placement_assets()):
            layouts = None
    # Variations reset after placement, since a variation can move an object that placement placed.
    runtime_variations = _get_mdp2_variations(variation_setup.enabled, builder.cfg.seed, variation_setup.scheduler)
    for mdp2_variation in runtime_variations.values():
        parts.append(build_variation_task_cfg(mdp2_variation))
        if mdp2_variation.replay_row is not None:
            replay_rows.append(mdp2_variation.replay_row)
    recording = _MDP2TaskRecording(
        runtime_variations=runtime_variations,
        layouts=layouts,
        replay_rows=tuple(replay_rows),
        criteria=criteria,
        tracked_events=tracked_events,
    )
    return mdp2.compose(*parts), recording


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


def build_progress_task_cfg(task_part: mdp2.TaskCfg, criteria: tuple[ProgressCriteria, ...]) -> mdp2.TaskCfg:
    """Build the partial MDP2 task config that records how many consecutive steps the milestone of each
    ``TrueForConsecutiveStepsCfg`` predicate of the task's completion criteria held.

    Args:
        task_part: The task's partial MDP2 task config, whose milestones mirror the criteria's predicates.
        criteria: The task's completion criteria.
    """
    from isaaclab_experimental import mdp2

    from isaaclab_arena.mdp2.progress import streak_quantities

    return mdp2.TaskCfg(quantities=streak_quantities(task_part, criteria))


def build_placement_task_cfg(
    placement_sampler: PlacementSampler | RecordedPlacementSampler,
    layouts: list[PlacementSample],
    seed: int,
    replay: bool,
) -> mdp2.TaskCfg:
    """Build the partial MDP2 task config of relation placement: a reset event that writes layouts, and the recorded
    row of each episode's layout.

    Args:
        placement_sampler: The live or recorded placement sampler, whose movable assets the event writes.
        layouts: The layouts that reset worlds draw from, or take in order when they replay recorded episodes.
        seed: The placement seed. The event's draws are seeded by it and the event's name.
        replay: Whether reset worlds take the layouts in order, as a replay of recorded episodes does.
    """
    from isaaclab_experimental import mdp2

    from isaaclab_arena.mdp2.placement import LAYOUT_EVENT_NAME, LAYOUT_ROW, make_layout_event, make_layout_row_quantity
    from isaaclab_arena.mdp2.variations import variation_seed

    layout_event = make_layout_event(
        layouts, placement_sampler.write_assets, seed=variation_seed(seed, LAYOUT_EVENT_NAME), replay=replay
    )
    return mdp2.TaskCfg(events={LAYOUT_EVENT_NAME: layout_event}, quantities={LAYOUT_ROW: make_layout_row_quantity()})


def build_variation_task_cfg(mdp2_variation: MDP2Variation) -> mdp2.TaskCfg:
    """Build the partial MDP2 task config of a run-time variation: its reset event and its recorded quantities."""
    from isaaclab_experimental import mdp2

    return mdp2.TaskCfg(events={mdp2_variation.event_name: mdp2_variation.event}, quantities=mdp2_variation.quantities)


def _assert_mdp2_buildable(builder: ArenaEnvBuilder) -> None:
    """Assert that the builder's Arena environment can be built as an MDP2 environment, before anything is built."""
    # Isaac Lab release/3.1.0, which Arena pins, runs MDP2 on Newton only. Lab main also runs it on OvPhysX.
    assert builder.resolved_physics_backend is PhysicsBackend.NEWTON, "MDP2 runs on Newton in Isaac Lab release/3.1.0"
    arena_env = builder.arena_env
    assert (
        arena_env.embodiment is not None and arena_env.task is not None
    ), "An MDP2 environment needs an embodiment and a task"


def _set_up_mdp2_variations(builder: ArenaEnvBuilder) -> _MDP2VariationSetup:
    """Apply the builder's Hydra overrides to its variations, assert that the enabled ones run in MDP2, and set up the
    replay of recorded samples and the recording of build-time draws."""
    variations = builder.get_variations_with_overrides()
    enabled_variations = get_enabled_variations_by_key(variations)
    # Before anything is built: a variation that MDP2 cannot run or show says so, rather than drawing values that
    # do not take effect.
    for variation in enabled_variations.values():
        variation.assert_supported_in_mdp2()
    # The recorded samples must match the enabled variations. Build-time variations and relation placement take them.
    scheduler = None
    if builder.cfg.recorded_variation_samples_path is not None:
        scheduler = configure_recorded_variation_replay(builder.cfg.recorded_variation_samples_path, variations)
    recorder = VariationRecorder()
    recorder.attach(variations)
    return _MDP2VariationSetup(enabled=enabled_variations, scheduler=scheduler, recorder=recorder)


def _get_mirrored_progress_criteria(task: TaskBase, task_part: mdp2.TaskCfg | None) -> tuple[ProgressCriteria, ...]:
    """Return the task's completion criteria if its MDP2 task config has a milestone for each of their predicates, and
    none otherwise."""
    from isaaclab_arena.mdp2.progress import progress_criteria, task_path

    if task_part is None:
        return ()
    criteria = progress_criteria(task.get_termination_cfg().success or [])
    milestones = []
    for criterion in criteria:
        for predicates in criterion.sequences.values():
            milestones += [predicate.path for predicate in predicates]
    if milestones and all(task_path(task_part, path) is not None for path in milestones):
        return criteria
    return ()


def _get_mdp2_variations(
    enabled_variations: dict[str, VariationBase], seed: int, scheduler: VariationReplayScheduler | None
) -> dict[str, MDP2Variation]:
    """Return the MDP2 versions of the enabled run-time variations, by key.

    Args:
        enabled_variations: The enabled variations, by key. Build-time variations have no MDP2 version.
        seed: The environment's seed. Each variation's draws are seeded by it and the variation's key.
        scheduler: The replay of recorded variation samples, or None. A variation replays its recorded samples when
            every source record holds them, and otherwise draws its values.
    """
    from isaaclab_arena.mdp2.variations import variation_seed

    source_records = [] if scheduler is None else scheduler.variation_record.episode_records
    mdp2_variations = {}
    for key, variation in enabled_variations.items():
        if isinstance(variation, RunTimeVariationBase):
            replay_samples = None
            if source_records and all(key in record.runtime_samples for record in source_records):
                replay_samples = [record.runtime_samples[key] for record in source_records]
            mdp2_variations[key] = variation.get_mdp2_variation(
                seed=variation_seed(seed, key), replay_samples=replay_samples
            )
    return mdp2_variations


def _get_build_time_samples(
    variation_recorder: VariationRecorder, runtime_variations: dict[str, MDP2Variation]
) -> dict[str, Any]:
    """Return the samples that the build-time variations drew, by key, with tensors as lists.

    Args:
        variation_recorder: The recorder of the variations, attached before the build-time variations applied.
        runtime_variations: The MDP2 run-time variations, by key, whose samples the episode records hold instead.
    """
    build_time_samples = {}
    for key, record in variation_recorder.records.items():
        sample = record.sample_for_episode(0, 0)
        if key not in runtime_variations and sample is not None:
            build_time_samples[key] = sample.tolist() if isinstance(sample, torch.Tensor) else sample
    return build_time_samples


def _get_mdp2_episode_results(
    builder: ArenaEnvBuilder,
    env_cfg: MDP2RLEnvCfg,
    recording: _MDP2TaskRecording,
    build_time_samples: dict[str, Any],
) -> MDP2EpisodeResults:
    """Return the episode results of an MDP2 environment, which turn its episode records into Arena's episode results.

    Args:
        builder: The builder whose Arena environment and options were built.
        env_cfg: The environment's config, whose control step times the progress.
        recording: What the parts of the environment's task record in the episode records.
        build_time_samples: The samples that the build-time variations drew, by key.
    """
    from isaaclab_arena.mdp2.episode_results import MDP2EpisodeResults
    from isaaclab_arena.mdp2.progress import MDP2Progress

    task = builder.arena_env.task
    return MDP2EpisodeResults(
        seed=builder.cfg.seed,
        variations=recording.runtime_variations,
        build_time_samples=build_time_samples,
        layouts=recording.layouts,
        language_instruction=builder.cfg.language_instruction or task.get_task_description(),
        progress=(
            MDP2Progress(
                criteria=recording.criteria,
                control_step_dt=env_cfg.sim.dt * env_cfg.decimation,
                tracked_event_names=tuple(recording.tracked_events),
            )
            if recording.criteria
            else None
        ),
        task_terms=tuple(task.get_episode_recorder_terms()),
        replay_rows=recording.replay_rows,
    )


def _assert_cameras_can_be_captured(scene_cfg: Any, camera_renderer: CameraRenderer) -> None:
    """Assert that the cameras of the scene, if any, render with a renderer that MDP2 can capture."""
    from isaaclab.sensors import CameraCfg

    cameras = [field.name for field in fields(scene_cfg) if isinstance(getattr(scene_cfg, field.name), CameraCfg)]
    assert not cameras or camera_renderer is CameraRenderer.NEWTON_WARP, (
        "MDP2 captures each step, physics included, in CUDA graphs, but the Isaac RTX renderer of the cameras"
        f" {cameras} synchronizes the GPU stream on every physics step to update its transforms. Select"
        " camera_renderer 'newton_warp'."
    )
