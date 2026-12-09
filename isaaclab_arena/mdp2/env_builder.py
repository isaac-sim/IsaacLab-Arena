# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build Isaac Lab MDP2 environment configs from Arena environments."""

from __future__ import annotations

import torch
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg

from isaaclab_arena.environments.control_rate import ARENA_DECIMATION, ARENA_SIM_DT
from isaaclab_arena.relations.runtime.placement_sampler import RecordedPlacementSampler, supports_recorded_placement
from isaaclab_arena.utils.physics_backend import PhysicsBackend
from isaaclab_arena.variations.mdp2_variation import MDP2Variation, variation_seed
from isaaclab_arena.variations.recorded_variation_replay import configure_recorded_variation_replay
from isaaclab_arena.variations.variation_base import RunTimeVariationBase, VariationBase, get_enabled_variations_by_key
from isaaclab_arena.variations.variation_recorder import VariationRecorder

if TYPE_CHECKING:
    from isaaclab.sim import SimulationCfg

    from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.mdp2.episode_results import MDP2EpisodeResults
    from isaaclab_arena.mdp2.progress import ProgressCriteria
    from isaaclab_arena.relations.runtime.placement_sampler import PlacementSample, PlacementSampler
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.tasks.task_base import TaskBase
    from isaaclab_arena.variations.variation_replay_scheduler import VariationReplayScheduler


@dataclass(frozen=True)
class MDP2VariationSetup:
    """The variations of an MDP2 build, set up before anything is built."""

    enabled: dict[str, VariationBase]
    """The enabled variations, by key, with the builder's Hydra overrides."""

    scheduler: VariationReplayScheduler | None
    """The replay of recorded variation samples, or None when the build draws its variations' values."""

    recorder: VariationRecorder
    """Records the build-time draws. The episode records hold the run-time ones, which the MDP2 events draw."""


@dataclass(frozen=True)
class MDP2TaskRecording:
    """What the parts of an MDP2 task record in the episode records, which the episode results read."""

    runtime_variations: dict[str, MDP2Variation]
    """The MDP2 run-time variations, by key."""

    layouts: list[PlacementSample] | None
    """The layouts that the recorded rows of relation placement index, or None when it places nothing."""

    replay_rows: tuple[str, ...]
    """Record columns that hold the row of the replayed source record that each episode took."""

    criteria: tuple[ProgressCriteria, ...]
    """The task's completion criteria, when its MDP2 task config mirrors them and records their progress, or none."""

    tracked_events: dict[str, mdp2.TaskCfg]
    """The task's tracked events, by name, whose occurrences the episode events record."""


def build_mdp2_env_cfg(
    scene: Scene,
    embodiment: EmbodimentBase,
    task: TaskBase,
    scene_cfg: Any,
    placement_sampler: PlacementSampler | RecordedPlacementSampler | None,
    variation_setup: MDP2VariationSetup,
    seed: int | None,
    env_cfg_callback: Callable[[MDP2RLEnvCfg], MDP2RLEnvCfg] | None = None,
) -> tuple[MDP2RLEnvCfg, MDP2TaskRecording]:
    """Build the MDP2 environment config from the configured embodiment, task, and merged scene config.

    Args:
        scene: The Arena scene, after its build-time variations.
        embodiment: The embodiment, configured for the build.
        task: The task, configured for the embodiment.
        scene_cfg: The merged scene config of the scene, embodiment, and task.
        placement_sampler: The live or recorded placement sampler, or None when no relations place objects.
        variation_setup: The build's variations.
        seed: The environment seed.
        env_cfg_callback: The environment's callback that tunes the config, or None.

    Returns:
        The environment config for ``MDP2RLEnv``, after ``env_cfg_callback`` tunes it, and what its task records in
        the episode records.
    """
    from isaaclab_newton.physics import NewtonCfg

    from isaaclab_arena.utils.isaaclab_utils.newton_warp_renderer import configure_arena_newton_warp_renderer

    _assert_scene_resets_supported(scene)
    task_cfg, recording = build_mdp2_task_cfg(embodiment, task, placement_sampler, variation_setup, seed)
    env_cfg = MDP2RLEnvCfg(
        sim=build_mdp2_sim_cfg(),
        scene=scene_cfg,
        task=task_cfg,
        decimation=ARENA_DECIMATION,
        seed=seed,
        # The episode results list when each tracked event occurred.
        record_episode_events=bool(recording.tracked_events),
    )
    if env_cfg_callback is not None:
        env_cfg = env_cfg_callback(env_cfg)
        assert isinstance(env_cfg.sim.physics, NewtonCfg), "Environment callback changed the physics away from Newton."
    _assert_cameras_can_be_captured(env_cfg.scene)
    # Arena's lights are set for Isaac RTX; light every Newton Warp camera with them converted to radiance.
    configure_arena_newton_warp_renderer(env_cfg.scene)
    return env_cfg, recording


def build_mdp2_sim_cfg() -> SimulationCfg:
    """Build the simulation config of an MDP2 environment: Newton at Arena's physics step, rendering once per step."""
    import isaaclab.sim as sim_utils

    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import ArenaPhysicsCfg

    return sim_utils.SimulationCfg(dt=ARENA_SIM_DT, render_interval=ARENA_DECIMATION, physics=ArenaPhysicsCfg().newton)


def build_mdp2_task_cfg(
    embodiment: EmbodimentBase,
    task: TaskBase,
    placement_sampler: PlacementSampler | RecordedPlacementSampler | None,
    variation_setup: MDP2VariationSetup,
    seed: int | None,
) -> tuple[mdp2.TaskCfg, MDP2TaskRecording]:
    """Build the MDP2 task config by merging the parts of the embodiment, task, task progress, relation placement, and
    variations, in this order.

    Args:
        embodiment: The embodiment, configured for the build.
        task: The task, configured for the embodiment.
        placement_sampler: The live or recorded placement sampler, or None when no relations place objects.
        variation_setup: The build's variations.
        seed: The environment seed, which seeds the variations' draws.

    Returns:
        The task config, and what its parts record in the episode records.
    """

    from isaaclab_arena.mdp2.placement import LAYOUT_ROW

    embodiment_part = build_embodiment_task_cfg(embodiment)
    task_part = task.get_mdp2_task_cfg()
    # Without the task's terminations and time limit, episodes would never end.
    assert task_part is not None, f"The task '{type(task).__name__}' has no MDP2 version"
    parts = [embodiment_part, task_part]
    # A task whose MDP2 config mirrors its completion criteria also records their progress.
    criteria = _get_mirrored_progress_criteria(task, task_part)
    if criteria:
        parts.append(build_progress_task_cfg(task_part, criteria))
    tracked_events = task.get_mdp2_tracked_events()
    layouts = None
    replay_rows = []
    if placement_sampler is not None:
        # After the reset events that set the defaults of the assets.
        placement_part, layouts = build_placement_task_cfg(placement_sampler)
        parts.append(placement_part)
        if isinstance(placement_sampler, RecordedPlacementSampler):
            replay_rows.append(LAYOUT_ROW)
    # Variations reset after placement, since a variation can move an object that placement placed.
    runtime_variations = _get_mdp2_variations(variation_setup.enabled, seed, variation_setup.scheduler)
    for mdp2_variation in runtime_variations.values():
        parts.append(build_variation_task_cfg(mdp2_variation))
        if mdp2_variation.replay_row is not None:
            replay_rows.append(mdp2_variation.replay_row)
    recording = MDP2TaskRecording(
        runtime_variations=runtime_variations,
        layouts=layouts,
        replay_rows=tuple(replay_rows),
        criteria=criteria,
        tracked_events=tracked_events,
    )
    task_cfg = mdp2.compose(*parts)
    _assert_terms_capturable(task_cfg)
    return task_cfg, recording


def build_embodiment_task_cfg(embodiment: EmbodimentBase) -> mdp2.TaskCfg:
    """Build the partial MDP2 task config of the embodiment's actions, observations, and events.

    Args:
        embodiment: The embodiment, which must have MDP2 actions.
    """

    actions = embodiment.get_mdp2_actions()
    assert actions is not None, f"The embodiment '{embodiment.name}' has no MDP2 version"
    return mdp2.TaskCfg(
        actions=actions,
        observations=embodiment.get_mdp2_observations(),
        events=embodiment.get_mdp2_events(),
        terminations=embodiment.get_mdp2_terminations(),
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
) -> tuple[mdp2.TaskCfg, list[PlacementSample]]:
    """Build the partial MDP2 task config of relation placement: a reset event that places each reset world's assets,
    and the recorded row of each episode's layout.

    Args:
        placement_sampler: The live placement sampler, which gives each reset world its next solved layout, or the
            recorded one, which gives it the layout of the recorded episode that it replays.

    Returns:
        The task config, and the layouts that the recorded rows index. Placing assets adds the layouts of a live
        sampler to the list.
    """

    from isaaclab_arena.mdp2.placement import LAYOUT_EVENT_NAME, LAYOUT_ROW, make_layout_event, make_layout_row_quantity

    layout_event = make_layout_event(placement_sampler)
    task_cfg = mdp2.TaskCfg(
        events={LAYOUT_EVENT_NAME: layout_event}, quantities={LAYOUT_ROW: make_layout_row_quantity()}
    )
    return task_cfg, layout_event.term.torch.compute.layouts


def build_variation_task_cfg(mdp2_variation: MDP2Variation) -> mdp2.TaskCfg:
    """Build the partial MDP2 task config of a run-time variation: its reset event and its recorded quantities."""

    return mdp2.TaskCfg(events={mdp2_variation.event_name: mdp2_variation.event}, quantities=mdp2_variation.quantities)


def set_up_mdp2_variations(builder: ArenaEnvBuilder) -> MDP2VariationSetup:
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
    return MDP2VariationSetup(enabled=enabled_variations, scheduler=scheduler, recorder=recorder)


def build_mdp2_episode_results(
    builder: ArenaEnvBuilder,
    env_cfg: MDP2RLEnvCfg,
    recording: MDP2TaskRecording,
    variation_setup: MDP2VariationSetup,
) -> MDP2EpisodeResults:
    """Return the episode results of an MDP2 environment, which turn its episode records into Arena's episode results.

    Args:
        builder: The builder whose Arena environment and options were built.
        env_cfg: The environment's config, whose control step the progress of tracked events holds.
        recording: What the parts of the environment's task record in the episode records.
        variation_setup: The build's variations, after the build-time ones drew their samples.
    """
    from isaaclab_arena.mdp2.episode_results import MDP2EpisodeResults
    from isaaclab_arena.mdp2.progress import MDP2Progress

    arena_env = builder.arena_env
    task = arena_env.task
    layouts = recording.layouts
    # Poses alone do not say which member of an object set a layout placed, so such layouts are not recorded.
    if layouts is not None and not supports_recorded_placement(arena_env.get_placement_assets()):
        layouts = None
    return MDP2EpisodeResults(
        seed=builder.cfg.seed,
        variations=recording.runtime_variations,
        build_time_samples=_get_build_time_samples(variation_setup.recorder, recording.runtime_variations),
        layouts=layouts,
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


def assert_mdp2_buildable(builder: ArenaEnvBuilder) -> None:
    """Assert that the builder's Arena environment and options can be built as an MDP2 environment."""
    # TODO(xyao, 2026-12-14): Enable OvPhysX, which Isaac Lab's MDP2 also runs on.
    assert builder.resolved_physics_backend is PhysicsBackend.NEWTON, "Arena builds MDP2 environments on Newton only"
    arena_env = builder.arena_env
    assert (
        arena_env.embodiment is not None and arena_env.task is not None
    ), "An MDP2 environment needs an embodiment and a task"
    # MDP2 builds do not apply these yet. Reject them rather than build an environment without them.
    # TODO(xyao, 2026-12-14): Remove once MDP2 builds apply env_cfg_override.
    assert not builder.cfg.env_cfg_override, "MDP2 builds do not apply env_cfg_override yet"
    # TODO(xyao, 2026-12-14): Remove once MDP2 builds record trajectories and datasets.
    assert not (
        builder.cfg.record_trajectories
        or builder.cfg.recorder_dataset_filename is not None
        or builder.cfg.recorder_dataset_export_dir_path is not None
    ), "MDP2 builds do not record trajectories or datasets yet"
    assert builder.cfg.language_instruction is None, "MDP2 configs have no task description to set"


def _get_mirrored_progress_criteria(task: TaskBase, task_part: mdp2.TaskCfg) -> tuple[ProgressCriteria, ...]:
    """Return the task's completion criteria if its MDP2 task config has a milestone for each of their predicates, and
    none otherwise."""
    from isaaclab_arena.mdp2.progress import progress_criteria, task_path

    criteria = progress_criteria(task.get_termination_cfg().success or [])
    milestones = []
    for criterion in criteria:
        for predicates in criterion.sequences.values():
            milestones += [predicate.path for predicate in predicates]
    if milestones and all(task_path(task_part, path) is not None for path in milestones):
        return criteria
    return ()


def _get_mdp2_variations(
    enabled_variations: dict[str, VariationBase], seed: int | None, scheduler: VariationReplayScheduler | None
) -> dict[str, MDP2Variation]:
    """Return the MDP2 versions of the enabled run-time variations, by key.

    Args:
        enabled_variations: The enabled variations, by key. Build-time variations have no MDP2 version.
        seed: The environment's seed. Each variation's draws are seeded by it and the variation's key.
        scheduler: The replay of recorded variation samples, or None. A variation replays its recorded samples when
            every source record holds them, and otherwise draws its values.
    """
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
        f" {cameras} do not render with Newton Warp. Isaac RTX synchronizes the GPU stream on every physics step to"
        " update its transforms. Set cameras.renderer to 'newton_warp'."
    )
