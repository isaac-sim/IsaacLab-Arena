# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build and execute typed Arena runs and experiments for an evaluation frontend."""

from __future__ import annotations

import time
import traceback
from copy import copy, deepcopy
from dataclasses import fields, replace
from pathlib import Path
from typing import TYPE_CHECKING

from isaaclab_arena.assets.registries import EnvironmentRegistry, PolicyRegistry
from isaaclab_arena.environments.arena_env_builder_cfg import EnvType
from isaaclab_arena.environments.arena_environment_factory import LabMDP2EnvironmentCfg
from isaaclab_arena.evaluation.arena_experiment import ArenaExperimentCfg
from isaaclab_arena.evaluation.arena_experiment_result import ARENA_SINGLE_RUN_PLACEMENT_DIAGNOSTICS_FILENAME
from isaaclab_arena.evaluation.arena_run import ArenaRunCfg, ArenaRunResult
from isaaclab_arena.evaluation.legacy_graph_environment_cli import (
    LegacyGraphEnvironmentCfg,
    build_arena_builder_from_legacy_graph,
    load_graph_spec_from_graph,
)
from isaaclab_arena.evaluation.resource_cleanup import close_run_resources
from isaaclab_arena.evaluation.rollout import rollout_policy
from isaaclab_arena.evaluation.run_outputs import write_run_outputs
from isaaclab_arena.evaluation.run_status import RunStatus
from isaaclab_arena.recording.episode_results import read_episode_records
from isaaclab_arena.relations.placement_diagnostics import AggregatedPlacementDiagnostics
from isaaclab_arena.relations.pooled_object_placer import PlacementPoolFillError
from isaaclab_arena.relations.runtime.placement_events import get_placement_diagnostics
from isaaclab_arena.utils.compute_resource.resource_usage_tracker import ResourceUsageTrackerDaemon
from isaaclab_arena.utils.timer import print_timer_stats, reset_timer_stats
from isaaclab_arena.variations.variations_hydra import overrides_from_dict
from isaaclab_arena.video.video_recording import VideoRecordingCfg, add_viewport_visualizer, wrap_env_for_video

if TYPE_CHECKING:
    import gymnasium as gym

    from isaaclab_experimental.envs import MDP2RLEnvCfg

    from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
    from isaaclab_arena.environment_spec.arena_env_graph_spec import ArenaEnvGraphSpec
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.policy.policy_base import PolicyBase, PolicyCfg
    from isaaclab_arena.relations.placement_diagnostics import PlacementDiagnostics


def execute_experiment(
    experiment_cfg: ArenaExperimentCfg,
    output_dir: Path,
    record_viewport_video: bool = False,
    record_camera_video: bool = False,
    continue_on_error: bool = False,
) -> list[ArenaRunResult]:
    """Execute an experiment's runs in order and return their results.

    Args:
        experiment_cfg: Named Run configurations that make up the Experiment.
        output_dir: Directory containing one output subdirectory per run.
        record_viewport_video: Whether to record the viewport for each run.
        record_camera_video: Whether to record observation cameras for each run.
        continue_on_error: Whether to continue with later runs after one fails.

    Returns:
        One result per attempted run, in execution order.
    """
    results = []
    for run_cfg in experiment_cfg.runs.values():
        print(f"Running run '{run_cfg.name}'", flush=True)
        run_output_dir = output_dir / run_cfg.name
        # Clear timers.
        reset_timer_stats()
        start_timestamp_ns = time.time_ns()
        try:
            # Load before the rollout, so a graph YAML edited or deleted during the Run fails this Run only.
            graph_spec = _load_graph_spec(run_cfg)
            with ResourceUsageTrackerDaemon() as resource_tracker:
                result = build_and_run(
                    run_cfg,
                    output_dir=run_output_dir,
                    video_cfg=VideoRecordingCfg(
                        record_viewport_video=record_viewport_video,
                        record_camera_video=record_camera_video,
                        video_base_dir=str(run_output_dir),
                    ),
                )
        except Exception as error:
            results.append(
                ArenaRunResult(
                    run_name=run_cfg.name,
                    status=RunStatus.FAILED,
                    start_timestamp_ns=start_timestamp_ns,
                    end_timestamp_ns=time.time_ns(),
                )
            )
            print(f"Run '{run_cfg.name}' failed with error: {error}", flush=True)
            print(f"Traceback: {traceback.format_exc()}", flush=True)
            if not continue_on_error:
                raise
            continue

        print_timer_stats()
        write_run_outputs(run_output_dir, result, graph_spec, resource_tracker.get_usage())
        results.append(result)
    return results


def _load_graph_spec(run_cfg: ArenaRunCfg) -> ArenaEnvGraphSpec | None:
    """Return the graph spec a Run's environment is built from, or None for a Python environment."""
    if not isinstance(run_cfg.environment, LegacyGraphEnvironmentCfg):
        return None
    return load_graph_spec_from_graph(run_cfg.environment)


def build_and_run(
    cfg: ArenaRunCfg,
    output_dir: str | Path,
    video_cfg: VideoRecordingCfg | None = None,
) -> ArenaRunResult:
    """Run the same policy rollout for each scene rebuild and collect placement diagnostics.

    Manager-based environments own their episode recorders. For MDP2, Arena attaches
    those evaluation features to the Lab environment before handing it to rollout_policy().
    """
    start_timestamp_ns = time.time_ns()
    # TODO(xinjieyao, 2026-11-15): Move the per-rebuild collectors (placement diagnostics and the coming
    # inference usage) behind one interface with before_rollout(), after_rollout() and on_error() hooks, so this
    # function need not know about each of them.
    placement_diagnostics_per_rebuild: list[PlacementDiagnostics] = []
    output_dir = str(output_dir)
    video_cfg = video_cfg or VideoRecordingCfg(video_base_dir=output_dir)
    _validate_replay_files(cfg)
    episodes_per_rebuild = _episodes_per_rebuild(cfg)

    for rebuild_index, num_episodes in enumerate(episodes_per_rebuild):
        env = None
        policy = None
        try:
            rebuild_video_cfg = replace(
                video_cfg,
                video_base_dir=output_dir,
                camera_name_prefix=f"robot-cam-rebuild{rebuild_index}",
                viewport_name_prefix=f"viewport-rebuild{rebuild_index}",
            )
            rebuild_cfg = _cfg_for_rebuild(cfg, rebuild_index)
            env, diagnostics = build_evaluation_env(
                rebuild_cfg, rebuild_video_cfg, Path(output_dir), rebuild_index, num_episodes
            )
            if diagnostics is not None:
                placement_diagnostics_per_rebuild.append(diagnostics)
            policy = _build_policy_from_cfg(rebuild_cfg)
            num_steps, num_episodes = _resolve_rollout_limit(rebuild_cfg, policy, num_episodes)
            env = wrap_env_for_video(env, rebuild_video_cfg, num_steps, num_episodes)
            rollout_policy(env, policy, num_steps=num_steps, num_episodes=num_episodes)
        except Exception as error:
            # A failed fill leaves no pool to read its diagnostics from, so they are taken from its error.
            if isinstance(error, PlacementPoolFillError):
                placement_diagnostics_per_rebuild.append(error.diagnostics)
            _aggregate_and_write_placement_diagnostics(placement_diagnostics_per_rebuild, output_dir)
            raise
        finally:
            close_run_resources(policy, env)

    placement_diagnostics = _aggregate_and_write_placement_diagnostics(placement_diagnostics_per_rebuild, output_dir)
    return ArenaRunResult(
        run_name=cfg.name,
        status=RunStatus.COMPLETED,
        start_timestamp_ns=start_timestamp_ns,
        end_timestamp_ns=time.time_ns(),
        placement_diagnostics=placement_diagnostics,
    )


def _aggregate_and_write_placement_diagnostics(
    placement_diagnostics_per_fill: list[PlacementDiagnostics], output_dir: str | Path
) -> AggregatedPlacementDiagnostics | None:
    """Return the fills' diagnostics as a run's placement diagnostics, written to its placement diagnostics file in
    output_dir, or None without writing a file when there are no fills.

    Args:
        placement_diagnostics_per_fill: Diagnostics of each placement pool fill of the run, in order.
        output_dir: Run output directory, created if needed.
    """
    if not placement_diagnostics_per_fill:
        return None
    placement_diagnostics = AggregatedPlacementDiagnostics(placement_diagnostics_per_fill)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    placement_diagnostics.save(Path(output_dir) / ARENA_SINGLE_RUN_PLACEMENT_DIAGNOSTICS_FILENAME)
    return placement_diagnostics


def _cfg_for_rebuild(cfg: ArenaRunCfg, rebuild_index: int) -> ArenaRunCfg:
    """Return an isolated config with this rebuild's seed and replay source."""
    cfg = deepcopy(cfg)
    cfg.environment_builder.seed += rebuild_index
    if cfg.recorded_variation_samples_paths is not None:
        cfg.environment_builder.recorded_variation_samples_path = cfg.recorded_variation_samples_paths[rebuild_index]
        cfg.recorded_variation_samples_paths = None
    return cfg


def build_evaluation_env(
    run: ArenaRunCfg, video: VideoRecordingCfg, output_dir: Path, rebuild: int, num_episodes: int | None
) -> tuple[gym.Env, PlacementDiagnostics | None]:
    """Build a manager-based or MDP2 environment and configure episode recording.

    Args:
        run: Run settings for this rebuild.
        video: Camera and viewport recording options.
        output_dir: Run directory for episode results and datasets.
        rebuild: Zero-based rebuild index used in output filenames.
        num_episodes: Episode limit for this rebuild, or None for a step limit.

    Returns:
        The environment and diagnostics from the initial placement pool fill.
        Diagnostics are None if the build used no placement pool.
    """
    path = output_dir / f"episode_results_rebuild{rebuild}.jsonl"
    if isinstance(run.environment, LabMDP2EnvironmentCfg):
        from isaaclab_arena.environments.arena_environment_factory import load_lab_environment

        gym_id, cfg = load_lab_environment(run)
        env = _build_mdp2_environment(run, video, path, rebuild, num_episodes, gym_id, cfg)
        return env, None
    if run.environment_builder.env_type is EnvType.MDP2:
        builder = build_arena_builder_from_run_cfg(run, rebuild)
        gym_id, registered_cfg, _ = builder.build_registered()
        # Keep evaluation settings local to this run, separate from the Gym registration.
        env = _build_mdp2_environment(
            run,
            video,
            path,
            rebuild,
            num_episodes,
            gym_id,
            copy(registered_cfg),
            embodiment=builder.arena_env.embodiment,
            task_description=builder.arena_env.task.get_task_description(),
        )
        return env, builder.placement_diagnostics

    env = _build_environment_from_cfg(run, video, output_dir=str(output_dir), rebuild_index=rebuild)
    try:
        env.unwrapped.episode_recorder.set_job_name(run.name)
        env.unwrapped.episode_recorder.set_output_path(str(path))
        return env, get_placement_diagnostics(env)
    except Exception:
        env.close()
        raise


def _build_mdp2_environment(
    run: ArenaRunCfg,
    video: VideoRecordingCfg,
    path: Path,
    rebuild: int,
    num_episodes: int | None,
    gym_id: str,
    cfg: MDP2RLEnvCfg,
    *,
    embodiment: EmbodimentBase | None = None,
    task_description: str | None = None,
) -> gym.Env:
    """Apply run settings before Lab allocates its episode buffers and captures the step graph."""
    from isaaclab_arena.environments.mdp2_evaluation import make_mdp2_evaluation
    from isaaclab_arena.recording.mdp2_trajectories import dataset_recorder_cfg
    from isaaclab_arena.video.video_recording import add_mdp2_recording_observations

    assert not run.environment_builder.mimic, "Mimic data generation requires its manager-based environment."
    instruction = run.environment_builder.language_instruction
    cfg.episode_budget = num_episodes
    if video.record_viewport_video:
        add_viewport_visualizer(cfg)
    hide_camera_obs = video.record_camera_video and add_mdp2_recording_observations(cfg)
    dataset = dataset_recorder_cfg(run, embodiment, path, rebuild)
    if dataset:
        cfg.env_name = run.environment.gym_id if isinstance(run.environment, LabMDP2EnvironmentCfg) else gym_id
    return make_mdp2_evaluation(
        gym_id,
        cfg,
        job_name=run.name,
        instruction=task_description if instruction is None else instruction,
        results_path=path,
        dataset=dataset,
        hide_camera_obs=hide_camera_obs,
    )


def _build_environment_from_cfg(
    cfg: ArenaRunCfg,
    video_cfg: VideoRecordingCfg,
    output_dir: str | Path,
    rebuild_index: int = 0,
) -> gym.Env:
    """Build a manager-based environment with its dataset recorder configured for this rebuild.

    Args:
        cfg: The run whose environment is being built.
        video_cfg: Recording options. Viewport recording adds a visualizer to the environment.
        output_dir: Directory the run's recorded dataset is exported to.
        rebuild_index: Index of the rebuild this environment serves.
    """
    # Copy runtime-derived recorder output options into the builder cfg so
    # ArenaEnvBuilder.build_env_cfg sees them without mutating the caller's run config.
    run_cfg = deepcopy(cfg)
    run_cfg.environment_builder.recorder_dataset_export_dir_path = str(output_dir)
    run_cfg.environment_builder.recorder_dataset_filename = f"dataset_{cfg.name}_rebuild{rebuild_index}"
    arena_builder = build_arena_builder_from_run_cfg(run_cfg, rebuild_index=rebuild_index)
    env_cfg, env_kwargs = arena_builder.build_env_cfg()
    if video_cfg.record_viewport_video:
        add_viewport_visualizer(env_cfg)
    return arena_builder.make_registered(env_cfg, env_kwargs)


def build_arena_builder_from_run_cfg(cfg: ArenaRunCfg, rebuild_index: int = 0) -> ArenaEnvBuilder:
    """Build an Arena environment from a typed config or a legacy graph.

    Args:
        cfg: The run whose environment is being built.
        rebuild_index: Index of the rebuild the builder serves.
    """
    hydra_overrides = overrides_from_dict(cfg.variations)
    # TODO(cvolk, 2026-07-07): [typed-config-migration] Remove the legacy branch when graph environments
    # have typed configs and no longer require the argparse construction path.
    return (
        build_arena_builder_from_legacy_graph(
            cfg.environment,
            environment_builder=cfg.environment_builder,
            hydra_overrides=hydra_overrides,
            rebuild_index=rebuild_index,
            policy_cfg=cfg.policy,
        )
        if isinstance(cfg.environment, LegacyGraphEnvironmentCfg)
        else _build_arena_builder_from_cfg(cfg, hydra_overrides, rebuild_index)
    )


def _build_arena_builder_from_cfg(cfg: ArenaRunCfg, hydra_overrides: list[str], rebuild_index: int) -> ArenaEnvBuilder:
    """Build an Arena environment builder from a registered typed config."""
    # ArenaEnvBuilder imports pxr modules that must not load before SimulationApp.
    # Keep this runtime import deferred even though the type-only import is at the top.
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder

    environment_factory_type = EnvironmentRegistry().get_factory_type_for_cfg(cfg.environment)
    arena_environment = environment_factory_type().build(cfg.environment)
    return ArenaEnvBuilder(
        arena_environment,
        cfg.environment_builder,
        hydra_overrides=hydra_overrides,
        rebuild_index=rebuild_index,
        policy_cfg=cfg.policy,
    )


def _build_policy_from_cfg(cfg: ArenaRunCfg) -> PolicyBase:
    """Instantiate the registered policy configured by a run."""
    policy_cfg = _policy_cfg_for_num_envs(cfg.policy, cfg.environment_builder.num_envs)
    policy_type = PolicyRegistry().get_policy_type_for_cfg(policy_cfg)
    return policy_type(policy_cfg)


def _policy_cfg_for_num_envs(policy_cfg: PolicyCfg, num_envs: int) -> PolicyCfg:
    """Align legacy policy batch-size fields with the environment batch size."""
    # TODO(cvolk, 2026-07-06): [typed-config-migration] Remove the duplicated policy ``num_envs`` fields and
    # this adapter once policies receive the environment batch size as runtime context.
    if "num_envs" not in {config_field.name for config_field in fields(policy_cfg)}:
        return policy_cfg
    return replace(policy_cfg, num_envs=num_envs)


def _resolve_rollout_limit(
    cfg: ArenaRunCfg,
    policy: PolicyBase,
    num_episodes: int | None,
) -> tuple[int | None, int | None]:
    """Resolve a configured rollout limit or use the policy's intrinsic length."""
    if cfg.environment_builder.recorded_variation_samples_path is not None:
        assert not policy.has_length(), (
            f"Run '{cfg.name}' cannot replay recorded variation samples with a finite-action policy; "
            "finite policies do not restart their action sequence across episodes"
        )
    num_steps = cfg.rollout_limit.num_steps
    if num_steps is None and num_episodes is None:
        assert (
            policy.has_length()
        ), f"Run '{cfg.name}' must configure num_steps or num_episodes because its policy has no intrinsic length"
        num_steps = policy.length()
        assert num_steps is not None and num_steps > 0, f"Policy for run '{cfg.name}' has no usable length"
    return num_steps, num_episodes


def _validate_replay_files(cfg: ArenaRunCfg) -> None:
    """Check multiple distinct replay files before building any simulation environments."""
    replay_paths = cfg.recorded_variation_samples_paths
    # The first rebuild already validates a single replay file before building the environment.
    if replay_paths is None or len(set(replay_paths)) < 2:
        return

    # Variation classes import Isaac Lab modules, so defer this until SimulationApp is running.
    from isaaclab_arena.variations.recorded_variation_replay import load_validated_variation_record

    assert not isinstance(
        cfg.environment, LabMDP2EnvironmentCfg
    ), f"Run '{cfg.name}' requires an Arena variation definition to replay samples"
    builder = build_arena_builder_from_run_cfg(_cfg_for_rebuild(cfg, 0))
    variations = builder.get_variations_with_overrides()
    for rebuild_index, replay_path in enumerate(replay_paths):
        try:
            load_validated_variation_record(replay_path, variations)
        except Exception as error:
            error.add_note(f"Run '{cfg.name}', replay file for rebuild {rebuild_index}: {replay_path}")
            raise


def _episodes_per_rebuild(cfg: ArenaRunCfg) -> list[int | None]:
    """Resolve one rollout episode budget per environment rebuild."""
    if cfg.rollout_limit.num_episodes_per_rebuild is not None:
        return list(cfg.rollout_limit.num_episodes_per_rebuild)
    if cfg.recorded_variation_samples_paths is not None:
        if cfg.rollout_limit.num_episodes is None:
            return [_recorded_episode_count(path) for path in cfg.recorded_variation_samples_paths]

    total_num_episodes = cfg.rollout_limit.num_episodes
    replay_path = cfg.environment_builder.recorded_variation_samples_path
    if replay_path is not None and total_num_episodes is None:
        return [_recorded_episode_count(replay_path)] * cfg.num_rebuilds
    return _split_episodes_across_rebuilds(total_num_episodes, cfg.num_rebuilds, cfg.name)


def _recorded_episode_count(path: str) -> int:
    """Return the number of episode rows in one replay JSONL."""
    records = read_episode_records(path)
    assert records, f"Recorded variation samples must list at least one episode: {path}"
    return len(records)


def _split_episodes_across_rebuilds(
    num_episodes: int | None,
    num_rebuilds: int,
    run_name: str,
) -> list[int | None]:
    """Split a run's episode budget as evenly as possible across rebuilds."""
    if num_episodes is None:
        return [None] * num_rebuilds
    assert num_episodes >= num_rebuilds, (
        f"Run '{run_name}': num_episodes ({num_episodes}) must be >= num_rebuilds "
        f"({num_rebuilds}) so each rebuild runs at least one episode"
    )
    base, remainder = divmod(num_episodes, num_rebuilds)
    return [base + int(rebuild_index < remainder) for rebuild_index in range(num_rebuilds)]
