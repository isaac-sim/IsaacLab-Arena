# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build Isaac Lab MDP2 environment configs from Arena environments."""

from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING, Any

from isaaclab_arena.utils.camera_renderer import CameraRenderer
from isaaclab_arena.utils.configclass import combine_configclass_instances
from isaaclab_arena.utils.physics_backend import PhysicsBackend
from isaaclab_arena.variations.variation_base import RunTimeVariationBase, VariationBase, get_enabled_variations_by_key

if TYPE_CHECKING:
    from isaaclab.sim import SimulationCfg
    from isaaclab_experimental import mdp2
    from isaaclab_experimental.envs import MDP2RLEnvCfg

    from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.mdp2.variations import MDP2Variation
    from isaaclab_arena.relations.runtime.placement_sampler import PlacementSampler


def build_mdp2_env_cfg(builder: ArenaEnvBuilder, layout_pool_size: int = 256) -> MDP2RLEnvCfg:
    """Build the Isaac Lab MDP2 environment config of the builder's Arena environment.

    The scene comes from the scene, embodiment, and task. The MDP is assembled from parts: the embodiment's MDP2
    actions, observations, and events form one part of the task, the task's partial MDP2 task config,
    ``get_mdp2_task_cfg()``, another, and ``mdp2.compose`` merges the parts entry by entry. Only the task returns a task
    config: relation placement returns a reset event, which draws solved layouts from a pool on the GPU, and becomes a
    part here.

    The builder's Hydra overrides enable and tune the variations, and build-time variations change the assets before the
    scene config is built. Each enabled run-time variation becomes a reset event after placement, from the variation's
    ``get_mdp2_variation()``, whose value every episode record holds.

    The cameras keep the size and renderer that the environment and the builder's ``cfg.camera_renderer`` select, and
    the Newton Warp cameras convert the lights' intensities, after build-time variations, to radiance, since Arena sets
    them for Isaac RTX. Every enabled variation must run in MDP2 environments, see
    ``VariationBase.assert_supported_in_mdp2()``.

    Args:
        builder: The builder whose Arena environment and options to build.
        layout_pool_size: Number of relation-solved layouts that reset worlds draw from.

    Returns:
        The environment config, for ``MDP2RLEnv``, after the environment's ``env_cfg_callback`` tunes it.
    """
    from isaaclab_experimental.envs import MDP2RLEnvCfg, ResetStep

    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import ARENA_DECIMATION
    from isaaclab_arena.utils.isaaclab_utils.newton_warp_renderer import render_newton_warp_cameras_with_arena_lighting

    _assert_mdp2_buildable(builder)
    enabled_variations = _set_up_mdp2_variations(builder)
    embodiment, task = builder.arena_env.embodiment, builder.arena_env.task
    # Build-time variations can change object geometry, so relation placement runs after them.
    builder._apply_build_time_variations()
    placement_sampler = builder._prepare_relation_placement(None)
    embodiment.configure_physics_backend(PhysicsBackend.NEWTON)
    # Fit the cameras and select their renderer before embodiment.get_scene_cfg() reads them.
    builder._apply_camera_resolution_mode()
    builder._apply_camera_renderer()
    task.configure_for_embodiment(embodiment)
    scene_cfg = build_mdp2_scene_cfg(builder)
    task_cfg = build_mdp2_task_cfg(builder, placement_sampler, enabled_variations, layout_pool_size)
    env_cfg = MDP2RLEnvCfg(
        sim=build_mdp2_sim_cfg(),
        scene=scene_cfg,
        task=task_cfg,
        decimation=ARENA_DECIMATION,
        seed=builder.cfg.seed,
        # Render again after resets, so that the first images of an episode show its new layout.
        reset_step=[ResetStep.EVENTS, ResetStep.COMMIT, ResetStep.RENDER, ResetStep.OBSERVE],
    )
    arena_env = builder.arena_env
    if arena_env.env_cfg_callback is not None:
        env_cfg = arena_env.env_cfg_callback(env_cfg)
    # Arena's lights are set for Isaac RTX; light every Newton Warp camera with them converted to radiance, including
    # the cameras that the environment callback adds.
    render_newton_warp_cameras_with_arena_lighting(env_cfg.scene)
    return env_cfg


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
    placement_sampler: PlacementSampler | None,
    enabled_variations: dict[str, VariationBase],
    layout_pool_size: int,
) -> mdp2.TaskCfg:
    """Build the MDP2 task config of the builder's Arena environment from its parts, merged by ``mdp2.compose``.

    The parts are the embodiment's, the task's, relation placement's, and those of the enabled run-time variations, in
    this order. The embodiment and the task must be configured for the build first, as for the scene config.

    Args:
        builder: The builder whose Arena environment and options to build.
        placement_sampler: The live placement sampler, or None when no relations place objects.
        enabled_variations: The enabled variations, by key.
        layout_pool_size: Number of relation-solved layouts that reset worlds draw from.
    """
    from isaaclab_experimental import mdp2

    embodiment, task = builder.arena_env.embodiment, builder.arena_env.task
    # The task gathers the embodiment's actions, observations, and events into one part, before its own.
    embodiment_part = build_embodiment_task_cfg(embodiment)
    parts = [part for part in (embodiment_part, task.get_mdp2_task_cfg()) if part is not None]
    if placement_sampler is not None:
        # After the reset events that set the defaults of the assets.
        parts.append(build_placement_task_cfg(placement_sampler, layout_pool_size))
    # Variations reset after placement, since a variation can move an object that placement placed.
    for mdp2_variation in _get_mdp2_variations(enabled_variations, builder.cfg.seed).values():
        parts.append(build_variation_task_cfg(mdp2_variation))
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


def build_placement_task_cfg(placement_sampler: PlacementSampler, layout_pool_size: int) -> mdp2.TaskCfg:
    """Build the partial MDP2 task config of relation placement: a reset event that writes solved layouts.

    Args:
        placement_sampler: The live placement sampler, whose pool holds solved layouts.
        layout_pool_size: Number of layouts drawn from the sampler's pool, which reset worlds draw from.
    """
    from isaaclab_experimental import mdp2

    from isaaclab_arena.mdp2.placement import LAYOUT_EVENT_NAME, make_layout_event

    return mdp2.TaskCfg(events={LAYOUT_EVENT_NAME: make_layout_event(placement_sampler, layout_pool_size)})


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
    assert (
        builder.cfg.recorded_variation_samples_path is None
    ), "MDP2 environments do not replay recorded variation samples yet"


def _set_up_mdp2_variations(builder: ArenaEnvBuilder) -> dict[str, VariationBase]:
    """Return the builder's enabled variations, by key, with its Hydra overrides, and assert that each runs in MDP2."""
    enabled_variations = get_enabled_variations_by_key(builder.get_variations_with_overrides())
    # Before anything is built: a variation that MDP2 cannot run or show says so, rather than drawing values that
    # do not take effect.
    for variation in enabled_variations.values():
        variation.assert_supported_in_mdp2()
    return enabled_variations


def _get_mdp2_variations(enabled_variations: dict[str, VariationBase], seed: int) -> dict[str, MDP2Variation]:
    """Return the MDP2 versions of the enabled run-time variations, by key.

    Args:
        enabled_variations: The enabled variations, by key. Build-time variations have no MDP2 version.
        seed: The environment's seed. Each variation's draws are seeded by it and the variation's key.
    """
    from isaaclab_arena.mdp2.variations import variation_seed

    mdp2_variations = {}
    for key, variation in enabled_variations.items():
        if isinstance(variation, RunTimeVariationBase):
            mdp2_variations[key] = variation.get_mdp2_variation(seed=variation_seed(seed, key))
    return mdp2_variations


def _assert_cameras_can_be_captured(scene_cfg: Any, camera_renderer: CameraRenderer) -> None:
    """Assert that the cameras of the scene, if any, render with a renderer that MDP2 can capture."""
    from isaaclab.sensors import CameraCfg

    cameras = [field.name for field in fields(scene_cfg) if isinstance(getattr(scene_cfg, field.name), CameraCfg)]
    assert not cameras or camera_renderer is CameraRenderer.NEWTON_WARP, (
        "MDP2 captures each step, physics included, in CUDA graphs, but the Isaac RTX renderer of the cameras"
        f" {cameras} synchronizes the GPU stream on every physics step to update its transforms. Select"
        " camera_renderer 'newton_warp'."
    )
