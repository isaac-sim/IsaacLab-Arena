# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build Isaac Lab MDP2 environment configs from Arena environments."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from isaaclab_arena.utils.configclass import combine_configclass_instances
from isaaclab_arena.utils.physics_backend import PhysicsBackend
from isaaclab_arena.variations.variation_base import get_enabled_variations_by_key

if TYPE_CHECKING:
    from isaaclab.sim import SimulationCfg
    from isaaclab_experimental import mdp2
    from isaaclab_experimental.envs import MDP2RLEnvCfg

    from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.relations.runtime.placement_sampler import PlacementSampler


def build_mdp2_env_cfg(builder: ArenaEnvBuilder) -> MDP2RLEnvCfg:
    """Build the Isaac Lab MDP2 environment config of the builder's Arena environment.

    The scene comes from the scene, embodiment, and task. The MDP is assembled from parts: the embodiment's MDP2
    actions, observations, and events form one part of the task, the task's partial MDP2 task config,
    ``get_mdp2_task_cfg()``, another, and ``mdp2.compose`` merges the parts entry by entry. Only the task returns a task
    config: relation placement returns a reset event, which places each reset world's assets with Arena's placement
    sampler, and becomes a part here.

    The cameras keep the size and renderer that the environment and the builder's ``cfg.cameras.renderer`` select, and
    the Newton Warp cameras convert the lights' intensities to radiance, since Arena sets them for Isaac RTX.

    Args:
        builder: The builder whose Arena environment and options to build.

    Returns:
        The environment config, for ``MDP2RLEnv``, after the environment's ``env_cfg_callback`` tunes it.
    """
    from isaaclab_experimental.envs import MDP2RLEnvCfg

    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import ARENA_DECIMATION
    from isaaclab_arena.utils.isaaclab_utils.newton_warp_renderer import configure_arena_newton_warp_renderer

    _assert_mdp2_buildable(builder)
    embodiment, task = builder.arena_env.embodiment, builder.arena_env.task
    placement_sampler = builder._prepare_relation_placement(None)
    embodiment.configure_physics_backend(PhysicsBackend.NEWTON)
    # Fit the cameras and select their renderer before embodiment.get_scene_cfg() reads them.
    builder._apply_camera_resolution_mode()
    builder._apply_camera_renderer()
    task.configure_for_embodiment(embodiment)
    scene_cfg = build_mdp2_scene_cfg(builder)
    _assert_scene_resets_supported(builder)
    task_cfg = build_mdp2_task_cfg(builder, placement_sampler)
    env_cfg = MDP2RLEnvCfg(
        sim=build_mdp2_sim_cfg(),
        scene=scene_cfg,
        task=task_cfg,
        decimation=ARENA_DECIMATION,
        seed=builder.cfg.seed,
    )
    arena_env = builder.arena_env
    if arena_env.env_cfg_callback is not None:
        env_cfg = arena_env.env_cfg_callback(env_cfg)
    _assert_cameras_can_be_captured(env_cfg.scene)
    # Arena's lights are set for Isaac RTX; light every Newton Warp camera with them converted to radiance, including
    # the cameras that the environment callback adds.
    configure_arena_newton_warp_renderer(env_cfg.scene)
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
    """Build the scene config of the builder's Arena environment.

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
    return scene_cfg


def build_mdp2_task_cfg(builder: ArenaEnvBuilder, placement_sampler: PlacementSampler | None) -> mdp2.TaskCfg:
    """Build the MDP2 task config of the builder's Arena environment from its parts, merged by ``mdp2.compose``.

    The parts are the embodiment's, the task's, and relation placement's, in this order. The embodiment and the task
    must be configured for the build first, as for the scene config.

    Args:
        builder: The builder whose Arena environment and options to build.
        placement_sampler: The live placement sampler, or None when no relations place objects.
    """
    from isaaclab_experimental import mdp2

    embodiment, task = builder.arena_env.embodiment, builder.arena_env.task
    # The task gathers the embodiment's actions, observations, and events into one part, before its own.
    embodiment_part = build_embodiment_task_cfg(embodiment)
    task_part = task.get_mdp2_task_cfg()
    # Without the task's terminations and time limit, episodes would never end.
    assert task_part is not None, f"The task '{type(task).__name__}' has no MDP2 version"
    parts = [embodiment_part, task_part]
    if placement_sampler is not None:
        # Last, so that it places the assets after the reset events that set their defaults.
        parts.append(build_placement_task_cfg(placement_sampler))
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


def build_placement_task_cfg(placement_sampler: PlacementSampler) -> mdp2.TaskCfg:
    """Build the partial MDP2 task config of relation placement: a reset event that places each reset world's assets.

    Args:
        placement_sampler: The live placement sampler, which gives each reset world its next solved layout.
    """
    from isaaclab_experimental import mdp2

    from isaaclab_arena.mdp2.placement import LAYOUT_EVENT_NAME, make_layout_event

    return mdp2.TaskCfg(events={LAYOUT_EVENT_NAME: make_layout_event(placement_sampler)})


def _assert_mdp2_buildable(builder: ArenaEnvBuilder) -> None:
    """Assert that the builder's Arena environment can be built as an MDP2 environment, before anything is built."""
    # TODO(xyao, 2026-12-14): Enable OvPhysX, which Isaac Lab's MDP2 also runs on.
    assert builder.resolved_physics_backend is PhysicsBackend.NEWTON, "Arena builds MDP2 environments on Newton only"
    arena_env = builder.arena_env
    assert (
        arena_env.embodiment is not None and arena_env.task is not None
    ), "An MDP2 environment needs an embodiment and a task"
    # MDP2 builds do not apply these yet. Reject them rather than build an environment without them.
    # TODO(xyao, 2026-12-14): Remove once MDP2 builds apply variation overrides.
    assert not builder.hydra_overrides, "MDP2 builds do not apply variation overrides yet"
    # TODO(xyao, 2026-12-14): Remove once MDP2 builds run variations.
    assert not get_enabled_variations_by_key(builder.get_all_variations()), "MDP2 builds do not run variations yet"
    # TODO(xyao, 2026-12-14): Remove once MDP2 builds replay recorded variation samples.
    assert builder.cfg.recorded_variation_samples_path is None, "MDP2 builds do not replay recorded variations yet"
    # TODO(xyao, 2026-12-14): Remove once MDP2 builds apply env_cfg_override.
    assert not builder.cfg.env_cfg_override, "MDP2 builds do not apply env_cfg_override yet"


def _assert_scene_resets_supported(builder: ArenaEnvBuilder) -> None:
    """Assert that the scene has no reset events that MDP2 builds drop, once relation placement and the scene config
    have set them up.

    MDP2 builds keep the pose resets of relation anchors, which relation placement never moves, such as gear
    insertion's table; anchors that the robot moves stay moved.
    """
    from isaaclab_arena.relations.placement_asset import PlaceableAsset

    scene = builder.arena_env.scene
    dropped = []
    for asset in scene.assets.values():
        keeps_pose = isinstance(asset, PlaceableAsset) and asset.is_anchor
        for event_name, _ in asset.get_event_cfgs():
            if not (keeps_pose and event_name == asset.name):
                dropped.append(event_name)
    # TODO(xyao, 2026-12-14): Remove once MDP2 builds run the scene's reset events.
    assert not dropped, f"MDP2 builds do not run the scene's reset events {dropped} yet"
    # TODO(xyao, 2026-12-14): Remove once MDP2 builds reset the physics of backgrounds.
    assert not scene.get_background_physics_paths(), "MDP2 builds do not reset the physics of backgrounds yet"


def _assert_cameras_can_be_captured(scene_cfg: Any) -> None:
    """Assert that every camera of the scene, including those that the environment callback adds, renders with Newton
    Warp, which MDP2 can capture."""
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
