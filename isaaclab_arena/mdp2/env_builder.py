# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build Isaac Lab MDP2 environment configs from Arena environments."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from isaaclab_arena.environments.control_rate import ARENA_DECIMATION, ARENA_SIM_DT
from isaaclab_arena.utils.physics_backend import PhysicsBackend
from isaaclab_arena.variations.variation_base import RunTimeVariationBase, VariationBase, get_enabled_variations_by_key

if TYPE_CHECKING:
    from isaaclab.sim import SimulationCfg
    from isaaclab_experimental import mdp2
    from isaaclab_experimental.envs import MDP2RLEnvCfg

    from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.relations.runtime.placement_sampler import PlacementSampler
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.tasks.task_base import TaskBase
    from isaaclab_arena.variations.mdp2_variation import MDP2Variation


def build_mdp2_env_cfg(
    scene: Scene,
    embodiment: EmbodimentBase,
    task: TaskBase,
    scene_cfg: Any,
    placement_sampler: PlacementSampler | None,
    enabled_variations: dict[str, VariationBase],
    seed: int | None,
    env_cfg_callback: Callable[[MDP2RLEnvCfg], MDP2RLEnvCfg] | None = None,
) -> MDP2RLEnvCfg:
    """Build the MDP2 environment config from the configured embodiment, task, and merged scene config.

    Args:
        scene: The Arena scene, after its build-time variations.
        embodiment: The embodiment, configured for the build.
        task: The task, configured for the embodiment.
        scene_cfg: The merged scene config of the scene, embodiment, and task.
        placement_sampler: The live placement sampler, or None when no relations place objects.
        enabled_variations: The enabled variations, by key.
        seed: The environment seed.
        env_cfg_callback: The environment's callback that tunes the config, or None.

    Returns:
        The environment config for ``MDP2RLEnv``, after ``env_cfg_callback`` tunes it.
    """
    from isaaclab_experimental.envs import MDP2RLEnvCfg
    from isaaclab_newton.physics import NewtonCfg

    from isaaclab_arena.utils.isaaclab_utils.newton_warp_renderer import configure_arena_newton_warp_renderer

    _assert_scene_resets_supported(scene)
    env_cfg = MDP2RLEnvCfg(
        sim=build_mdp2_sim_cfg(),
        scene=scene_cfg,
        task=build_mdp2_task_cfg(embodiment, task, placement_sampler, enabled_variations, seed),
        decimation=ARENA_DECIMATION,
        seed=seed,
    )
    if env_cfg_callback is not None:
        env_cfg = env_cfg_callback(env_cfg)
        assert isinstance(env_cfg.sim.physics, NewtonCfg), "Environment callback changed the physics away from Newton."
    _assert_cameras_can_be_captured(env_cfg.scene)
    # Arena's lights are set for Isaac RTX; light every Newton Warp camera with them converted to radiance.
    configure_arena_newton_warp_renderer(env_cfg.scene)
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
    enabled_variations: dict[str, VariationBase],
    seed: int | None,
) -> mdp2.TaskCfg:
    """Build the MDP2 task config by merging the parts of the embodiment, task, relation placement, and variations.

    Args:
        embodiment: The embodiment, configured for the build.
        task: The task, configured for the embodiment.
        placement_sampler: The live placement sampler, or None when no relations place objects.
        enabled_variations: The enabled variations, by key.
        seed: The environment seed, which seeds the variations' draws.
    """
    from isaaclab_experimental import mdp2

    embodiment_part = build_embodiment_task_cfg(embodiment)
    task_part = task.get_mdp2_task_cfg()
    # Without the task's terminations and time limit, episodes would never end.
    assert task_part is not None, f"The task '{type(task).__name__}' has no MDP2 version"
    parts = [embodiment_part, task_part]
    if placement_sampler is not None:
        # After the reset events that set the defaults of the assets.
        parts.append(build_placement_task_cfg(placement_sampler))
    # Variations reset after placement, since a variation can move an object that placement placed.
    for mdp2_variation in _get_mdp2_variations(enabled_variations, seed).values():
        parts.append(build_variation_task_cfg(mdp2_variation))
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


def build_placement_task_cfg(placement_sampler: PlacementSampler) -> mdp2.TaskCfg:
    """Build the partial MDP2 task config of relation placement: a reset event that places each reset world's assets.

    Args:
        placement_sampler: The live placement sampler, which gives each reset world its next solved layout.
    """
    from isaaclab_experimental import mdp2

    from isaaclab_arena.mdp2.placement import LAYOUT_EVENT_NAME, make_layout_event

    return mdp2.TaskCfg(events={LAYOUT_EVENT_NAME: make_layout_event(placement_sampler)})


def build_variation_task_cfg(mdp2_variation: MDP2Variation) -> mdp2.TaskCfg:
    """Build the partial MDP2 task config of a run-time variation: its reset event and its recorded quantities."""
    from isaaclab_experimental import mdp2

    return mdp2.TaskCfg(events={mdp2_variation.event_name: mdp2_variation.event}, quantities=mdp2_variation.quantities)


def get_enabled_mdp2_variations(builder: ArenaEnvBuilder) -> dict[str, VariationBase]:
    """Return the builder's enabled variations by key, with its Hydra overrides, and assert that each runs in MDP2."""
    enabled_variations = get_enabled_variations_by_key(builder.get_variations_with_overrides())
    # Before anything is built: a variation that MDP2 cannot run or show says so, rather than drawing values that
    # do not take effect.
    for variation in enabled_variations.values():
        variation.assert_supported_in_mdp2()
    return enabled_variations


def assert_mdp2_buildable(builder: ArenaEnvBuilder) -> None:
    """Assert that the builder's Arena environment and options can be built as an MDP2 environment."""
    # TODO(xyao, 2026-12-14): Enable OvPhysX, which Isaac Lab's MDP2 also runs on.
    assert builder.resolved_physics_backend is PhysicsBackend.NEWTON, "Arena builds MDP2 environments on Newton only"
    arena_env = builder.arena_env
    assert (
        arena_env.embodiment is not None and arena_env.task is not None
    ), "An MDP2 environment needs an embodiment and a task"
    # MDP2 builds do not apply these yet. Reject them rather than build an environment without them.
    # TODO(xyao, 2026-12-14): Remove once MDP2 builds replay recorded variation samples.
    assert builder.cfg.recorded_variation_samples_path is None, "MDP2 builds do not replay recorded variations yet"
    # TODO(xyao, 2026-12-14): Remove once MDP2 builds apply env_cfg_override.
    assert not builder.cfg.env_cfg_override, "MDP2 builds do not apply env_cfg_override yet"
    # TODO(xyao, 2026-12-14): Remove once MDP2 builds record trajectories and datasets.
    assert not (
        builder.cfg.record_trajectories
        or builder.cfg.recorder_dataset_filename is not None
        or builder.cfg.recorder_dataset_export_dir_path is not None
    ), "MDP2 builds do not record trajectories or datasets yet"
    assert builder.cfg.language_instruction is None, "MDP2 configs have no task description to set"


def _get_mdp2_variations(enabled_variations: dict[str, VariationBase], seed: int | None) -> dict[str, MDP2Variation]:
    """Return the MDP2 versions of the enabled run-time variations, by key.

    Args:
        enabled_variations: The enabled variations, by key. Build-time variations have no MDP2 version.
        seed: The environment's seed. Each variation's draws are seeded by it and the variation's key.
    """
    from isaaclab_arena.variations.mdp2_variation import variation_seed

    mdp2_variations = {}
    for key, variation in enabled_variations.items():
        if isinstance(variation, RunTimeVariationBase):
            mdp2_variations[key] = variation.get_mdp2_variation(seed=variation_seed(seed, key))
    return mdp2_variations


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
