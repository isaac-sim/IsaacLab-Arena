# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build Isaac Lab MDP2 environment configs from Arena environments."""

from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING, Any

from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
from isaaclab_arena.utils.camera_renderer import CameraRenderer
from isaaclab_arena.utils.configclass import combine_configclass_instances
from isaaclab_arena.utils.physics_backend import PhysicsBackend

if TYPE_CHECKING:
    from isaaclab_experimental.envs import MDP2RLEnvCfg


class ArenaMDP2EnvBuilder(ArenaEnvBuilder):
    """Build an Isaac Lab MDP2 environment config from an Arena environment.

    The scene comes from the scene, embodiment, and task as for a manager-based config. The MDP is assembled here: the
    embodiment's MDP2 actions, observations, and events form one part of the task, the task's partial MDP2 task config,
    ``get_mdp2_task_cfg()``, another, and ``mdp2.compose`` merges the parts entry by entry. Only the task returns a
    task config: relation placement returns a reset event, which draws solved layouts from a pool on the GPU, and
    becomes a part here.
    """

    def build_mdp2_env_cfg(self, layout_pool_size: int = 256) -> MDP2RLEnvCfg:
        """Build the MDP2 environment config of the Arena environment.

        The cameras keep the size and renderer that the environment and ``cfg.camera_renderer`` select, and the
        Newton Warp cameras convert the lights' intensities to radiance, as for a manager-based config.

        Args:
            layout_pool_size: Number of relation-solved layouts that reset worlds draw from.

        Returns:
            The environment config, for ``MDP2RLEnv``, after the environment's ``env_cfg_callback`` tunes it.
        """
        import isaaclab.sim as sim_utils
        from isaaclab_experimental import mdp2
        from isaaclab_experimental.envs import MDP2RLEnvCfg, ResetStep

        from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import ArenaPhysicsCfg
        from isaaclab_arena.mdp2.placement import LAYOUT_EVENT_NAME, make_layout_event
        from isaaclab_arena.utils.isaaclab_utils.newton_warp_renderer import (
            render_newton_warp_cameras_with_arena_lighting,
        )

        assert self.resolved_physics_backend is PhysicsBackend.NEWTON, "MDP2 environments run on Newton"
        arena_env = self.arena_env
        embodiment, task = arena_env.embodiment, arena_env.task
        assert embodiment is not None and task is not None, "An MDP2 environment needs an embodiment and a task"

        placement_sampler = self._prepare_relation_placement(None)
        embodiment.configure_physics_backend(PhysicsBackend.NEWTON)
        # Fit the cameras and select their renderer before embodiment.get_scene_cfg() reads them.
        self._apply_camera_resolution_mode()
        self._apply_camera_renderer()
        task.configure_for_embodiment(embodiment)
        scene_cfg = combine_configclass_instances(
            "SceneCfg",
            self.interactive_scene_cfg,
            arena_env.scene.get_scene_cfg(),
            embodiment.get_scene_cfg(),
            task.get_scene_cfg(),
        )
        _assert_cameras_can_be_captured(scene_cfg, self.cfg.camera_renderer)

        actions = embodiment.get_mdp2_actions()
        assert actions is not None, f"The embodiment '{embodiment.name}' has no MDP2 version"
        # The task gathers the embodiment's actions, observations, and events into one part, before its own.
        embodiment_part = mdp2.TaskCfg(
            actions=actions, observations=embodiment.get_mdp2_observations(), events=embodiment.get_mdp2_events()
        )
        parts = [part for part in (embodiment_part, task.get_mdp2_task_cfg()) if part is not None]
        if placement_sampler is not None:
            # Last, so that it places the assets after the reset events that set their defaults.
            layout_event = make_layout_event(placement_sampler, layout_pool_size)
            parts.append(mdp2.TaskCfg(events={LAYOUT_EVENT_NAME: layout_event}))

        env_cfg = MDP2RLEnvCfg(
            sim=sim_utils.SimulationCfg(dt=1 / 120, render_interval=8, physics=ArenaPhysicsCfg().newton),
            scene=scene_cfg,
            task=mdp2.compose(*parts),
            decimation=8,
            seed=self.cfg.seed,
            # Render again after resets, so that the first images of an episode show its new layout.
            reset_step=[ResetStep.EVENTS, ResetStep.COMMIT, ResetStep.RENDER, ResetStep.OBSERVE],
        )
        if arena_env.env_cfg_callback is not None:
            env_cfg = arena_env.env_cfg_callback(env_cfg)
        # As for a manager-based config: Arena's lights are set for Isaac RTX, so every Newton Warp camera, including
        # the cameras that the environment callback adds, renders with them converted to radiance.
        render_newton_warp_cameras_with_arena_lighting(env_cfg.scene)
        return env_cfg


def _assert_cameras_can_be_captured(scene_cfg: Any, camera_renderer: CameraRenderer) -> None:
    """Assert that the cameras of the scene, if any, render with a renderer that MDP2 can capture."""
    from isaaclab.sensors import CameraCfg

    cameras = [field.name for field in fields(scene_cfg) if isinstance(getattr(scene_cfg, field.name), CameraCfg)]
    assert not cameras or camera_renderer is CameraRenderer.NEWTON_WARP, (
        "MDP2 captures each step, physics included, in CUDA graphs, but the Isaac RTX renderer of the cameras"
        f" {cameras} synchronizes the GPU stream on every physics step to update its transforms. Select"
        " camera_renderer 'newton_warp'."
    )
