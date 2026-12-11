# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Newton physics configuration for the gear insertion environment."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.assets import ArticulationCfg
    from isaaclab_experimental.envs import MDP2RLEnvCfg

    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import IsaacLabArenaManagerBasedRLEnvCfg


def gear_insertion_newton_env_cfg_callback(
    env_cfg: IsaacLabArenaManagerBasedRLEnvCfg,
) -> IsaacLabArenaManagerBasedRLEnvCfg:
    """Configure Newton contact dynamics, control rate, and robot friction for gear insertion."""
    _configure_gear_insertion_newton(env_cfg, env_cfg.scene.robot)
    env_cfg.events.randomize_franka_joint_state = None
    return env_cfg


def configure_gear_insertion_mdp2_env_cfg(env_cfg: MDP2RLEnvCfg) -> MDP2RLEnvCfg:
    """Configure Newton contact dynamics, control rate, and robot friction for MDP2 gear insertion."""
    # The MDP2 build's robot is a scene entity of its task config, which the embodiment brings.
    _configure_gear_insertion_newton(env_cfg, env_cfg.task.scene["robot"])
    return env_cfg


def _configure_gear_insertion_newton(
    env_cfg: IsaacLabArenaManagerBasedRLEnvCfg | MDP2RLEnvCfg, robot_cfg: ArticulationCfg
) -> None:
    """Set the simulation, control rate, scene, and robot settings that both builds of gear insertion share."""
    from isaaclab_newton.physics import NewtonCfg

    assert isinstance(env_cfg.sim.physics, NewtonCfg), "gear_insertion requires the Newton physics backend"

    # Keep contact integration at 960 Hz without running Python managers at that rate.
    env_cfg.sim.dt = 1.0 / 60.0
    env_cfg.decimation = 2
    env_cfg.sim.render_interval = 2
    env_cfg.sim.physics.num_substeps = 16
    env_cfg.sim.physics.default_shape_cfg.gap = 0.0
    # The gear and base use convex pieces, including an open bore. MuJoCo-Warp
    # recomputes their contact manifolds at each solver substep.
    env_cfg.sim.physics.solver_cfg.use_mujoco_contacts = True
    env_cfg.sim.physics.solver_cfg.enable_multiccd = False
    env_cfg.sim.physics.solver_cfg.impratio = 1.0
    env_cfg.sim.physics.solver_cfg.iterations = 50
    env_cfg.sim.physics.solver_cfg.ls_iterations = 50
    env_cfg.sim.physics.solver_cfg.ccd_iterations = 35
    env_cfg.sim.physics.solver_cfg.njmax = 2048
    env_cfg.sim.physics.solver_cfg.nconmax = 512
    env_cfg.sim.physics.collision_cfg = None
    env_cfg.scene.env_spacing = 1.5
    # The five passive Robotiq joints share the effort of a single motor. At
    # 1 Nm the pads lose the gear hub during the lift on MuJoCo Warp 4.1.
    robot_cfg.actuators["gripper"].joint_effort_limit = 2.5
    robot_cfg.spawn.physics_material.static_friction = 0.8
    robot_cfg.spawn.physics_material.dynamic_friction = 0.8
    robot_cfg.spawn.physics_material.torsional_friction = 0.005
