# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mimic_env_cfg import MimicEnvCfg
from isaaclab.managers import RecorderManagerBaseCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass

from isaaclab_arena.environments.control_rate import ARENA_DECIMATION, ARENA_SIM_DT

# Keep existing imports working for environments authored against the manager-based config.
from isaaclab_arena.environments.simulation import (  # noqa: F401
    ArenaPhysicsCfg,
    NewtonArenaMJWarpSolver,
    apply_arena_global_settings,
)
from isaaclab_arena.progress_tracking.task_progress_cfg import TaskProgressCfg


@configclass
class IsaacLabArenaManagerBasedRLEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for an IsaacLab Arena environment."""

    # NOTE(alexmillane, 2025-07-29): The following definitions are taken from the base class.
    # scene: InteractiveSceneCfg
    # observations: object
    # actions: object
    # events: object
    # terminations: object
    # recorders: object

    # Kill the unused managers
    commands = None
    rewards = None
    curriculum = None

    episode_recorders: object | None = None

    demo_recorder_config: RecorderManagerBaseCfg | None = None
    """Recorder configuration used by demonstration collection scripts."""

    task_progress: TaskProgressCfg | None = None
    """Task progress settings, independent of the termination and trajectory recorder configs."""

    # Task language description
    task_description: str | None = None

    sim: SimulationCfg = SimulationCfg(
        dt=ARENA_SIM_DT,
        render_interval=2,
    )
    decimation: int = ARENA_DECIMATION
    wait_for_textures: bool = False
    num_rerenders_on_reset: int = 1
    """Render reset states before camera observations are consumed."""


def set_control_rate_50hz(env_cfg: IsaacLabArenaManagerBasedRLEnvCfg) -> IsaacLabArenaManagerBasedRLEnvCfg:
    """Set 50 Hz control (sim dt 1/200, decimation 4), Arena's pre-15 Hz default rate.

    Args:
        env_cfg: The environment configuration to modify in place.

    Returns:
        The same configuration, so this can be used directly as an ``env_cfg_callback``.
    """
    env_cfg.sim.dt = 1 / 200
    env_cfg.decimation = 4
    return env_cfg


@configclass
class IsaacArenaManagerBasedMimicEnvCfg(IsaacLabArenaManagerBasedRLEnvCfg, MimicEnvCfg):
    """Configuration for an IsaacLab Arena environment."""

    # NOTE(alexmillane, 2025-09-10): The following members are defined in the MimicEnvCfg class.
    # Restated here for clarity.
    # datagen_config: DataGenConfig = DataGenConfig()
    # subtask_configs: dict[str, list[SubTaskConfig]] = {}
    # task_constraint_configs: list[SubTaskConstraintConfig] = []

    # Data generation keeps the longer historical default so demos are not truncated; the task's
    # (shorter) episode length is only applied to non-mimic RL/eval envs by the env builder.
    episode_length_s: float = 50.0
