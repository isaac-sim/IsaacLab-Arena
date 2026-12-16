# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mimic_env_cfg import MimicEnvCfg
from isaaclab.managers import RecorderManagerBaseCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass

# Import from the package root so this resolves whether MJWarpSolverCfg lives in
# newton_manager_cfg (older isaaclab_newton) or mjwarp_manager_cfg (Isaac Lab Beta 2).
from isaaclab_newton.physics import MJWarpSolver, MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_tasks.utils import PresetCfg

from isaaclab_arena.environments.control_rate import ARENA_DECIMATION, ARENA_SIM_DT
from isaaclab_arena.progress_tracking.task_progress_cfg import TaskProgressCfg
from isaaclab_arena.utils.newton_buffer_monitor import NewtonBufferMonitor

if TYPE_CHECKING:
    import warp as wp
    from newton import Contacts, Control, Model, State
    from newton.solvers import SolverMuJoCo


# TODO(xyao, 2026-12-12): Replace NewtonArenaMJWarpSolver and NewtonBufferMonitor with
# MJWarpOverflowMonitorCfg(action="raise", interval=1) once https://github.com/isaac-sim/IsaacLab/pull/9532 reaches
# Arena's pinned Isaac Lab release.
class NewtonArenaMJWarpSolver(MJWarpSolver):
    """Customize Isaac Lab's MuJoCo-Warp solver adapter for Arena.

    The adapter delegates solver construction and stepping to Isaac Lab, adding checks that abort
    on buffer exhaustion and MuJoCo-Warp overflow flags. These failures may
    otherwise silently discard physics data while a run continues.
    Existing solver exceptions propagate normally.
    """

    _buffer_monitor: NewtonBufferMonitor | None = None
    """Buffer usage and failure status retained for the current solver's lifetime."""

    def build(self, model: Model, mode: wp.DeterministicMode, env_template: str | None) -> SolverMuJoCo:
        """Construct the solver through Isaac Lab and monitor its allocated buffers.

        Args:
            model: Finalized Newton model used to construct the solver.
            mode: Warp determinism mode the solver must honor.
            env_template: Prim path template of the environments, if any.

        Returns:
            The constructed MuJoCo-Warp solver.
        """
        solver = super().build(model, mode, env_template)
        data = solver.mjw_data
        assert data is not None, "Newton MuJoCo-Warp solver data is not initialized"
        self._buffer_monitor = NewtonBufferMonitor(data)
        return solver

    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control,
        contacts: Contacts | None,
        dt: float,
        *,
        observables=None,
    ) -> None:
        """Advance one solver substep while retaining buffer usage and overflow flags.

        Raw Newton contacts are recorded before transfer can silently clamp their
        count; constraint usage and solver flags are recorded after stepping. Both
        recordings run on the device and participate in CUDA graph capture.
        """
        assert self._buffer_monitor is not None, "Newton buffer monitor is not initialized"
        if self.uses_collision_pipeline():
            assert contacts is not None, "Newton collision contacts are not initialized"
            self._buffer_monitor.record_newton_contacts(contacts)
        super().step(state_in, state_out, control, contacts, dt, observables=observables)
        self._buffer_monitor.record_solver_status()

    def check_step(self, debug: bool) -> None:
        """Abort on recorded buffer failures after each physics step. Isaac Lab calls this outside CUDA graph capture.

        The monitor synchronizes a small status array to the host and asserts with capacity
        guidance if any monitored substep overflowed.
        """
        super().check_step(debug)
        assert self._buffer_monitor is not None, "Newton buffer monitor is not initialized"
        # A coupled solver entry is stepped by Newton directly, so step() above never records it. Record the final
        # substep here. For a coupled entry this covers only that substep's constraint rows and MuJoCo-Warp flags:
        # Newton clamps nacon to naconmax, so contact overflow is not detected there.
        self._buffer_monitor.record_solver_status()
        self._buffer_monitor.check()


@configclass
class ArenaPhysicsCfg(PresetCfg):
    """Physics backend presets available to all Arena environments.

    ``default`` / ``physx`` use standalone OVPhysX.
    ``newton`` uses MuJoCo-Warp via Newton with solver parameters tuned
    for dexterous manipulation, with larger contact and constraint buffers.
    """

    # TODO(qianl, 2026-12-15): After MDP2 migration, verify DROID stages arm and gripper targets in Lab's buffers
    # until write_data_to_sim(). With Kit -> OVPhysX/OVRTX (#1905) raised action application from 3.33 to 7.84 ms/control
    # step on bowl-in-bin and 3.29 to 7.01 ms on open microwave.
    # Bypassing 16 immediate OVPhysX target writes saved ~4 ms/step on both tasks while retaining final submission.
    # TODO(qianl, 2026-12-15): After MDP2 migration, follow up in Lab on reading RIGID_BODY_ACCELERATION on demand.
    # Bowl-in-bin scene updates rose from 6.66 to 18.84 ms/control step in the same comparison. Finite differencing
    # required 40 velocity reads (5 objects x 8 substeps). Bypassing it saved 7.44 ms/step. Check acceleration
    # against Kit at contacts and immediately after reset before switching to the native binding.
    physx = OvPhysxCfg()
    ovphysx = physx
    newton = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            class_type=NewtonArenaMJWarpSolver,
            solver="newton",
            integrator="implicitfast",
            njmax=8192,
            nconmax=8192,
            impratio=10.0,
            cone="elliptic",
            iterations=100,
            ls_iterations=30,
            use_mujoco_contacts=False,
            ccd_iterations=15000,
        ),
        num_substeps=2,
        debug_mode=False,
    )
    default = physx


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
        physics=ArenaPhysicsCfg().physx,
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
