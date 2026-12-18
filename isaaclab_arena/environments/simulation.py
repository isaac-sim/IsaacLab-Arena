# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared physics presets, solver checks and renderer settings for both Arena build paths.

Keeping these settings independent of the environment class lets an MDP2 build use
the same Newton solver and overflow checks as a manager-based build.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.utils.configclass import configclass

# Import from the package root so this resolves whether MJWarpSolverCfg lives in
# newton_manager_cfg (older isaaclab_newton) or mjwarp_manager_cfg (Isaac Lab Beta 2).
from isaaclab_newton.physics import MJWarpSolver, MJWarpSolverCfg, NewtonCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.renderers import IsaacRtxRendererGlobalSettingsCfg
from isaaclab_tasks.utils import PresetCfg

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
        count. Constraint usage and solver flags are recorded after stepping. Both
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

    ``default`` / ``physx`` use the stock PhysX backend.
    ``newton`` uses MuJoCo-Warp via Newton with solver parameters tuned
    for dexterous manipulation, with larger contact and constraint buffers.
    """

    physx = PhysxCfg()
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


def apply_arena_global_settings() -> None:
    """Apply Arena's process-global RTX settings before environment construction."""
    # The utility imports Kit modules that are unavailable until SimulationApp launches.
    from isaaclab_physx.renderers.isaac_rtx_renderer_utils import apply_isaac_rtx_global_settings

    apply_isaac_rtx_global_settings(
        IsaacRtxRendererGlobalSettingsCfg(
            # Disable RTX's built-in scene ambient so USD light prims fully control illumination.
            ambient_light_intensity=0.0,
        )
    )
