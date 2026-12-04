# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab_physx.physics import PhysxCfg

_NEEDED_SIZE_TO_CAPACITY_FIELD = {
    "gpu_mem_found_lost_pairs": "gpu_found_lost_pairs_capacity",
    "gpu_mem_found_lost_aggregate_pairs": "gpu_found_lost_aggregate_pairs_capacity",
    "gpu_mem_total_aggregate_pairs": "gpu_total_aggregate_pairs_capacity",
    "gpu_mem_rigid_contact_count": "gpu_max_rigid_contact_count",
    "gpu_mem_rigid_patch_count": "gpu_max_rigid_patch_count",
    "gpu_mem_collision_stack_size": "gpu_collision_stack_size",
    "gpu_mem_particle_contacts": "gpu_max_particle_contacts",
}
"""PhysX scene statistics holding the size each GPU buffer needed, mapped to the PhysxCfg field setting its capacity.

The heap and temp buffer are left out because PhysX grows them when needed.
"""


# TODO(cvolk, 2026-12-04): Move this check into Isaac Lab's PhysxManager for its next release, as a post-step
# status check like NewtonManager._check_solver_status, and remove it here once Arena uses that release. Also
# check the deformable contact buffers there, which this check leaves out.
class PhysxBufferMonitor:
    """Abort on PhysX GPU buffer overflow, which PhysX only logs while the simulation goes on missing contacts."""

    def __init__(self, physx_cfg: PhysxCfg, physics_prim_path: str):
        """Monitor the GPU buffers of the PhysX scene in the current stage.

        Args:
            physx_cfg: PhysX configuration holding the GPU buffer capacities.
            physics_prim_path: Path of the PhysX scene prim.
        """
        # Kit modules are only importable after the SimulationApp has started.
        import omni.physx
        from isaaclab.sim.utils.stage import get_current_stage_id
        from omni.physx.bindings._physx import PhysicsSceneStats
        from pxr import PhysicsSchemaTools, Sdf

        self._physx_cfg = physx_cfg
        self._statistics_interface = omni.physx.get_physx_statistics_interface()
        self._scene_statistics = PhysicsSceneStats()
        self._stage_id = get_current_stage_id()
        self._physics_scene_path = PhysicsSchemaTools.sdfPathToInt(Sdf.Path(physics_prim_path))

    def check(self) -> None:
        """Abort if any GPU buffer of the scene needed more than its configured capacity.

        The found/lost pair statistic is the largest count needed over the scene's lifetime, so an
        overflow during setup or an earlier step is still reported.
        """
        read = self._statistics_interface.get_physx_scene_statistics(
            self._stage_id, self._physics_scene_path, self._scene_statistics
        )
        assert read, "Could not read the PhysX scene statistics needed to check GPU buffer usage."
        failures = []
        for statistic_name, capacity_field in _NEEDED_SIZE_TO_CAPACITY_FIELD.items():
            needed_size = getattr(self._scene_statistics, statistic_name)
            capacity = getattr(self._physx_cfg, capacity_field)
            if needed_size > capacity:
                failures.append(f"increase sim.physics.{capacity_field} from {capacity} to at least {needed_size}")
        assert not failures, (
            "PhysX GPU buffer overflow; PhysX missed contacts and simulation results are invalid: "
            + "; ".join(failures)
            + "."
        )
