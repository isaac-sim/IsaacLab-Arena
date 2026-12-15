# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""USD schema configs for the OVPhysX backend."""

from isaaclab_ov.sim.schemas import PhysxCollisionCfg, PhysxDeformableBodyPropertiesCfg, PhysxRigidBodyCfg
from isaaclab_ov.sim.spawners.materials import PhysxDeformableBodyMaterialCfg, PhysxSurfaceDeformableBodyMaterialCfg

__all__ = [
    "PhysxCollisionCfg",
    "PhysxDeformableBodyMaterialCfg",
    "PhysxDeformableBodyPropertiesCfg",
    "PhysxRigidBodyCfg",
    "PhysxSurfaceDeformableBodyMaterialCfg",
]
