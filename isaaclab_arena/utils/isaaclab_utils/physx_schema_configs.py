# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""USD authoring configs shared by the Lab 3.1 and current OVPhysX runtimes."""

from importlib.util import find_spec

# Lab 3.1 defines these USD schema configs in isaaclab_isaacsim. Lab main moved
# them to isaaclab_ov. Both sets author the PhysX USD schemas used by OVPhysX.
if find_spec("isaaclab_ov.sim.schemas") is not None:
    from isaaclab_ov.sim.schemas import PhysxCollisionCfg, PhysxDeformableBodyPropertiesCfg, PhysxRigidBodyCfg
    from isaaclab_ov.sim.spawners.materials import PhysxDeformableBodyMaterialCfg, PhysxSurfaceDeformableBodyMaterialCfg
else:
    from isaaclab_isaacsim.sim.schemas import PhysxCollisionCfg, PhysxDeformableBodyPropertiesCfg, PhysxRigidBodyCfg
    from isaaclab_isaacsim.sim.spawners.materials import (
        PhysxDeformableBodyMaterialCfg,
        PhysxSurfaceDeformableBodyMaterialCfg,
    )

__all__ = [
    "PhysxCollisionCfg",
    "PhysxDeformableBodyMaterialCfg",
    "PhysxDeformableBodyPropertiesCfg",
    "PhysxRigidBodyCfg",
    "PhysxSurfaceDeformableBodyMaterialCfg",
]
