# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

HEADLESS = True


def _test_object_with_cfg_addons(simulation_app):
    import isaaclab.sim as sim_utils

    from isaaclab_arena.assets.object_library import LibraryObject
    from isaaclab_arena.assets.object_type import ObjectType
    from isaaclab_arena.utils.pose import Pose

    class ConeWithCfgAddons(LibraryObject):
        """
        Cone with cfg addons.
        """

        registry_name = "cone_with_cfg_addons"
        tags = ["object"]
        usd_path = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5/Isaac/Props/Shapes/cone.usd"
        default_prim_path = "{ENV_REGEX_NS}/target_cone_with_cfg_addons"
        object_type = ObjectType.RIGID
        spawn_cfg_addon = {
            "visible": False,  # By default, the object is visible.
            "rigid_props": sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=2.0),
        }
        asset_cfg_addon = {"debug_vis": True}  # By default, the object is not debug visualized.

        def __init__(self, prim_path: str = default_prim_path, initial_pose: Pose | None = None):
            super().__init__(prim_path=prim_path, initial_pose=initial_pose)

    cone = ConeWithCfgAddons()

    # Check that the settings have been applied
    assert cone.object_cfg.spawn.visible is False
    # The object's own rigid_props win over Arena's default depenetration limit.
    assert cone.object_cfg.spawn.rigid_props.max_depenetration_velocity == 2.0
    assert cone.object_cfg.debug_vis is True

    return True


def test_object_with_cfg_addons():
    result = run_function_with_persistent_simulation_app(
        _test_object_with_cfg_addons,
        headless=HEADLESS,
    )
    assert result, "Test failed"


if __name__ == "__main__":
    test_object_with_cfg_addons()
