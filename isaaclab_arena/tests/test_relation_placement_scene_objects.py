# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Relation placement of MDP2 scene objects given with their relations, as
``RelationPlacement.solve({table: [IsAnchor()], cube: [On(table)]}, ...)``."""

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_placeable_objects_from_scene_objects(simulation_app) -> bool:
    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab_experimental import mdp2

    from isaaclab_arena_relations.mdp2.placement import _seed_scene_object_spawn_poses, placeable_objects
    from isaaclab_arena_relations.placeable_scene_object import PlaceableSceneObject
    from isaaclab_arena_relations.relations import IsAnchor, On
    from isaaclab_arena_relations.utils.pose import Pose

    class _SceneObject(mdp2.SceneObject):
        """A scene object with an asset config, as Isaac Lab's ``mdp2.Object``."""

        def __init__(self, name, asset_cfg):
            self.name = name
            self.asset_cfg = asset_cfg

        def get_asset_cfg(self):
            return self.asset_cfg

    table_cfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(size=(0.9, 1.3, 1.0)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.5, 0.0, -0.5), rot=(0.0, 0.0, 1.0, 0.0)),
    )
    cube_cfg = RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Cube", spawn=sim_utils.CuboidCfg(size=(0.05,) * 3))
    table, cube = _SceneObject("table", table_cfg), _SceneObject("cube", cube_cfg)
    on_table = On(table)
    mug = PlaceableSceneObject("mug", cube_cfg.replace(prim_path="{ENV_REGEX_NS}/Mug"))

    placeable_table, placeable_cube, placeable_mug = placeable_objects(
        {table: [IsAnchor()], cube: [on_table], mug: [On(table)]}
    )
    assert [placeable_table.name, placeable_cube.name, placeable_mug.name] == ["table", "cube", "mug"]
    # The anchor stays at the pose of its config.
    assert placeable_table.is_anchor
    assert placeable_table.get_initial_pose() == Pose(position_xyz=(0.5, 0.0, -0.5), rotation_xyzw=(0.0, 0.0, 1.0, 0.0))
    # Relations refer to the placeable objects, and the given ones do not change.
    assert placeable_cube.get_relations()[0].parent is placeable_table
    assert on_table.parent is table
    assert placeable_mug.get_relations()[0].parent is placeable_table
    assert placeable_mug is mug, "A given placeable asset is used itself"

    # Seeding sets the spawn pose of the scene objects that placement moves.
    placeable_cube.set_initial_pose(Pose(position_xyz=(0.4, 0.1, 0.035)), create_reset_event=False)
    _seed_scene_object_spawn_poses([table, cube], [placeable_table, placeable_cube], [placeable_cube])
    assert tuple(cube.asset_cfg.init_state.pos) == (0.4, 0.1, 0.035)
    assert table.asset_cfg is table_cfg, "An object that placement does not move keeps its config"
    return True


def test_placeable_objects_from_scene_objects():
    result = run_function_with_persistent_simulation_app(_test_placeable_objects_from_scene_objects)
    assert result, "Test failed"
