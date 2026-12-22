# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check asset poses and velocities across partial MDP2 resets."""

import torch
from types import SimpleNamespace

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_root_pose_reset(simulation_app, kind):
    import isaaclab.sim as sim_utils

    from isaaclab_arena.assets.object import Object
    from isaaclab_arena.assets.object_type import ObjectType
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.utils.pose import Pose, PosePerEnv, PoseRange
    from isaaclab_arena.utils.velocity import Velocity

    origins = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    mask = torch.tensor([False, True])
    poses = torch.full((2, 7), -1.0)
    velocities = torch.full((2, 6), -1.0)
    pose = Pose(position_xyz=(1.0, 2.0, 3.0))
    cube = Object(
        name="cube",
        object_type=ObjectType.RIGID,
        spawner_cfg=sim_utils.CuboidCfg(size=(0.1, 0.1, 0.1), rigid_props=sim_utils.RigidBodyPropertiesCfg()),
    )
    if kind == "range":
        # A zero-width range must set the absolute local pose, even on repeated resets.
        cube.set_initial_pose(PoseRange(position_xyz_min=pose.position_xyz, position_xyz_max=pose.position_xyz))
    elif kind == "per_env":
        cube.set_initial_pose(PosePerEnv([Pose.identity(), pose]))
    else:
        cube.set_initial_pose(pose)

    # A solved layout may change the construction pose without changing the asset's reset pose.
    cube.set_initial_pose(Pose.identity(), create_reset_event=False)
    if kind == "fixed":
        cube.set_initial_velocity(Velocity(linear_xyz=(0.0, 1.0, 0.0)))
    event = Scene(assets=[cube]).get_mdp2_task_cfg().events["cube"]
    if kind == "range":
        kwargs = dict(event.params, rng=torch.arange(2, dtype=torch.int32))
    else:
        ctx = SimpleNamespace(inputs={"env_origins": origins}, cache={}, num_worlds=2)
        event.term.init(ctx)
        kwargs = {"cache": ctx.cache}
    for _ in range(2):
        event.term.torch.compute(mask, origins, poses, velocities, **kwargs)
        assert poses[1].tolist() == [11.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]
        assert velocities[1].tolist() == [0.0, float(kind == "fixed"), 0.0, 0.0, 0.0, 0.0]
        assert (poses[0] == -1).all() and (velocities[0] == -1).all()
    return True


@pytest.mark.parametrize("kind", ["fixed", "per_env", "range"])
def test_root_pose_reset_only_moves_selected_envs(kind):
    assert run_function_with_persistent_simulation_app(_test_root_pose_reset, kind=kind)
