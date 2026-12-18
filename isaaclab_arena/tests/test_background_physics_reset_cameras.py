# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""RTX regression coverage for composed Replicator background physics."""

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_replicator_online_visual_physics_with_rtx(_) -> bool:
    import torch

    from isaaclab_arena_environments.cli import get_arena_builder_from_cli, get_isaaclab_arena_environments_cli_parser

    env_spec = "isaaclab_arena_environments/kitchen_bench/kitchen_bench_replicator_peninsula_mustard_bowl.yaml"
    args = get_isaaclab_arena_environments_cli_parser().parse_args(
        ["--env_spec", env_spec, "--num_envs", "1", "--enable_cameras"]
    )

    builder = get_arena_builder_from_cli(args)
    env_cfg, env_kwargs = builder.build_env_cfg()
    env = builder.make_registered(env_cfg, env_kwargs, render_mode="rgb_array")
    try:
        env.reset()
        reset_term = env.unwrapped.event_manager.get_term_cfg("reset_background_physics").func
        banana = next(reset.asset for reset in reset_term._rigid_resets if "Banana" in reset.asset.cfg.prim_path)
        # Advance the data timestamp to read back from OVPhysX after each write or reset.
        banana.update(env.unwrapped.physics_dt)
        initial_pose = banana.data.root_pose_w.torch.clone()
        assert initial_pose.shape == (1, 7)
        moved_pose = initial_pose.clone()
        moved_pose[:, 0] += 1.0
        banana.write_root_pose_to_sim_index(root_pose=moved_pose)
        banana.write_root_velocity_to_sim_index(root_velocity=torch.ones_like(banana.data.root_vel_w.torch))
        banana.update(env.unwrapped.physics_dt)
        assert torch.allclose(banana.data.root_pose_w.torch, moved_pose, atol=1.0e-5)

        env.reset()
        banana.update(env.unwrapped.physics_dt)
        assert torch.allclose(banana.data.root_pose_w.torch, initial_pose, atol=1.0e-5)
        assert torch.count_nonzero(banana.data.root_vel_w.torch) == 0
    finally:
        env.close()
    return True


@pytest.mark.with_cameras
def test_replicator_online_visual_physics_with_rtx():
    assert run_function_with_persistent_simulation_app(
        _test_replicator_online_visual_physics_with_rtx,
        enable_cameras=True,
    )
