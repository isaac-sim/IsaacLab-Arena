# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Arena environments stop when a PhysX GPU buffer overflows."""

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

NUM_ENVS = 4
SPHERE_RADIUS = 0.1
OVERFLOW_MESSAGE = "gpu_found_lost_pairs_capacity from 2 to at least"


def _make_spheres_over_ground_plane_env(sphere_height: float, found_lost_pairs_capacity: int | None):
    """Build environments with one sphere each above a shared ground plane.

    A sphere forms one broad-phase pair with the plane once it reaches the plane's bounds.

    Args:
        sphere_height: Initial height of each sphere's center above the plane [m].
        found_lost_pairs_capacity: PhysX found/lost pair capacity, or None for the default.

    Returns:
        The registered environment.
    """
    from isaaclab_arena.assets.object_library import GroundPlane, Sphere
    from isaaclab_arena.embodiments.no_embodiment import NoEmbodiment
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.utils.pose import Pose

    sphere = Sphere(initial_pose=Pose(position_xyz=(0.0, 0.0, sphere_height), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))
    arena_environment = IsaacLabArenaEnvironment(
        name="physx_buffer_monitor",
        scene=Scene(assets=[GroundPlane(), sphere]),
        embodiment=NoEmbodiment(),
    )
    builder = ArenaEnvBuilder(arena_environment, ArenaEnvBuilderCfg(num_envs=NUM_ENVS, solve_relations=False))
    env_cfg, env_kwargs = builder.build_env_cfg()
    if found_lost_pairs_capacity is not None:
        env_cfg.sim.physics.gpu_found_lost_pairs_capacity = found_lost_pairs_capacity
    return builder.make_registered(env_cfg, env_kwargs)


def _step_with_zero_actions(env, num_steps: int) -> None:
    """Step the environment with zero actions."""
    import torch

    action = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
    with torch.inference_mode():
        for _ in range(num_steps):
            env.step(action)


def _test_overflow_during_construction_stops_the_build(simulation_app) -> bool:
    import pytest

    # Resting spheres reach the plane's bounds when construction first steps the simulation, so the broad phase
    # needs NUM_ENVS pairs before the first rollout step.
    with pytest.raises(AssertionError, match=OVERFLOW_MESSAGE):
        _make_spheres_over_ground_plane_env(sphere_height=SPHERE_RADIUS, found_lost_pairs_capacity=2)

    # The failed build releases the simulation, so the next environment builds and runs with default buffers.
    env = _make_spheres_over_ground_plane_env(sphere_height=SPHERE_RADIUS, found_lost_pairs_capacity=None)
    try:
        env.reset()
        _step_with_zero_actions(env, num_steps=5)
    finally:
        env.close()
    return True


def test_overflow_during_construction_stops_the_build():
    assert run_function_with_persistent_simulation_app(_test_overflow_during_construction_stops_the_build)


def _test_overflow_during_a_step_stops_the_rollout(simulation_app) -> bool:
    import pytest

    # Falling spheres reach the plane's bounds only after a few steps, so construction passes the check.
    env = _make_spheres_over_ground_plane_env(sphere_height=0.5, found_lost_pairs_capacity=2)
    try:
        env.reset()
        with pytest.raises(AssertionError, match=OVERFLOW_MESSAGE):
            _step_with_zero_actions(env, num_steps=20)
    finally:
        env.close()
    return True


def test_overflow_during_a_step_stops_the_rollout():
    assert run_function_with_persistent_simulation_app(_test_overflow_during_a_step_stops_the_rollout)
