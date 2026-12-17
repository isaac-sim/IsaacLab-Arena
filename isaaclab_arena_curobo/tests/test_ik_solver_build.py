# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""End-to-end CuroboIKSolver tests against the real cuRobo install, on GPU.

The other cuRobo tests mock the solver or bypass its ``__init__``, so they cannot catch breakage in cuRobo's own
solver build (e.g. the Droid robot yaml failing to load in cuRobo's config layout). These build the real Droid
solver sim-free, as ``ReachabilityValidator`` does, and solve one batch.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.curobo_deps


@pytest.fixture(scope="module")
def droid_solver():
    """Real cuRobo IK solver for the Droid embodiment, built once per module."""
    from isaaclab_arena_curobo.embodiment_curobo_registry import get_curobo_cfg_by_name
    from isaaclab_arena_curobo.ik_solver import CuroboIKSolver

    return CuroboIKSolver(get_curobo_cfg_by_name("droid"), num_seeds=8)


def _default_ee_pose(solver):
    """End-effector pose of the solver's default configuration, as a ``(1, 4, 4)`` transform in the robot base frame."""
    import isaaclab.utils.math as math_utils

    ik_solver = solver.ik_solver
    state = ik_solver.compute_kinematics(ik_solver.default_joint_state)
    T_B_E = state.tool_poses.get_link_pose(ik_solver.tool_frames[0])
    q_B_E_xyzw = math_utils.convert_quat(T_B_E.quaternion, to="xyzw")
    return math_utils.make_pose(T_B_E.position, math_utils.matrix_from_quat(q_B_E_xyzw))


def test_solver_reaches_its_own_default_pose(droid_solver):
    """IK on the forward-kinematics pose of the default configuration converges."""
    from isaaclab_arena_curobo.utils.ik_solver_utils import solve_ik_feasibility

    result = solve_ik_feasibility(droid_solver, _default_ee_pose(droid_solver))
    assert result.feasible.tolist() == [True]


def test_solver_rejects_a_pose_out_of_reach(droid_solver):
    """IK on a pose 5 m beyond the default pose does not converge."""
    from isaaclab_arena_curobo.utils.ik_solver_utils import solve_ik_feasibility

    T_B_E = _default_ee_pose(droid_solver)
    T_B_E[:, 0, 3] += 5.0
    result = solve_ik_feasibility(droid_solver, T_B_E)
    assert result.feasible.tolist() == [False]


def test_solved_configuration_forward_kinematics_to_the_hand_spheres(droid_solver):
    """The solved joint configuration poses one row of collision spheres, and the hand mask selects some of them."""
    from isaaclab_arena_curobo.utils.ik_solver_utils import (
        hand_sphere_mask,
        robot_collision_spheres,
        solve_ik_feasibility,
    )

    result = solve_ik_feasibility(droid_solver, _default_ee_pose(droid_solver))
    spheres = robot_collision_spheres(droid_solver, result.joint_positions)
    mask = hand_sphere_mask(droid_solver)

    assert spheres.shape == (1, mask.shape[0], 4)
    assert 0 < int(mask.sum()) < mask.shape[0]


def test_obstacle_blocks_a_collision_free_solve_until_cleared(droid_solver):
    """A cuboid around the default end-effector pose makes a collision-free solve fail until the world is cleared."""
    from isaaclab_arena_curobo.utils.ik_solver_utils import AABBCollisionCuboid, solve_ik_feasibility
    from isaaclab_arena_relations.utils.pose import Pose

    T_B_E = _default_ee_pose(droid_solver)
    t_B_E = tuple(T_B_E[0, :3, 3].tolist())
    # Large enough to also cover the wrist, which stays collision-checked while the hand links are muted.
    block = AABBCollisionCuboid(name="block", dims_xyz=(0.4, 0.4, 0.4), pose_W_O=Pose(position_xyz=t_B_E))
    droid_solver.update_world([block], (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    try:
        result = solve_ik_feasibility(droid_solver, T_B_E, require_collision_free=True)
        assert result.feasible.tolist() == [False]
    finally:
        droid_solver.update_world([], (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    result = solve_ik_feasibility(droid_solver, T_B_E, require_collision_free=True)
    assert result.feasible.tolist() == [True]


@pytest.fixture(scope="module")
def droid_batch_solver():
    """Real cuRobo IK solver for the Droid embodiment, for batches of two poses."""
    from isaaclab_arena_curobo.embodiment_curobo_registry import get_curobo_cfg_by_name
    from isaaclab_arena_curobo.ik_solver import CuroboIKSolver

    return CuroboIKSolver(get_curobo_cfg_by_name("droid"), num_seeds=8, max_batch_size=2)


def test_load_collision_worlds_gives_each_pose_its_own_world(droid_batch_solver):
    """A cuboid around the end-effector pose blocks the pose of the world holding it, not the other's."""
    from isaaclab_arena_curobo.utils.ik_solver_utils import AABBCollisionCuboid, solve_ik_feasibility
    from isaaclab_arena_relations.utils.pose import Pose

    T_B_E = _default_ee_pose(droid_batch_solver)
    t_B_E = tuple(T_B_E[0, :3, 3].tolist())
    block = AABBCollisionCuboid(name="block", dims_xyz=(0.4, 0.4, 0.4), pose_W_O=Pose(position_xyz=t_B_E))
    identity_pos, identity_quat = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)

    droid_batch_solver.load_collision_worlds([[block], []], [identity_pos] * 2, [identity_quat] * 2)
    result = solve_ik_feasibility(droid_batch_solver, T_B_E.repeat(2, 1, 1), require_collision_free=True)
    assert result.feasible.tolist() == [False, True]

    # Swapping the worlds swaps the verdicts: no obstacle is left behind in a slot.
    droid_batch_solver.load_collision_worlds([[], [block]], [identity_pos] * 2, [identity_quat] * 2)
    result = solve_ik_feasibility(droid_batch_solver, T_B_E.repeat(2, 1, 1), require_collision_free=True)
    assert result.feasible.tolist() == [True, False]


def test_load_collision_worlds_expresses_obstacles_in_each_robot_base_frame(droid_batch_solver):
    """The same world-frame cuboid blocks the end effector only for the robot base it is expressed relative to."""
    from isaaclab_arena_curobo.utils.ik_solver_utils import AABBCollisionCuboid, solve_ik_feasibility
    from isaaclab_arena_relations.utils.pose import Pose

    T_B_E = _default_ee_pose(droid_batch_solver)
    t_B_E = tuple(T_B_E[0, :3, 3].tolist())
    # Sits on the end effector for a robot at the world origin; the second robot stands 3 m away along x.
    block = AABBCollisionCuboid(name="block", dims_xyz=(0.4, 0.4, 0.4), pose_W_O=Pose(position_xyz=t_B_E))
    identity_quat = (0.0, 0.0, 0.0, 1.0)

    droid_batch_solver.load_collision_worlds(
        [[block], [block]], [(0.0, 0.0, 0.0), (3.0, 0.0, 0.0)], [identity_quat] * 2
    )
    result = solve_ik_feasibility(droid_batch_solver, T_B_E.repeat(2, 1, 1), require_collision_free=True)
    assert result.feasible.tolist() == [False, True]


def test_background_mesh_blocks_a_pose_only_in_the_worlds_whose_base_pose_places_it_there(droid_batch_solver):
    """A world-frame mesh box blocks the pose whose robot base puts it around the end effector, not the pose whose
    base stands 3 m away. It blocks neither when left out or after an empty mesh clears it, and a replacing mesh
    blocks only where it is."""
    import trimesh

    from isaaclab_arena_curobo.utils.ik_solver_utils import solve_ik_feasibility

    T_B_E = _default_ee_pose(droid_batch_solver)
    t_B_E = T_B_E[0, :3, 3].tolist()
    # The base is moved and turned so that the mesh's world-to-base-frame transform is exercised too.
    t_W_B = (1.0, -0.5, 0.2)
    q_W_B_xyzw = (0.0, 0.0, 0.70710678, 0.70710678)
    block_B = trimesh.creation.box(extents=(0.4, 0.4, 0.4), transform=trimesh.transformations.translation_matrix(t_B_E))
    T_W_B = trimesh.transformations.quaternion_matrix((q_W_B_xyzw[3], *q_W_B_xyzw[:3]))
    T_W_B[:3, 3] = t_W_B
    block_W = block_B.copy().apply_transform(T_W_B)
    base_positions_w = [t_W_B, (t_W_B[0] + 3.0, t_W_B[1], t_W_B[2])]
    grasp_poses = T_B_E.repeat(2, 1, 1)

    droid_batch_solver.load_background_mesh(block_W)
    try:
        droid_batch_solver.load_collision_worlds([[], []], base_positions_w, [q_W_B_xyzw] * 2)
        result = solve_ik_feasibility(droid_batch_solver, grasp_poses, require_collision_free=True)
        assert result.feasible.tolist() == [False, True]
        droid_batch_solver.load_collision_worlds([[], []], base_positions_w, [q_W_B_xyzw] * 2, include_background=False)
        result = solve_ik_feasibility(droid_batch_solver, grasp_poses, require_collision_free=True)
        assert result.feasible.tolist() == [True, True]
        # A different mesh, around the second base's end effector, replaces the first one.
        droid_batch_solver.load_background_mesh(block_W.copy().apply_translation((3.0, 0.0, 0.0)))
        droid_batch_solver.load_collision_worlds([[], []], base_positions_w, [q_W_B_xyzw] * 2)
        result = solve_ik_feasibility(droid_batch_solver, grasp_poses, require_collision_free=True)
        assert result.feasible.tolist() == [True, False]
    finally:
        droid_batch_solver.load_background_mesh(trimesh.Trimesh())
    droid_batch_solver.load_collision_worlds([[], []], base_positions_w, [q_W_B_xyzw] * 2)
    result = solve_ik_feasibility(droid_batch_solver, grasp_poses, require_collision_free=True)
    assert result.feasible.tolist() == [True, True]
