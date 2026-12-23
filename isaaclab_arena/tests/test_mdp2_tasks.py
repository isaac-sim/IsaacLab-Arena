# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check the boundaries used by MDP2 progress and reset terms."""

from types import SimpleNamespace

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_task_terms(simulation_app) -> bool:
    import torch

    import warp as wp

    from isaaclab_arena.tasks.terms import containment, joints, spatial
    from isaaclab_arena.utils.joint_utils import level_from_angle

    # A negative-travel hinge opens clockwise. Only the requested joint in the resetting world moves.
    limits = wp.from_torch(torch.tensor([[[0.0, 1.0], [-2.0, 0.0]]]))
    asset = SimpleNamespace(data=SimpleNamespace(joint_names=["other", "door"], joint_pos_limits=limits))
    cache = {}
    joints._init_joint(SimpleNamespace(cache=cache, entity=lambda field: asset), joint_name="door")
    pos = torch.tensor([[1.0, 0.0], [2.0, -1.5]])
    vel = torch.ones_like(pos)
    joints._reset_joint(torch.tensor([True, False]), pos, vel, cache, joint_name="door", value=0.5, normalized=True)
    torch.testing.assert_close(pos, torch.tensor([[1.0, -1.0], [2.0, -1.5]]))
    torch.testing.assert_close(vel, torch.tensor([[1.0, 0.0], [1.0, 1.0]]))
    openness = joints._joint_fraction(pos, cache, joint_name="door")
    assert joints._threshold(openness, threshold=0.5, above=True).tolist() == [0.0, 1.0]
    assert joints._threshold(openness, threshold=0.5, above=False).tolist() == [1.0, 0.0]
    assert level_from_angle(torch.tensor([0.0, 1.0, 2.0, 3.0]), 1.0, 3.0, 3).tolist() == [-1, 0, 1, 2]

    # Goal bounds include their endpoints. Opposite quaternion signs represent the same orientation.
    poses = torch.zeros(4, 7)
    poses[:, 0] = torch.tensor([-1.0, 1.0, 1.1, 0.0])
    poses[:3, 6] = torch.tensor([1.0, -1.0, 1.0])
    poses[3, 3] = 1.0
    reached = spatial._at_goal_pose(poses, ranges=((0, -1, 1),), orientation=(0, 0, 0, 1), tolerance=0.1)
    assert reached.tolist() == [1.0, 1.0, 0.0, 0.0]
    assert not spatial._at_goal_pose(poses, ranges=(), orientation=(), tolerance=0.1).any()

    # Neither a fly-through nor a stationary object outside the target satisfies the hold.
    forces = torch.zeros(4, 1, 2, 3)
    forces[:3, 0, 1, 2] = 1.0
    velocity = torch.zeros(4, 6)
    velocity[1, 0] = 0.5
    settled = containment._settled(
        torch.tensor([1, 1, 0, 1]), velocity, forces, force_threshold=0.1, linear_speed=0.1, angular_speed=0.1
    )
    assert settled.tolist() == [1.0, 0.0, 0.0, 0.0]
    return True


def _test_sorting_progress(simulation_app):
    import warp as wp
    from isaaclab.utils.warp import ProxyArray
    from isaaclab_experimental import mdp2

    from isaaclab_arena.tasks.sorting_task import SortMultiObjectTask

    items = [SimpleNamespace(name="a"), SimpleNamespace(name="b")]
    bins = [SimpleNamespace(name="left"), SimpleNamespace(name="right")]
    task = SortMultiObjectTask(items, bins, SimpleNamespace(object_min_z=0)).get_mdp2_task_cfg()

    # Drive the real sorting goal with controlled placements, without relying on contact physics.
    def placed(first, second):
        term = mdp2.Term(torch=lambda step: ((step == first) | (step == second)).float())
        return mdp2.Quantity(term, inputs={"step": mdp2.episode_length})

    task.quantities.update(placed_0=placed(1, 4), placed_1=placed(3, 4))
    task.terminations.clear()
    schema = mdp2.SceneSchema(num_worlds=1, step_dt=1.0, entities={})
    builder = mdp2.MDPBuilder(schema)
    builder.add_task(task)
    mdp = builder.finalize(diagnostics=True)
    state = mdp.state(SimpleNamespace(schema=schema))
    mdp2.reset(mdp, state, ProxyArray(wp.ones(1, dtype=wp.bool, device="cpu")))
    transition = mdp.transition()
    for expected in (False, False, False, True):
        mdp2.evaluate(mdp, state, transition)
        assert state.arrays[mdp2.progress.done].torch.item() == expected
        assert state.arrays[mdp2.progress.score].torch.item() == float(expected)
    return True


def test_sorting_requires_simultaneous_placement():
    assert run_function_with_persistent_simulation_app(_test_sorting_progress)


def test_task_terms():
    assert run_function_with_persistent_simulation_app(_test_task_terms)
