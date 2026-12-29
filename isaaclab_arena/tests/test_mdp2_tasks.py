# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check the boundaries used by MDP2 progress and reset terms."""

from types import SimpleNamespace

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_task_configs(simulation_app):
    from isaaclab_experimental import mdp2

    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.mdp2.env_builder import build_mdp2_task_cfg
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.tasks.assembly_task import AssemblyTask
    from isaaclab_arena.tasks.close_door_task import CloseDoorTask
    from isaaclab_arena.tasks.goal_pose_task import GoalPoseTask
    from isaaclab_arena.tasks.lift_object_task import LiftObjectTask
    from isaaclab_arena.tasks.object_in_task import ObjectInTask
    from isaaclab_arena.tasks.open_door_task import OpenDoorTask
    from isaaclab_arena.tasks.place_upright_task import PlaceUprightTask
    from isaaclab_arena.tasks.press_button_task import PressButtonTask
    from isaaclab_arena.tasks.sorting_task import SortMultiObjectTask
    from isaaclab_arena.tasks.turn_knob_task import TurnKnobTask
    from isaaclab_arena.utils.physics_backend import PhysicsBackend
    from isaaclab_arena.utils.pose import Pose

    registry = AssetRegistry()
    robot = registry.get_asset_by_name("droid_abs_joint_pos")()
    robot.configure_physics_backend(PhysicsBackend.PHYSX)
    table = registry.get_asset_by_name("table")()
    mug = registry.get_asset_by_name("mug")(initial_pose=Pose.identity())
    microwave = registry.get_asset_by_name("microwave")()
    tasks = [
        LiftObjectTask(mug, table),
        GoalPoseTask(mug, target_z_range=(0.1, 0.2)),
        PlaceUprightTask(mug),
        ObjectInTask(mug, microwave),
        SortMultiObjectTask([mug], [table], table),
        OpenDoorTask(microwave),
        CloseDoorTask(microwave),
        PressButtonTask(registry.get_asset_by_name("coffee_machine")()),
        TurnKnobTask(registry.get_asset_by_name("stand_mixer")(), target_level=1),
        AssemblyTask(registry.get_asset_by_name("peg")(), registry.get_asset_by_name("hole")(), [], table),
    ]
    # Exercise the builder's reset checks and goal wiring without spawning ten simulations.
    for task in tasks:
        cfg = build_mdp2_task_cfg(Scene(), robot, task, None, mdp2.TaskCfg())
        assert cfg.terminations["success"].inputs["value"] == mdp2.progress.done, type(task).__name__
        assert cfg.terminations["time_out"].episode_length_s == task.episode_length_s
    return True


def test_standalone_task_configs():
    assert run_function_with_persistent_simulation_app(_test_task_configs)


def _test_contact_threshold(simulation_app):
    from isaaclab_arena.tasks.object_in_task import ObjectInTask

    for threshold in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(AssertionError, match="Contact force threshold"):
            ObjectInTask(SimpleNamespace(name="apple"), SimpleNamespace(name="bowl"), contact_force_threshold=threshold)
    return True


def test_object_in_requires_positive_finite_contact_threshold():
    assert run_function_with_persistent_simulation_app(_test_contact_threshold)


def _test_assembly_reset(simulation_app, mode):
    import torch

    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.tasks.assembly_task import AssemblyTask
    from isaaclab_arena.utils.pose import Pose

    registry = AssetRegistry()
    table = registry.get_asset_by_name("table")()
    table.set_initial_pose(Pose.identity())
    base = registry.get_asset_by_name("gear_base")(initial_pose=Pose(position_xyz=(0.0, 0.0, 1.5)))
    held = registry.get_asset_by_name("medium_gear")(initial_pose=Pose(position_xyz=(0.5, 0.0, 1.5)))
    aux = registry.get_asset_by_name("small_gear")(initial_pose=Pose(position_xyz=(0.0, 0.0, 2.5)))
    robot = registry.get_asset_by_name("droid_abs_joint_pos")()
    # Sample above the table so contacts cannot affect the first step.
    task = AssemblyTask(
        base, held, [aux], table, pose_range={"x": (-0.5, 0.5), "z": (1.5, 1.5)}, randomization_mode=mode
    )
    arena = IsaacLabArenaEnvironment("assembly_reset", Scene(assets=[table, base, held, aux]), robot, task)
    cfg = ArenaEnvBuilderCfg(env_type="mdp2", num_envs=2, presets="physx", solve_relations=False, seed=42)
    env = ArenaEnvBuilder(arena, cfg).make_registered()
    try:
        env.reset()
        scene = env.unwrapped.scene
        # Displace both auxiliary gears, then drop the held part in just the second environment.
        moved = scene[aux.name].data.root_link_pose_w.torch.clone()
        moved[:, 2] = 3.0
        scene[aux.name].write_root_pose_to_sim_index(root_pose=moved)
        dropped = scene[held.name].data.root_link_pose_w.torch.clone()
        dropped[1, 2] = table.object_min_z - 1.0
        scene[held.name].write_root_pose_to_sim_index(root_pose=dropped)
        terminated = env.step(torch.zeros(env.action_space.shape, device=env.unwrapped.device))[2]
        assert terminated.tolist() == [False, True]
        T_W_B = scene[base.name].data.root_link_pose_w.torch[1]
        T_W_H = scene[held.name].data.root_link_pose_w.torch[1]
        T_W_A = scene[aux.name].data.root_link_pose_w.torch
        assert T_W_H[2] == 1.5 and (T_W_H[:3] - T_W_B[:3]).norm() > 0.1
        assert T_W_A[0, 2] > 2.9
        if mode == "held_fixed_and_auxiliary":
            torch.testing.assert_close(T_W_A[1], T_W_B)
        else:
            assert T_W_A[1, 2] == 2.5
    finally:
        env.close()
    return True


@pytest.mark.parametrize("mode", ["held_and_fixed_only", "held_fixed_and_auxiliary"])
def test_assembly_only_resets_finished_envs(mode):
    assert run_function_with_persistent_simulation_app(_test_assembly_reset, mode=mode)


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
