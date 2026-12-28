# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise the cube task and episode recording without a policy server."""

import h5py
import numpy as np
import torch
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from isaaclab_arena.recording.episode_results import read_episode_records
from isaaclab_arena.tests.utils.constants import TestConstants
from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app
from isaaclab_arena.video.video_recording import VideoRecordingCfg


def _test_lift(simulation_app, velocity_index):
    from isaaclab_arena.tasks.terms.spatial import _above_rest_height

    T_W_C = torch.zeros(2, 7)
    twist = torch.zeros(2, 6)
    rest_height, rested = torch.zeros(2), torch.zeros(2)

    def lifted():
        return _above_rest_height(
            T_W_C, twist, rest_height, rested, max_linear_speed=0.1, max_angular_speed=0.2, distance=0.01
        ).tolist()

    # The first cube is still moving. Only the second cube should set its resting height here.
    twist[0, velocity_index] = 0.5
    T_W_C[:, 2] = torch.tensor([0.5, 0.1])
    assert lifted() == [0, 0]
    twist.zero_()
    T_W_C[:, 2] = torch.tensor([0.2, 0.12])
    assert lifted() == [0, 1]
    T_W_C[:, 2] = torch.tensor([0.22, 0.105])
    assert lifted() == [1, 0]
    return True


@pytest.mark.parametrize("velocity_index", [2, 3], ids=["falling", "spinning"])
def test_lift_uses_first_settled_height_per_env(velocity_index):
    assert run_function_with_persistent_simulation_app(_test_lift, velocity_index=velocity_index)


def _test_placement_inputs(simulation_app):
    from isaaclab_experimental import mdp2

    from isaaclab_arena.assets.object_reference import ObjectReference
    from isaaclab_arena.assets.object_type import ObjectType
    from isaaclab_arena.tasks.pick_and_place_task import PickAndPlaceTask
    from isaaclab_arena.utils.pose import Pose

    cube = SimpleNamespace(name="cube", object_type=ObjectType.RIGID)
    shelf = Mock(spec=ObjectReference, object_type=ObjectType.BASE)
    shelf.name = "shelf"
    shelf.parent_asset = SimpleNamespace(object_type=ObjectType.BASE)
    shelf.object_cfg = None
    shelf.get_initial_pose.return_value = Pose.identity()
    task = PickAndPlaceTask(cube, shelf, SimpleNamespace(object_min_z=-1.0), episode_length_s=5.0)
    quantities = task.get_mdp2_task_cfg().quantities
    placement = quantities["object_on_destination"]
    assert placement.inputs["force_matrix_w"] == mdp2.Entity(task.contact_sensor_name).force_matrix_w
    assert placement.inputs["destination_pose_w"] == mdp2.quantities.destination_pose_w
    assert placement.params["destination_name"] == "shelf"
    assert quantities["destination_pose_w"].inputs["env_origins"] == mdp2.Entity("scene").env_origins
    return True


def test_placement_uses_total_force_and_referenced_destination():
    assert run_function_with_persistent_simulation_app(_test_placement_inputs)


def _test_support(simulation_app, force, speed, offset, expected):
    from isaaclab_arena.tasks.terms.spatial import _on_destination

    T_W_D = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    # The root is just inside the left rim. A half-turn points the local +X
    # offset out of the bowl. Ignoring the rotation would put the center inside.
    T_W_C = torch.tensor([[-0.04, 0.0, 0.1, 0.0, 0.0, 1.0, 0.0]])
    supported = _on_destination(
        T_W_C,
        torch.tensor([[speed, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        T_W_D,
        torch.tensor(force).reshape(1, 1, 1, 3),
        torch.tensor([[offset, 0.0, 0.0]]),
        torch.full((1, 3), -0.05),
        torch.full((1, 3), 0.05),
        destination_name="bowl",
        force_threshold=0.1,
        max_linear_speed=0.01,
        support_cone_half_angle_rad=0.5,
    )
    assert bool(supported.item()) is expected
    return True


@pytest.mark.parametrize(
    "force, speed, offset, expected",
    [
        pytest.param([0.0, 0.0, 0.1], 0.0, 0.0, True, id="supported"),
        pytest.param([0.0, 0.0, 0.09], 0.0, 0.0, False, id="weak-contact"),
        pytest.param([1.0, 0.0, 0.1], 0.0, 0.0, False, id="side-contact"),
        pytest.param([0.0, 0.0, -1.0], 0.0, 0.0, False, id="downward-contact"),
        pytest.param([0.0, 0.0, 1.0], 0.01, 0.0, False, id="still-moving"),
        pytest.param([0.0, 0.0, 1.0], 0.0, 0.02, False, id="geometry-center-outside"),
    ],
)
def test_placement_requires_stable_support(force, speed, offset, expected):
    assert run_function_with_persistent_simulation_app(
        _test_support, force=force, speed=speed, offset=offset, expected=expected
    )


def _openpi_run(*overrides):
    from isaaclab_arena.evaluation.arena_experiment_config_loader import load_arena_experiment_from_config_file

    source = Path(TestConstants.arena_environments_dir) / "experiment_configs/droid_pnp_openpi_experiment.yaml"
    experiment = load_arena_experiment_from_config_file(source, device="cuda:0", overrides=list(overrides))
    return experiment.runs["droid_pnp_openpi"]


def _test_openpi_viewpoint(simulation_app):
    from isaaclab_ov.physics import OvPhysxCfg
    from isaaclab_ov.renderers import OVRTXRendererCfg

    from isaaclab_arena.evaluation.run_execution import build_arena_builder_from_run_cfg
    from isaaclab_arena.video.video_recording import add_viewport_visualizer

    for run in (_openpi_run(), _openpi_run("shared.environment_builder.env_type=mdp2")):
        builder = build_arena_builder_from_run_cfg(run)
        cfg, _ = builder.build_env_cfg()
        assert isinstance(cfg.sim.physics, OvPhysxCfg)
        for camera in (cfg.scene.external_camera, cfg.scene.external_camera_2, cfg.scene.wrist_camera):
            assert isinstance(camera.renderer_cfg, OVRTXRendererCfg)
        add_viewport_visualizer(cfg)
        (view,) = cfg.sim.visualizer_cfgs
        assert view.eye == (1.5, 0.0, 1.0) and view.lookat == (0.2, 0.0, 0.0)
        assert view.window.size == builder.arena_env.task.get_viewer_cfg().resolution
    return True


def test_openpi_uses_same_cameras_and_viewpoint_for_both_env_types():
    assert run_function_with_persistent_simulation_app(_test_openpi_viewpoint)


def _compare_success_before_reset(env, task):
    """Run the manager-based success tracker on the same scene states that MDP2 just evaluated."""
    from isaaclab_experimental import mdp2

    from isaaclab_arena.environments.arena_world import ArenaWorld
    from isaaclab_arena.progress_tracking.progress_tracker import ProgressTracker
    from isaaclab_arena.tasks.predicates.object_settling import ObjectInitialRestPoseRecorder

    lab = env.unwrapped
    reference = SimpleNamespace(
        scene=lab.scene,
        arena_world=ArenaWorld(lab.scene),
        num_envs=lab.num_envs,
        device=lab.device,
        object_initial_rest_pose_recorder=ObjectInitialRestPoseRecorder(lab.num_envs, lab.device),
    )
    tracker = ProgressTracker(task.get_termination_cfg().success, lab.num_envs, lab.device, env=reference)
    record = env.before_reset

    def compare(lab):
        tracker.step(reference, step_index=lab.episode_length_buf)
        active = env.arena_episode_state.active_episode_mask
        done = lab.transition.done.torch
        # Lab already marks environments idle on the last step of their final episode.
        stepped = active | done
        assert torch.equal(tracker.is_complete()[stepped], lab.state.arrays[mdp2.progress.done].torch[stepped])
        finished = torch.where(done | ~active)[0]
        tracker.reset(finished)
        reference.object_initial_rest_pose_recorder.reset(finished)
        record(lab)

    return patch.object(env, "before_reset", compare)


def _test_parallel_pick_and_place(simulation_app, output_dir, preset):
    import gymnasium as gym

    import isaaclab.sim as sim_utils

    from isaaclab_arena.assets.object import Object
    from isaaclab_arena.assets.object_type import ObjectType
    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.evaluation.episode_state import get_episode_state
    from isaaclab_arena.evaluation.run_execution import build_arena_builder_from_run_cfg, build_evaluation_env
    from isaaclab_arena.policy.idle_envs import idle_env_ids
    from isaaclab_arena.utils.pose import Pose

    # Move the cubes directly so the three episode outcomes are independent of policy performance.
    run = _openpi_run(
        "runs.droid_pnp_openpi.policy={type:zero_action}",
        "runs.droid_pnp_openpi.environment.enable_cameras=false",
        "runs.droid_pnp_openpi.environment.episode_length_s=6.0",
        "runs.droid_pnp_openpi.environment_builder.num_envs=2",
        "shared.environment_builder.env_type=mdp2",
        "shared.environment_builder.record_trajectories=true",
        "shared.environment_builder.placement_seed=42",
        f"shared.environment_builder.presets={preset}",
    )
    builder = build_arena_builder_from_run_cfg(run)
    task = builder.arena_env.task
    task.placement_consecutive_steps = 3

    # This free body uses the scene reset event independently of the cube's placement solver.
    marker = Object(
        name="marker",
        object_type=ObjectType.RIGID,
        spawner_cfg=sim_utils.CuboidCfg(
            size=(0.05, 0.05, 0.05),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
        ),
    )
    marker.set_initial_pose(Pose(position_xyz=(2.0, 0.0, 4.0)))
    builder.arena_env.scene.add_asset(marker)
    microwave = AssetRegistry().get_asset_by_name("microwave")(initial_pose=Pose(position_xyz=(0.0, 2.0, 1.0)))
    # A nonzero default distinguishes restoring the hinge from simply zeroing it.
    microwave.object_cfg.init_state.joint_pos = {microwave.openable_joint_name: -0.2}
    builder.arena_env.scene.add_asset(microwave)
    assert "root_com_vel_w" not in builder.arena_env.scene.get_mdp2_task_cfg().events["table"].outputs
    results = output_dir / "episode_results_rebuild0.jsonl"
    with patch("isaaclab_arena.evaluation.run_execution.build_arena_builder_from_run_cfg", return_value=builder):
        env, _ = build_evaluation_env(run, VideoRecordingCfg(), output_dir, 0, run.rollout_limit.num_episodes)
    with env, _compare_success_before_reset(env, task):
        # A user can wrap an evaluation without losing Arena state or modifying Lab's environment.
        wrapped = gym.Wrapper(env)
        state = get_episode_state(wrapped)
        assert state is env.arena_episode_state
        env.reset()
        lab = env.unwrapped
        scene = lab.scene
        cube = scene["pick_up_object"]
        # Trajectories store positions relative to the environment origin.
        t_E_C = (cube.data.root_link_pose_w.torch[:, :3] - scene.env_origins).cpu().numpy()
        initial_positions = {(0, 0): t_E_C[0], (1, 0): t_E_C[1]}
        actions = torch.zeros(2, 8, device=lab.device)
        actions[:, :7] = scene["robot"].data.default_joint_pos.torch[:, :7]
        # Establish a settled reference height before lifting.
        for _ in range(10):
            env.step(actions)
        # Change the gripper command to distinguish the recorded action from its
        # processed angle and the previous command in the policy observation.
        actions[:, 7] = 1.0
        T_W_C = cube.data.root_link_pose_w.torch.clone()
        T_W_C[0, :3] = scene["destination_location"].data.root_link_pose_w.torch[0, :3]
        T_W_C[0, 2] += 0.055
        T_W_C[1, 2] = task.background_scene.object_min_z - 0.2
        cube.write_root_pose_to_sim_index(root_pose=T_W_C)
        cube.write_root_velocity_to_sim_index(root_velocity=torch.zeros(2, 6, device=lab.device))

        marker = scene["marker"]
        start = marker.data.root_link_pose_w.torch.clone()
        moved = start.clone()
        moved[:, 0] += 0.4
        marker.write_root_pose_to_sim_index(root_pose=moved)

        oven = scene[microwave.name]
        hinge = oven.data.joint_names.index(microwave.openable_joint_name)
        oven.write_joint_position_to_sim_index(position=torch.full((2, 1), -0.5, device=lab.device), joint_ids=[hinge])

        # Only environment 1 resets after the drop. Environment 0 keeps its lift
        # milestone while the cube settles in the bowl.
        _, _, terminated, _, _ = env.step(actions)
        assert terminated.tolist() == [False, True]
        assert state.reset_env_ids.tolist() == [1]
        # The continuing body's height can change with physics. Check the horizontal displacement.
        torch.testing.assert_close(marker.data.root_link_pose_w.torch[0, 0], moved[0, 0])
        torch.testing.assert_close(marker.data.root_link_pose_w.torch[1, 0], start[1, 0])
        assert oven.data.joint_pos.torch[0, hinge].item() == pytest.approx(-0.5, abs=1e-3)
        torch.testing.assert_close(oven.data.joint_pos.torch[1, hinge], oven.data.default_joint_pos.torch[1, hinge])
        assert state.completed_episode_count == lab.episodes_completed == 1
        assert state.get_episode_index(1) == 1
        initial_positions[1, 1] = (cube.data.root_link_pose_w.torch[1, :3] - scene.env_origins[1]).cpu().numpy()
        for _ in range(lab.max_episode_length):
            env.step(actions)
            assert not len(state.reset_env_ids)
            if state.completed_episode_count == 3:
                break
        assert state.completed_episode_count == lab.episodes_completed == 3
        assert idle_env_ids(wrapped) == [0, 1]
        # Environment 0 sat idle while 1 timed out. No samples should remain after its export.
        assert not env.trajectories.get_episode(0).data

    dropped, placed, timeout = read_episode_records(results)
    assert (dropped["env_id"], dropped["episode_in_env"]) == (1, 0)
    assert [row["termination_reasons"] for row in (dropped, placed, timeout)] == [
        ["object_dropped"],
        ["success"],
        ["time_out"],
    ]
    assert [row["success"] for row in (dropped, placed, timeout)] == [False, True, False]
    assert dropped["episode_length"] == 11
    assert timeout["episode_length"] == 90
    assert timeout["progress"]["events"] == []
    assert placed["progress"]["all_complete"]
    lift, placement = placed["progress"]["events"]
    assert lift["predicate_name"] == "object_is_above_height" and lift["step"] == 11
    assert placement["predicate_name"] == "object_on_destination"
    assert placement["step"] == placed["episode_length"] >= lift["step"] + 3
    assert placed["progress"]["consecutive_step_summary"][0]["consecutive_steps"] == 3
    assert placed["object_maximum_displacement"] > 0.1
    assert timeout["object_maximum_displacement"] < 0.1

    # Match each trajectory to its report by environment and episode ID.
    # The dropped cube's last pose must be below the table, even after the reset.
    records = {(1, 0): dropped, (0, 0): placed, (1, 1): timeout}
    _, closed = builder.arena_env.embodiment.get_gripper_open_close_positions()
    with h5py.File(output_dir / "dataset_droid_pnp_openpi_rebuild0.hdf5") as dataset:
        for demo in dataset["data"].values():
            key = int(demo["episode_id/env_id"][0]), int(demo["episode_id/episode_in_env"][0])
            row = records.pop(key)
            assert (row["env_id"], row["episode_in_env"]) == key
            assert bool(demo.attrs["success"]) is row["success"]
            assert demo["actions"].shape == demo["processed_actions"].shape == (row["episode_length"], 8)
            expected = np.broadcast_to(actions[key[0]].cpu(), demo["actions"].shape).copy()
            if row["episode_in_env"] == 0:
                expected[:10, 7] = 0.0
            np.testing.assert_allclose(demo["actions"][:], expected)
            np.testing.assert_allclose(demo["processed_actions"][:, 7], expected[:, 7] * closed)
            np.testing.assert_allclose(demo["obs/policy/actions"][1:], expected[:-1])
            poses = demo["states/rigid_object/pick_up_object/root_pose"]
            assert len(poses) == row["episode_length"]
            assert (poses[-1, 2] < task.background_scene.object_min_z) == (key == (1, 0))
            np.testing.assert_allclose(
                demo["initial_state/rigid_object/pick_up_object/root_pose"][0, :3],
                initial_positions[key],
                atol=1e-5,
            )
    assert not records
    return True


@pytest.mark.parametrize("preset", ["physx", pytest.param("newton", marks=pytest.mark.with_newton)])
def test_parallel_pick_and_place(tmp_path, preset):
    assert run_function_with_persistent_simulation_app(
        _test_parallel_pick_and_place, output_dir=tmp_path, preset=preset
    )
