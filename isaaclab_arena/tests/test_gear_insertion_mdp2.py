# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for gear insertion built as an Isaac Lab MDP2 environment from Arena's environment, on Newton."""

import math

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

NUM_ENVS = 2
BUDGET = 3
GEAR_NAME = "gear_insertion_medium_gear"
BASE_NAME = "gear_insertion_base"
CAMERA_NAMES = ("external_camera", "external_camera_2", "wrist_camera")
GRAVITY = 9.81  # m/s^2
MASS = f"{GEAR_NAME}.mass"
DISAPPEAR = f"{BASE_NAME}.disappear"
EXTRINSICS = "droid_abs_joint_pos.camera_extrinsics_wrist_camera"
DOME_INTENSITY = "light.intensity"
VARIATION_OVERRIDES = [
    f"{MASS}.enabled=true",
    f"{MASS}.sampler_cfg.low=[0.01]",
    f"{MASS}.sampler_cfg.high=[0.05]",
    f"{DISAPPEAR}.enabled=true",
]
"""Vary the mass of the gear, and whether its base disappears, at every reset."""
CAMERA_VARIATION_OVERRIDES = [
    f"{EXTRINSICS}.enabled=true",
    f"{EXTRINSICS}.sampler_cfg.low=[-0.02,-0.02,-0.02]",
    f"{EXTRINSICS}.sampler_cfg.high=[0.02,0.02,0.02]",
    f"{DOME_INTENSITY}.enabled=true",
    f"{DOME_INTENSITY}.sampler_cfg.low=[500.0]",
    f"{DOME_INTENSITY}.sampler_cfg.high=[1500.0]",
]
"""Vary the mount of the wrist camera at every reset, and the dome light's intensity at build time."""
MASS_COLUMN = f"{GEAR_NAME}_mass_variation"
DISAPPEAR_COLUMN = f"{BASE_NAME}_disappear"
EXTRINSICS_COLUMNS = tuple(f"wrist_camera_extrinsics_variation_{axis}" for axis in "xyz")


def _make_mdp2_gear_env(
    episode_budget: int | None = None,
    hydra_overrides: list[str] | None = None,
    num_envs: int = NUM_ENVS,
    enable_cameras: bool = True,
    seed: int = 42,
    recorded_variation_samples_path: str | None = None,
):
    """Build the registered gear insertion environment with DROID joint position actions as an MDP2 environment, with
    the variations that ``hydra_overrides`` enable, replaying the episode results at ``recorded_variation_samples_path``
    if given. Returns the environment, the Arena environment, the placement's position limit, and the builder."""
    import argparse

    from isaaclab_experimental.envs import MDP2RLEnv

    from isaaclab_arena.assets.registries import EnvironmentRegistry
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg, EmbodimentCamerasCfg
    from isaaclab_arena_environments.cli import (
        add_environment_cli_args,
        build_environment_from_cli,
        ensure_environments_registered,
    )

    ensure_environments_registered()
    factory_type = EnvironmentRegistry().get_component_by_name("gear_insertion")
    parser = argparse.ArgumentParser()
    add_environment_cli_args(parser, factory_type)
    args = parser.parse_args(["--embodiment", "droid_abs_joint_pos", "--camera_width", "320", "--camera_height", "180"])
    args.enable_cameras = enable_cameras
    args.hdr = None
    arena = build_environment_from_cli(factory_type, args)
    # MDP2 captures the physics in CUDA graphs, which Isaac RTX cameras cannot take part in.
    builder_cfg = ArenaEnvBuilderCfg(
        env_type="mdp2",
        num_envs=num_envs,
        seed=seed,
        placement_seed=seed,
        cameras=EmbodimentCamerasCfg(renderer="newton_warp"),
        recorded_variation_samples_path=recorded_variation_samples_path,
    )
    builder = ArenaEnvBuilder(arena, builder_cfg, hydra_overrides=hydra_overrides)
    cfg, _ = builder.build_env_cfg()
    # The builder applies the environment callback, which tunes gear insertion's Newton physics and control rate.
    assert cfg.decimation == 2 and cfg.sim.physics.num_substeps == 16
    assert "robot_state_non_finite" in cfg.task.terminations
    cfg.sim.device = "cuda:0"
    cfg.episode_budget = episode_budget
    return MDP2RLEnv(cfg), arena, args.position_randomization_m, builder


def _test_mdp2_gear_insertion_episodes(simulation_app) -> bool:
    import torch

    from isaaclab.utils.math import quat_apply

    from isaaclab_arena_environments.gear_insertion_environment import GEAR_BASE_XY, GEAR_INITIAL_XY

    env, arena, offset, _ = _make_mdp2_gear_env(episode_budget=BUDGET)
    try:
        # Gear insertion turns off DROID's joint noise, so episodes start from the approach pose.
        assert "randomize_robot_joints" not in env.cfg.task.events
        obs, _ = env.reset()
        policy, cameras = obs["policy"], obs["camera_obs"]
        assert {name: tuple(value.shape[1:]) for name, value in policy.items()} == {
            "actions": (8,),
            "robot_joint_pos": (13,),
            "joint_pos": (7,),
            "gripper_pos": (1,),
            "eef_pos": (3,),
            "eef_quat": (4,),
        }
        for name in CAMERA_NAMES:
            image = cameras[f"{name}_rgb"]
            assert image.shape == (NUM_ENVS, 180, 320, 3) and image.dtype == torch.uint8
            assert image.float().std() > 10.0  # Rendered, not blank
            # Newton Warp takes light intensities as radiance, so Arena's lights, set for Isaac RTX, turn a third to all
            # of the image white unless the cameras convert them; converted, bright surfaces still reach white.
            white = (image == 255).all(dim=-1).float().mean().item()
            assert white < 0.25, f"Camera {name} saturated {white:.0%} of its pixels to white."

        # The cameras converted the lights, which keep their RTX intensities.
        assert env.cfg.scene.light.spawn.intensity == arena.scene.assets["light"].spawner_cfg.intensity == 1000.0

        # The relation-placement event put both parts within their position limits.
        robot, base, gear = env.scene["robot"], env.scene[BASE_NAME], env.scene[GEAR_NAME]
        origins = env.scene.env_origins
        for part, nominal_xy in ((base, GEAR_BASE_XY), (gear, GEAR_INITIAL_XY)):
            t_E_P = part.data.root_link_pose_w.torch[:, :3] - origins
            assert ((t_E_P[:, :2] - torch.tensor(nominal_xy, device=env.device)).abs() <= offset + 1e-4).all()

        # Hold the arm at its approach pose and close the gripper.
        actions = torch.zeros(NUM_ENVS, 8, device=env.device)
        actions[:, :7] = robot.data.default_joint_pos.torch[:, :7]
        actions[:, 7] = 1.0
        env.step(actions)
        obs, _, terminated, truncated, _ = env.step(actions)
        assert not (terminated | truncated).any()
        # The gripper command set the finger joint's target to the closed position, and the finger is closing.
        _, close_position = arena.embodiment.get_gripper_open_close_positions()
        finger_ids, _ = robot.find_joints("finger_joint")
        assert torch.allclose(
            robot.data.joint_pos_target.torch[:, finger_ids], torch.tensor(close_position, device=env.device)
        )
        # gripper_pos goes from 0 when open to 1 when closed; two steps close the finger about halfway.
        assert (obs["policy"]["gripper_pos"] > policy["gripper_pos"] + 0.25).all()
        # The step, cameras included, replays as CUDA graphs, with relation placement on the host between the two.
        assert env.is_captured and env.num_graphs == 2

        # Let the gear of world 0 fall freely beside the table for three steps, which gives its episode a known peak speed.
        step_dt = env.cfg.sim.dt * env.cfg.decimation
        free_fall_steps = 3
        pose = gear.data.root_link_pose_w.torch.clone()
        pose[0, :3] = origins[0] + torch.tensor([0.5, -0.7, 1.0], device=env.device)
        gear.write_root_pose_to_sim_index(root_pose=pose)
        gear.write_root_velocity_to_sim_index(root_velocity=torch.zeros(NUM_ENVS, 6, device=env.device))
        for _ in range(free_fall_steps):
            env.step(actions)

        # Seat the gear of world 0 on its peg; the gear of world 1 stays on the table.
        t_B_T = torch.tensor(
            arena.task.insertion_target.initial_pose_relative_to_parent.position_xyz, device=env.device
        )
        T_W_B = base.data.root_link_pose_w.torch
        pose = gear.data.root_link_pose_w.torch.clone()
        pose[0, :3] = T_W_B[0, :3] + quat_apply(T_W_B[0:1, 3:7], t_B_T[None])[0]
        pose[0, 3:7] = T_W_B[0, 3:7]
        gear.write_root_pose_to_sim_index(root_pose=pose)
        gear.write_root_velocity_to_sim_index(root_velocity=torch.zeros(NUM_ENVS, 6, device=env.device))
        required = arena.task.success_criteria.consecutive_success_steps
        terminated_steps = []
        for _ in range(2 * required):
            _, _, terminated, _, _ = env.step(actions)
            terminated_steps.append(terminated.tolist())
            if terminated[0]:
                break
        assert terminated_steps == [[False, False]] * (required - 1) + [[True, False]], terminated_steps
        records = env.episode_records()
        assert records["world"].tolist() == [0.0]
        # The insert_gear milestone, and with it the task, was done at the last step of the episode, which it ended as
        # a success.
        assert records["progress/task"].tolist() == records["length"].tolist()
        assert records["progress/insert_gear"].tolist() == records["length"].tolist()
        assert records["termination/success"].tolist() == [1.0]
        # The peak speed is recorded per episode, as manager-based episode results hold object_peak_speed.
        assert records["object_peak_speed"].tolist() == pytest.approx([GRAVITY * free_fall_steps * step_dt], rel=0.05)

        # Drop both gears below the background's minimum height, beside the table and clear of the robot's stand:
        # the budget of three is then spent.
        def drop() -> None:
            pose = gear.data.root_link_pose_w.torch.clone()
            pose[:, :3] = origins + torch.tensor([0.5, -0.7, -0.3], device=env.device)
            gear.write_root_pose_to_sim_index(root_pose=pose)
            gear.write_root_velocity_to_sim_index(root_velocity=torch.zeros(NUM_ENVS, 6, device=env.device))

        drop()
        _, _, terminated, _, _ = env.step(actions)
        assert terminated.tolist() == [True, True] and env.episodes_completed == BUDGET
        records = env.episode_records()
        assert records["world"].tolist() == [0.0, 0.0, 1.0]
        assert records["termination/gear_dropped"].tolist() == [0.0, 1.0, 1.0]
        assert records["progress/task"].tolist()[1:] == [-1.0, -1.0]  # Dropped, never done
        assert records["progress/insert_gear"].tolist()[1:] == [-1.0, -1.0]
        # Each world's peak restarted with its episode: both dropped gears fell for one step from rest, so world 0's
        # second episode no longer holds its first episode's peak, and world 1 never held world 0's.
        assert records["object_peak_speed"].tolist()[1:] == pytest.approx([GRAVITY * step_dt] * 2, rel=0.05)
        drop()
        _, _, terminated, truncated, _ = env.step(actions)
        assert not (terminated | truncated).any() and env.episodes_completed == BUDGET
    finally:
        env.close()
    return True


def _hold_actions(env):
    """Return actions that hold the arm at its approach pose with the gripper closed."""
    import torch

    actions = torch.zeros(env.num_envs, 8, device=env.device)
    actions[:, :7] = env.scene["robot"].data.default_joint_pos.torch[:, :7]
    actions[:, 7] = 1.0
    return actions


def _drop_gears(env) -> None:
    """Put every gear below the background's minimum height, beside the table and clear of the robot's stand, so that
    its episode ends as a drop at the next step."""
    import torch

    gear = env.scene[GEAR_NAME]
    pose = gear.data.root_link_pose_w.torch.clone()
    pose[:, :3] = env.scene.env_origins + torch.tensor([0.5, -0.7, -0.3], device=env.device)
    gear.write_root_pose_to_sim_index(root_pose=pose)
    gear.write_root_velocity_to_sim_index(root_velocity=torch.zeros(env.num_envs, 6, device=env.device))


def _episode_starts(env) -> list[dict]:
    """Return, per world, what its episode started with: the gear's mass, and the masses of the MuJoCo Warp model's
    bodies in the world, the gear and base positions in the world's frame, and the wrist camera's pose on its parent
    body."""
    import warp as wp
    from isaaclab.sim import SimulationContext

    origins = env.scene.env_origins
    masses = env.scene[GEAR_NAME].data.body_mass.torch[:, 0].tolist()
    solver_masses = wp.to_torch(SimulationContext.instance().backend_manager.backend.solver.mjw_model.body_mass)
    solver_masses = solver_masses.expand(env.num_envs, -1).tolist()
    gears = (env.scene[GEAR_NAME].data.root_link_pose_w.torch[:, :3] - origins).tolist()
    bases = (env.scene[BASE_NAME].data.root_link_pose_w.torch[:, :3] - origins).tolist()
    t_P_C, q_P_C = (pose.torch.tolist() for pose in env.scene["wrist_camera"]._view.get_local_poses())
    return [
        {"mass": mass, "solver_masses": solver, "gear": t_E_G, "base": t_E_B, "camera": (t, q)}
        for mass, solver, t_E_G, t_E_B, t, q in zip(masses, solver_masses, gears, bases, t_P_C, q_P_C)
    ]


def _test_mdp2_gear_insertion_variations(simulation_app) -> bool:
    import torch

    from isaaclab.utils.math import quat_apply

    budget = 2 * NUM_ENVS
    env, arena, _, _ = _make_mdp2_gear_env(
        episode_budget=budget, hydra_overrides=VARIATION_OVERRIDES + CAMERA_VARIATION_OVERRIDES
    )
    try:
        # The build-time variation drew the dome light's intensity, which the scene's light takes and the cameras
        # convert to radiance.
        dome_intensity = arena.scene.assets["light"].spawner_cfg.intensity
        assert 500.0 <= dome_intensity <= 1500.0
        assert env.cfg.scene.light.spawn.intensity == pytest.approx(dome_intensity)

        env.reset()
        starts = [_episode_starts(env)]
        actions = _hold_actions(env)
        # The first step captures the graph, so that the resets below, and the variation events in them, replay it.
        _, _, terminated, truncated, _ = env.step(actions)
        assert not (terminated | truncated).any()
        for episode in (1, 2):
            _drop_gears(env)
            _, _, terminated, _, _ = env.step(actions)
            assert terminated.all()
            if episode < 2:  # The worlds restart only while the budget lasts.
                starts.append(_episode_starts(env))
        assert env.episodes_completed == budget
        # The variation events replay inside the step's graphs, after relation placement runs on the host between them.
        assert env.is_captured and env.num_graphs == 2
        records = env.episode_records()
    finally:
        env.close()

    # The worlds ended their episodes together, so the records are in world order within each episode.
    assert records["world"].tolist() == [0.0, 1.0] * 2
    mounts, disappeared = [], set()
    for row in range(budget):
        start = starts[row // NUM_ENVS][row % NUM_ENVS]
        # The gear started with the mass that its record holds, in the asset and in the solver.
        mass = records[MASS_COLUMN][row].item()
        assert 0.01 <= mass < 0.05 and start["mass"] == pytest.approx(mass, abs=1e-7)
        assert any(solver_mass == pytest.approx(mass, abs=1e-7) for solver_mass in start["solver_masses"])
        # A disappeared base waits at the variation's away position, which float32 resolves to about 1e-4 m.
        disappear = records[DISAPPEAR_COLUMN][row].item()
        assert disappear in (0.0, 1.0)
        disappeared.add(disappear)
        if disappear:
            assert start["base"] == pytest.approx([1000.0, 0.0, 0.0], abs=1e-3)
        else:
            assert torch.tensor(start["base"]).norm() < 2.0
        # The camera moved by its offset in its ROS optical frame, which a half turn about +X takes to the camera's
        # frame, from the same mount in every episode.
        t_C_Cnew = torch.tensor([records[column][row].item() for column in EXTRINSICS_COLUMNS])
        assert ((t_C_Cnew >= -0.02) & (t_C_Cnew < 0.02)).all() and t_C_Cnew.abs().max() > 0.0
        t_P_C, q_P_C = (torch.tensor(value) for value in start["camera"])
        t_C_Cnew_in_C = t_C_Cnew * torch.tensor([1.0, -1.0, -1.0])
        mounts.append(t_P_C - quat_apply(q_P_C[None], t_C_Cnew_in_C[None])[0])
    for mount in mounts[1:]:
        assert mount.tolist() == pytest.approx(mounts[0].tolist(), abs=1e-6)
    # With seed 42, the base disappears in some episodes and not in others.
    assert disappeared == {0.0, 1.0}
    return True


def _test_mdp2_gear_insertion_variation_draws_do_not_depend_on_num_envs(simulation_app) -> bool:
    budget = 4

    def record(num_envs: int) -> dict:
        """Run the budget's episodes in ``num_envs`` worlds, ended together by dropping the gears, so that the records,
        in the order the episodes ended, are in the order they started."""
        env, _, _, _ = _make_mdp2_gear_env(
            episode_budget=budget, hydra_overrides=VARIATION_OVERRIDES, num_envs=num_envs, enable_cameras=False
        )
        try:
            env.reset()
            actions = _hold_actions(env)
            while env.episodes_completed < budget:
                _drop_gears(env)
                env.step(actions)
            return env.episode_records()
        finally:
            env.close()

    # As in manager-based environments, the k-th episode to start draws the same variation values whatever the number
    # of worlds: with 2 worlds, episode 2 is world 0's second; with 3, it is world 2's first.
    two_worlds, three_worlds = record(2), record(3)
    assert three_worlds["world"].tolist() == [0.0, 1.0, 2.0, 0.0]
    for column in (MASS_COLUMN, DISAPPEAR_COLUMN):
        assert two_worlds[column].tolist() == three_worlds[column].tolist()
    # The draws differ from episode to episode.
    assert len(set(two_worlds[MASS_COLUMN].tolist())) == budget
    return True


def _assert_start_matches(start: dict, result: dict) -> list[float]:
    """Assert that an episode started with the layout and the variation samples that an episode result holds, and
    return the wrist camera's mount without the episode's offset, which is the same for every episode."""
    import torch

    from isaaclab.utils.math import quat_apply

    variations, poses = result["variations"], result["placement"]["poses"]
    mass = variations[MASS][0]
    assert start["mass"] == pytest.approx(mass, abs=1e-7)
    assert any(solver_mass == pytest.approx(mass, abs=1e-7) for solver_mass in start["solver_masses"])
    assert start["gear"] == pytest.approx(poses[GEAR_NAME]["position_xyz"], abs=1e-5)
    # A disappeared base waits at the variation's away position, which float32 resolves to about 1e-4 m.
    expected_base = [1000.0, 0.0, 0.0] if variations[DISAPPEAR] else poses[BASE_NAME]["position_xyz"]
    assert start["base"] == pytest.approx(expected_base, abs=1e-3)
    # The camera moved by its offset in its ROS optical frame, which a half turn about +X takes to the camera's frame.
    t_P_C, q_P_C = (torch.tensor(value) for value in start["camera"])
    t_C_Cnew_in_C = torch.tensor(variations[EXTRINSICS]) * torch.tensor([1.0, -1.0, -1.0])
    return (t_P_C - quat_apply(q_P_C[None], t_C_Cnew_in_C[None])[0]).tolist()


def _test_mdp2_gear_insertion_records_and_replays_episodes(simulation_app) -> bool:
    import tempfile
    from pathlib import Path

    from isaaclab_arena.mdp2.placement import LAYOUT_ROW
    from isaaclab_arena.recording.episode_results import read_episode_records

    budget = 4

    def run(num_envs: int, seed: int, replay: Path | None = None) -> tuple:
        """Run the budget's episodes in ``num_envs`` worlds, ended together by dropping the gears, so that the records,
        in the order the episodes ended, are in the order they started. Returns what each episode started with, by world
        and episode, the episode records, what turns them into episode results, and the dome light's intensity."""
        env, arena, _, builder = _make_mdp2_gear_env(
            episode_budget=budget,
            hydra_overrides=VARIATION_OVERRIDES + CAMERA_VARIATION_OVERRIDES,
            num_envs=num_envs,
            seed=seed,
            recorded_variation_samples_path=None if replay is None else str(replay),
        )
        try:
            env.reset()
            starts, episodes = {}, [0] * num_envs
            actions = _hold_actions(env)
            while True:
                for world, start in enumerate(_episode_starts(env)):
                    # Worlds start episodes only while the budget lasts.
                    if env.episode_length_buf[world] == 0:
                        starts[(world, episodes[world])] = start
                        episodes[world] += 1
                if env.episodes_completed == budget:
                    break
                _drop_gears(env)
                env.step(actions)
            assert len(starts) == budget
            return (
                starts,
                env.episode_records(),
                builder.episode_results,
                arena.scene.assets["light"].spawner_cfg.intensity,
            )
        finally:
            env.close()

    with tempfile.TemporaryDirectory() as directory:
        # Record: every episode result holds the layout and the variation samples that the episode started with.
        path = Path(directory) / "episode_results.jsonl"
        starts, records, episode_results, dome_intensity = run(num_envs=2, seed=42)
        results = episode_results.write(path, records)
        assert read_episode_records(path) == results
        assert [(result["env_id"], result["episode_in_env"]) for result in results] == [(0, 0), (1, 0), (0, 1), (1, 1)]
        mounts = []
        for result in results:
            assert result["seed"] == 42 and result["success"] is False and result["episode_length"] >= 1
            assert "replay_source_record_index" not in result
            # The task's peak speed, which manager-based results hold as the episode recorder term object_peak_speed.
            assert result["object_peak_speed"] >= 0.0
            variations = result["variations"]
            # Build-time: the same for every episode.
            assert variations[DOME_INTENSITY] == pytest.approx([dome_intensity])
            assert 0.01 <= variations[MASS][0] < 0.05
            assert isinstance(variations[DISAPPEAR], bool)
            assert all(-0.02 <= offset < 0.02 for offset in variations[EXTRINSICS])
            mounts.append(_assert_start_matches(starts[(result["env_id"], result["episode_in_env"])], result))

        # Replay with 3 worlds and another seed, which would draw other values: as in manager-based environments, the
        # k-th episode to start takes the k-th result. Episode 2 is now world 2's first, and episode 3 world 0's second.
        replay_starts, replay_records, replay_episode_results, replay_dome_intensity = run(
            num_envs=3, seed=7, replay=path
        )
        assert replay_dome_intensity == dome_intensity
        rows = replay_records[LAYOUT_ROW].long().tolist()
        assert rows == list(range(budget))
        for event in (MASS_COLUMN, DISAPPEAR_COLUMN, "wrist_camera_extrinsics_variation"):
            assert replay_records[f"{event}_row"].long().tolist() == rows
        replay_results = replay_episode_results.from_records(replay_records)
        assert [(result["env_id"], result["episode_in_env"]) for result in replay_results] == [
            (0, 0),
            (1, 0),
            (2, 0),
            (0, 1),
        ]
        for result in replay_results:
            source = results[result["replay_source_record_index"]]
            assert result["seed"] == 7
            assert result["variations"] == source["variations"]
            assert result["placement"] == source["placement"]
            mounts.append(_assert_start_matches(replay_starts[(result["env_id"], result["episode_in_env"])], source))
    # Every episode's camera sat at the same mount, moved by its own offset.
    for mount in mounts[1:]:
        assert mount == pytest.approx(mounts[0], abs=1e-6)
    return True


def _test_mdp2_gear_insertion_seated_thresholds(simulation_app) -> bool:
    import torch

    from isaaclab.utils.math import quat_apply, quat_from_euler_xyz, quat_mul

    from isaaclab_arena.mdp2 import task_terms

    thresholds = {
        "target_offset_xyz": (0.0366185, 0.0, 0.0075),
        "subject_offset_xyz": (0.0, 0.0, 0.0),
        "max_lateral": 0.0035,
        "max_depth_below": 0.002,
        "max_height_above": 0.001,
        "max_tilt_rad": math.radians(5.0),
        "max_linear_speed": 0.05,
        "max_angular_speed": 0.5,
    }
    q_W_B = quat_from_euler_xyz(torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([math.pi / 2]))
    T_W_B = torch.cat([torch.tensor([[0.5, -0.1, 0.09]]), q_W_B], dim=-1)
    t_W_T = T_W_B[:, :3] + quat_apply(q_W_B, torch.tensor([thresholds["target_offset_xyz"]]))

    def seated(t_T_S=(0.0, 0.0, 0.0), tilt_deg=0.0, linear_speed=0.0, angular_speed=0.0) -> float:
        tilt = quat_from_euler_xyz(torch.tensor([math.radians(tilt_deg)]), torch.zeros(1), torch.zeros(1))
        T_W_S = torch.cat([t_W_T + quat_apply(q_W_B, torch.tensor([t_T_S])), quat_mul(q_W_B, tilt)], dim=-1)
        velocity = torch.tensor([[linear_speed, 0.0, 0.0, 0.0, 0.0, angular_speed]])
        return task_terms._seated_at_target(T_W_S, velocity, T_W_B, **thresholds).item()

    assert seated() == 1.0
    assert seated(t_T_S=(0.0034, 0.0, 0.0)) == 1.0 and seated(t_T_S=(0.0, 0.0036, 0.0)) == 0.0
    assert seated(t_T_S=(0.0, 0.0, -0.0019)) == 1.0 and seated(t_T_S=(0.0, 0.0, -0.0021)) == 0.0
    assert seated(t_T_S=(0.0, 0.0, 0.0009)) == 1.0 and seated(t_T_S=(0.0, 0.0, 0.0011)) == 0.0
    assert seated(tilt_deg=4.0) == 1.0 and seated(tilt_deg=6.0) == 0.0
    assert seated(linear_speed=0.04) == 1.0 and seated(linear_speed=0.06) == 0.0
    assert seated(angular_speed=0.4) == 1.0 and seated(angular_speed=0.6) == 0.0
    return True


@pytest.mark.with_newton
@pytest.mark.with_cameras
def test_mdp2_gear_insertion_episodes():
    assert run_function_with_persistent_simulation_app(_test_mdp2_gear_insertion_episodes, enable_cameras=True)


@pytest.mark.with_newton
@pytest.mark.with_cameras
def test_mdp2_gear_insertion_variations():
    assert run_function_with_persistent_simulation_app(_test_mdp2_gear_insertion_variations, enable_cameras=True)


@pytest.mark.with_newton
def test_mdp2_gear_insertion_variation_draws_do_not_depend_on_num_envs():
    assert run_function_with_persistent_simulation_app(
        _test_mdp2_gear_insertion_variation_draws_do_not_depend_on_num_envs
    )


@pytest.mark.with_newton
@pytest.mark.with_cameras
def test_mdp2_gear_insertion_records_and_replays_episodes():
    assert run_function_with_persistent_simulation_app(
        _test_mdp2_gear_insertion_records_and_replays_episodes, enable_cameras=True
    )


def test_mdp2_gear_insertion_seated_thresholds():
    assert run_function_with_persistent_simulation_app(_test_mdp2_gear_insertion_seated_thresholds)
