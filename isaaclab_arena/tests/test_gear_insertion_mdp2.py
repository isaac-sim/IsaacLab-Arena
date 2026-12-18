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
    solve_relations: bool = True,
    enable_joint_reset_noise: bool = False,
    replay_path: str | None = None,
):
    """Build the registered gear insertion environment with DROID joint position actions as an MDP2 environment, with
    the variations that ``hydra_overrides`` enable."""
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
    if enable_joint_reset_noise:
        arena.embodiment.arm_joint_reset_noise_std = 0.02
    # MDP2 captures the physics in CUDA graphs, which Isaac RTX cameras cannot take part in.
    builder_cfg = ArenaEnvBuilderCfg(
        env_type="mdp2",
        num_envs=num_envs,
        seed=42,
        placement_seed=42,
        recorded_variation_samples_path=replay_path,
        solve_relations=solve_relations,
        cameras=EmbodimentCamerasCfg(renderer="newton_warp"),
    )
    builder = ArenaEnvBuilder(arena, builder_cfg, hydra_overrides=hydra_overrides)
    cfg, _ = builder.build_env_cfg()
    # The builder applies the environment callback, which tunes gear insertion's Newton physics and control rate.
    assert cfg.decimation == 2 and cfg.sim.physics.num_substeps == 16
    assert "robot_state_non_finite" in cfg.task.terminations
    cfg.sim.device = "cuda:0"
    cfg.episode_budget = episode_budget
    return MDP2RLEnv(cfg), builder, args.position_randomization_m


def _test_mdp2_gear_insertion_episodes(simulation_app) -> bool:
    import torch

    from isaaclab.utils.math import quat_apply

    from isaaclab_arena_environments.gear_insertion_environment import GEAR_BASE_XY, GEAR_INITIAL_XY

    env, builder, offset = _make_mdp2_gear_env(episode_budget=BUDGET)
    arena = builder.arena_env
    try:
        # Gear insertion turns off DROID's joint reset noise, so episodes start from the approach pose.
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

        # Dropping both gears spends the remaining episode budget.
        _drop_gears(env)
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
        _drop_gears(env)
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


def _drop_gears(env, env_ids: list[int] | None = None) -> None:
    """Drop the gears in the selected worlds (all by default) below the background's minimum height."""
    import torch

    if env_ids is None:
        env_ids = list(range(env.num_envs))
    gear = env.scene[GEAR_NAME]
    T_W_G = gear.data.root_link_pose_w.torch[env_ids]
    T_W_G[:, :3] = env.scene.env_origins[env_ids] + torch.tensor([0.5, -0.7, -0.3], device=env.device)
    gear.write_root_pose_to_sim_index(root_pose=T_W_G, env_ids=env_ids)
    gear.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros(len(env_ids), 6, device=env.device), env_ids=env_ids
    )


def _variation_snapshots(env) -> list[dict]:
    """Snapshot each world's gear and solver masses, disappearance draw, base position and local camera pose."""
    import warp as wp
    from isaaclab.sim import SimulationContext
    from isaaclab_experimental import mdp2

    origins = env.scene.env_origins
    masses = env.scene[GEAR_NAME].data.body_mass.torch[:, 0].tolist()
    solver_masses = wp.to_torch(SimulationContext.instance().backend_manager.backend.solver.mjw_model.body_mass)
    solver_masses = solver_masses.expand(env.num_envs, -1).tolist()
    disappear = env.state.arrays[mdp2.term_state(f"events.{DISAPPEAR_COLUMN}", "value")].torch.tolist()
    bases = (env.scene[BASE_NAME].data.root_link_pose_w.torch[:, :3] - origins).tolist()
    t_P_C, q_P_C = (pose.torch.tolist() for pose in env.scene["wrist_camera"]._view.get_local_poses())
    return [
        {
            "mass": masses[i],
            "solver_masses": solver_masses[i],
            "disappear": disappear[i],
            "base": bases[i],
            "camera": (t_P_C[i], q_P_C[i]),
        }
        for i in range(env.num_envs)
    ]


def _test_mdp2_gear_insertion_variations(simulation_app, partial_reset: bool, replay_path: str | None = None) -> bool:
    import torch

    from isaaclab.utils.math import quat_apply

    if replay_path is not None:
        import json
        from pathlib import Path

        offsets = [[0.01, 0.0, 0.0], [0.0, -0.01, 0.0], [0.0, 0.0, 0.01]]
        Path(replay_path).write_text(
            "".join(json.dumps({"variations": {EXTRINSICS: value}}) + "\n" for value in offsets)
        )

    first_drops = [1] if partial_reset else [0, 1]
    budget = NUM_ENVS + len(first_drops)
    env, builder, _ = _make_mdp2_gear_env(
        episode_budget=budget, hydra_overrides=VARIATION_OVERRIDES + CAMERA_VARIATION_OVERRIDES, replay_path=replay_path
    )
    try:
        # The build-time variation drew the dome light's intensity, which the scene's light takes and the cameras
        # convert to radiance.
        dome_intensity = builder.arena_env.scene.assets["light"].spawner_cfg.intensity
        assert 500.0 <= dome_intensity <= 1500.0
        assert env.cfg.scene.light.spawn.intensity == pytest.approx(dome_intensity)

        env.reset()
        starts = _variation_snapshots(env)
        actions = _hold_actions(env)
        # The first step loads kernels and the second captures the graphs. Trigger resets only on replay.
        for _ in range(2):
            _, _, terminated, truncated, _ = env.step(actions)
            assert not (terminated | truncated).any()
        assert env.is_captured
        _drop_gears(env, first_drops)
        _, _, terminated, truncated, _ = env.step(actions)
        assert terminated.tolist() == [not partial_reset, True] and not truncated.any()
        current = _variation_snapshots(env)
        if partial_reset:
            # World 0 continues its original episode while world 1 starts episode 2.
            for key in ("mass", "solver_masses", "disappear", "camera"):
                assert current[0][key] == starts[0][key], key
            assert (current[0]["base"][0] > 900) == bool(starts[0]["disappear"])
            assert current[1]["mass"] != starts[1]["mass"]
            assert current[1]["camera"] != starts[1]["camera"]
        starts.extend(current[world] for world in first_drops)

        _drop_gears(env)
        _, _, terminated, _, _ = env.step(actions)
        assert terminated.all()
        assert env.episodes_completed == budget
        # The variation events replay inside the step's graphs, after relation placement runs on the host between them.
        assert env.is_captured and env.num_graphs == 2
        records = env.episode_records()
    finally:
        env.close()

    # Records follow completion order, while snapshots follow episode start order.
    assert records["world"].tolist() == first_drops + [0, 1]
    episodes = records["episode_number"].tolist()
    assert episodes == ([1, 0, 2] if partial_reset else [0, 1, 2, 3])
    mounts, disappeared = [], set()
    for row, episode in enumerate(episodes):
        start = starts[int(episode)]
        # The gear started with the mass that its record holds, in the asset and in the solver.
        mass = records[MASS_COLUMN][row].item()
        assert 0.01 <= mass < 0.05 and start["mass"] == pytest.approx(mass, abs=1e-7)
        assert any(solver_mass == pytest.approx(mass, abs=1e-7) for solver_mass in start["solver_masses"])
        # A disappeared base waits at the variation's away position, which float32 resolves to about 1e-4 m.
        disappear = records[DISAPPEAR_COLUMN][row].item()
        assert disappear in (0.0, 1.0) and disappear == start["disappear"]
        disappeared.add(disappear)
        if disappear:
            assert start["base"] == pytest.approx([1000.0, 0.0, 0.0], abs=1e-3)
        else:
            assert torch.tensor(start["base"]).norm() < 2.0
        # The camera moved by its offset in its ROS optical frame, which a half turn about +X takes to the camera's
        # frame, from the same mount in every episode.
        t_C_Cnew = torch.tensor([records[column][row].item() for column in EXTRINSICS_COLUMNS])
        assert ((t_C_Cnew >= -0.02) & (t_C_Cnew < 0.02)).all() and t_C_Cnew.abs().max() > 0.0
        if replay_path is not None:
            assert t_C_Cnew.tolist() == pytest.approx(offsets[int(episode)])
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
        env, _, _ = _make_mdp2_gear_env(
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


def _test_mdp2_variation_episode_streams(simulation_app) -> bool:
    """Reseeding and selecting an episode number must restart the variation streams, even past 2**24."""
    env, _, _ = _make_mdp2_gear_env(episode_budget=NUM_ENVS, hydra_overrides=VARIATION_OVERRIDES, enable_cameras=False)
    try:

        def record(seed: int, first: int) -> dict:
            env.reset(seed=seed, options={"episode_number": first})
            _drop_gears(env)
            env.step(_hold_actions(env))
            records = env.episode_records()
            assert records["episode_number"].tolist() == list(range(first, first + NUM_ENVS))
            # The next reset reuses the record buffers.
            return {key: records[key].tolist() for key in (MASS_COLUMN, DISAPPEAR_COLUMN)}

        first = 2**24 - 1
        samples = record(42, first)
        assert record(43, first)[MASS_COLUMN] != samples[MASS_COLUMN]
        assert record(42, first) == samples
        shifted = record(42, first + 1)
        for key in samples:
            assert shifted[key][0] == samples[key][1]
        assert shifted[MASS_COLUMN][0] != record(42, 0)[MASS_COLUMN][0]
    finally:
        env.close()
    return True


def _test_mdp2_disappearance_reset(simulation_app, solve_relations: bool) -> bool:
    """Only placement brings a parked base back when the next draw leaves its pose alone."""
    import torch

    env, _, _ = _make_mdp2_gear_env(
        episode_budget=8,
        hydra_overrides=[f"{DISAPPEAR}.enabled=true"],
        enable_cameras=False,
        solve_relations=solve_relations,
    )
    try:
        env.reset()
        base = env.scene[BASE_NAME].data
        actions = _hold_actions(env)
        parked = []
        while env.episodes_completed < env.cfg.episode_budget:
            t_E_B = base.root_link_pose_w.torch[:, :3] - env.scene.env_origins
            parked.append(t_E_B[:, 0] > 900)
            _drop_gears(env)
            env.step(actions)
        draws = env.episode_records()[DISAPPEAR_COLUMN].bool().view(-1, NUM_ENVS)
        # Exercise at least one transition from a disappearance draw to a zero draw in the same world.
        assert (draws[:-1] & ~draws[1:]).any()
        expected = draws if solve_relations else draws.cumsum(dim=0) > 0
        assert torch.equal(torch.stack(parked), expected)
    finally:
        env.close()
    return True


def _test_mdp2_mass_preserves_joint_reset_noise(simulation_app) -> bool:
    """Enabling mass variation preserves the arm's random reset after just one world finishes."""

    def reset_arm(overrides: list[str]) -> list[float]:
        env, _, _ = _make_mdp2_gear_env(
            episode_budget=4, hydra_overrides=overrides, enable_cameras=False, enable_joint_reset_noise=True
        )
        try:
            env.reset()
            actions = _hold_actions(env)
            gear = env.scene[GEAR_NAME]
            initial = gear.data.body_mass.torch[:, 0].tolist()
            env.step(actions)
            _drop_gears(env, [1])
            _, _, terminated, _, _ = env.step(actions)
            assert terminated.tolist() == [False, True]
            robot = env.scene["robot"].data
            joints = robot.joint_pos.torch[1, :7].tolist()
            assert joints != robot.default_joint_pos.torch[1, :7].tolist()
            assert robot.joint_pos.torch[1, 7:].tolist() == robot.default_joint_pos.torch[1, 7:].tolist()
            if overrides:
                current = gear.data.body_mass.torch[:, 0].tolist()
                assert current[0] == initial[0] and current[1] != initial[1]
                _drop_gears(env)
                env.step(actions)
                records = env.episode_records()
                assert records["episode_number"].tolist() == [1, 0, 2]
                assert records[MASS_COLUMN].tolist() == [initial[1], initial[0], current[1]]
            return joints
        finally:
            env.close()

    assert reset_arm([]) == reset_arm([f"{MASS}.enabled=true"])
    return True


def _recorded_gear_placement(index: int) -> dict:
    from isaaclab_arena.utils.pose import Pose

    return {
        "layout_id": f"layout_{index}",
        "poses": {
            GEAR_NAME: Pose(position_xyz=(0.4 + index * 0.01, 0.17, 0.15)).to_dict(),
            BASE_NAME: Pose(position_xyz=(0.55, -0.08, 0.15)).to_dict(),
        },
    }


def _test_mdp2_placement_round_trip(simulation_app, directory) -> bool:
    """Record live poses before any physics, then replay the file with a different starting episode."""
    from isaaclab_arena.mdp2.placement import record_mdp2_placements
    from isaaclab_arena.recording.episode_results import read_episode_records, write_mdp2_episode_records

    def initial_poses(env, world):
        poses = {}
        for name in (GEAR_NAME, BASE_NAME):
            T_W_R = env.scene[name].data.root_link_pose_w.torch[world]
            t_E_R = T_W_R[:3] - env.scene.env_origins[world]
            poses[name] = (t_E_R.tolist(), T_W_R[3:].tolist())
        return poses

    def run(output, first, source=None):
        env, builder, _ = _make_mdp2_gear_env(episode_budget=3, enable_cameras=False, replay_path=source)
        try:
            with record_mdp2_placements(env) as placement_for_episode:
                env.reset(seed=7, options={"episode_number": first})
                starts = [initial_poses(env, world) for world in (0, 1)]
                actions = _hold_actions(env)
                env.step(actions)
                env.step(actions)
                assert env.is_captured
                _drop_gears(env, [1])
                assert env.step(actions)[2].tolist() == [False, True]
                starts.append(initial_poses(env, 1))
                _drop_gears(env)
                assert env.step(actions)[2].all()
            write_mdp2_episode_records(
                env.episode_records(), output, builder.mdp2_variation_recorder, placement_for_episode
            )
        finally:
            env.close()

        rows = read_episode_records(output)
        assert [row["episode_number"] for row in rows] == [first + 1, first, first + 2]
        for row, poses in zip(rows, (starts[1], starts[0], starts[2]), strict=True):
            for name, (t_E_R, q_E_R) in poses.items():
                pose = row["placement"]["poses"][name]
                assert pose["position_xyz"] == pytest.approx(t_E_R, abs=1e-5)
                assert pose["rotation_xyzw"] == pytest.approx(q_E_R, abs=1e-5)
        return rows

    source = directory / "layouts.jsonl"
    recorded = run(source, first=0)
    assert len({row["placement"]["layout_id"] for row in recorded}) == 3
    replayed = run(directory / "results.jsonl", first=1, source=str(source))
    assert [row["replay_source_record_index"] for row in replayed] == [2, 1, 0]
    for row in replayed:
        assert row["placement"] == recorded[row["replay_source_record_index"]]["placement"]
    return True


@pytest.mark.with_newton
def test_mdp2_placement_round_trip(tmp_path):
    assert run_function_with_persistent_simulation_app(_test_mdp2_placement_round_trip, directory=tmp_path)


def _test_mdp2_episode_replay(simulation_app, replay_path: str, with_placement: bool) -> bool:
    """Partial resets replay one source row per Lab episode, including after graph capture and reseeding."""
    import json
    from pathlib import Path

    from isaaclab_arena.mdp2.placement import record_mdp2_placements
    from isaaclab_arena.recording.episode_results import read_episode_records, write_mdp2_episode_records

    rows = []
    for index, mass in enumerate((0.015, 0.025, 0.035)):
        variations = {MASS: [mass], DOME_INTENSITY: [777.0], DISAPPEAR: index == 1}
        row = {"variations": variations}
        if with_placement:
            row["placement"] = _recorded_gear_placement(index)
        rows.append(row)
    Path(replay_path).write_text("".join(json.dumps(row) + "\n" for row in rows))
    env, builder, _ = _make_mdp2_gear_env(
        episode_budget=3,
        enable_cameras=False,
        replay_path=replay_path,
        hydra_overrides=VARIATION_OVERRIDES + [f"{DOME_INTENSITY}.enabled=true"],
    )
    try:

        def check_start(world: int, episode: int):
            row = rows[episode % len(rows)]
            gear = env.scene[GEAR_NAME].data
            assert gear.body_mass.torch[world, 0].item() == pytest.approx(row["variations"][MASS][0])
            origin = env.scene.env_origins[world]
            if with_placement:
                t_E_G = gear.root_link_pose_w.torch[world, :3] - origin
                assert t_E_G.tolist() == pytest.approx(row["placement"]["poses"][GEAR_NAME]["position_xyz"], abs=1e-5)
            t_E_B = env.scene[BASE_NAME].data.root_link_pose_w.torch[world, :3] - origin
            assert (t_E_B[0].item() > 900) == row["variations"][DISAPPEAR]

        assert env.cfg.scene.light.spawn.intensity == 777.0
        with record_mdp2_placements(env) as placement_for_episode:
            env.reset()
            check_start(0, 0)
            check_start(1, 1)
            actions = _hold_actions(env)
            env.step(actions)
            env.step(actions)
            assert env.is_captured
            _drop_gears(env, [1])
            _, _, terminated, _, _ = env.step(actions)
            assert terminated.tolist() == [False, True]
            check_start(1, 2)
            _drop_gears(env)
            env.step(actions)
        records = env.episode_records()
        assert records["episode_number"].tolist() == [1, 0, 2]
        assert records[MASS_COLUMN].tolist() == pytest.approx([0.025, 0.015, 0.035])
        assert records[DISAPPEAR_COLUMN].tolist() == [1, 0, 0]

        output = Path(replay_path).with_name("results.jsonl")
        write_mdp2_episode_records(records, output, builder.mdp2_variation_recorder, placement_for_episode)
        results = read_episode_records(output)
        assert [result["replay_source_record_index"] for result in results] == [1, 0, 2]
        for result in results:
            source = rows[result["replay_source_record_index"]]
            if with_placement:
                assert result["placement"] == source["placement"]
            else:
                assert result["placement"]["poses"][BASE_NAME]["position_xyz"][0] < 1.0
            assert result["variations"][MASS] == pytest.approx(source["variations"][MASS])
            assert result["variations"][DISAPPEAR] is source["variations"][DISAPPEAR]

        first = 2**24 + 1
        env.reset(seed=7, options={"episode_number": first})
        check_start(0, first)
        check_start(1, first + 1)
        env.reset(seed=42)
        check_start(0, 0)
        check_start(1, 1)
    finally:
        env.close()
    return True


@pytest.mark.with_newton
@pytest.mark.parametrize("with_placement", [True, False], ids=["recorded_layout", "live_layout"])
def test_mdp2_episode_replay(tmp_path, with_placement):
    assert run_function_with_persistent_simulation_app(
        _test_mdp2_episode_replay, replay_path=str(tmp_path / "episodes.jsonl"), with_placement=with_placement
    )


def _test_mdp2_variation_round_trip(simulation_app, output_dir) -> bool:
    """Replay the JSONL from a two-world run whose second world finishes first."""
    from isaaclab_experimental.envs import MDP2RLEnv

    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg, EmbodimentCamerasCfg
    from isaaclab_arena.recording.episode_results import read_episode_records, write_mdp2_episode_records
    from isaaclab_arena_environments.gear_insertion_environment import (
        GearInsertionEnvironment,
        GearInsertionEnvironmentCfg,
    )

    def run(seed, results, source=None):
        arena = GearInsertionEnvironment().build(
            GearInsertionEnvironmentCfg(
                embodiment="droid_abs_joint_pos", enable_cameras=True, hdr=None, camera_width=320, camera_height=180
            )
        )
        options = ArenaEnvBuilderCfg(
            env_type="mdp2",
            num_envs=2,
            seed=seed,
            placement_seed=42,
            cameras=EmbodimentCamerasCfg(renderer="newton_warp"),
            recorded_variation_samples_path=source,
        )
        builder = ArenaEnvBuilder(arena, options, hydra_overrides=VARIATION_OVERRIDES + CAMERA_VARIATION_OVERRIDES)
        cfg, _ = builder.build_env_cfg()
        cfg.episode_budget = 3
        env = MDP2RLEnv(cfg)
        try:
            env.reset()
            starts = _variation_snapshots(env)
            actions = _hold_actions(env)
            env.step(actions)
            env.step(actions)
            assert env.is_captured
            _drop_gears(env, [1])
            assert env.step(actions)[2].tolist() == [False, True]
            starts.append(_variation_snapshots(env)[1])
            _drop_gears(env)
            assert env.step(actions)[2].all()
            write_mdp2_episode_records(env.episode_records(), results, builder.mdp2_variation_recorder)
        finally:
            env.close()

        rows = read_episode_records(results)
        assert [(row["world"], row["episode"]) for row in rows] == [(1, 0), (0, 0), (1, 1)]
        for row, start in zip(rows, (starts[1], starts[0], starts[2]), strict=True):
            samples = row["variations"]
            assert samples[DOME_INTENSITY] == [cfg.scene.light.spawn.intensity]
            assert samples[MASS] == [start["mass"]]
            assert samples[DISAPPEAR] is bool(start["disappear"])
            assert samples[EXTRINSICS] == [row[name] for name in EXTRINSICS_COLUMNS]
        return rows

    source = output_dir / "record.jsonl"
    recorded = run(42, source)
    assert recorded[0]["variations"][MASS] != recorded[2]["variations"][MASS]
    assert all("replay_source_record_index" not in row for row in recorded)
    replayed = run(7, output_dir / "replay.jsonl", str(source))
    assert [row["replay_source_record_index"] for row in replayed] == [1, 0, 2]
    for row in replayed:
        assert row["variations"] == recorded[row["replay_source_record_index"]]["variations"]
    return True


@pytest.mark.with_newton
@pytest.mark.with_cameras
def test_mdp2_variation_round_trip(tmp_path):
    assert run_function_with_persistent_simulation_app(
        _test_mdp2_variation_round_trip, output_dir=tmp_path, enable_cameras=True
    )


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
@pytest.mark.parametrize("partial_reset", [False, True], ids=["full_reset", "partial_reset"])
def test_mdp2_gear_insertion_variations(partial_reset):
    assert run_function_with_persistent_simulation_app(
        _test_mdp2_gear_insertion_variations, enable_cameras=True, partial_reset=partial_reset
    )


@pytest.mark.with_newton
@pytest.mark.with_cameras
def test_mdp2_replay_camera_with_live_mass(tmp_path):
    assert run_function_with_persistent_simulation_app(
        _test_mdp2_gear_insertion_variations,
        enable_cameras=True,
        partial_reset=True,
        replay_path=str(tmp_path / "episodes.jsonl"),
    )


@pytest.mark.with_newton
def test_mdp2_gear_insertion_variation_draws_do_not_depend_on_num_envs():
    assert run_function_with_persistent_simulation_app(
        _test_mdp2_gear_insertion_variation_draws_do_not_depend_on_num_envs
    )


@pytest.mark.with_newton
def test_mdp2_variation_episode_streams():
    assert run_function_with_persistent_simulation_app(_test_mdp2_variation_episode_streams)


@pytest.mark.with_newton
@pytest.mark.parametrize("solve_relations", [True, False], ids=["with_placement", "without_placement"])
def test_mdp2_disappearance_reset(solve_relations):
    assert run_function_with_persistent_simulation_app(_test_mdp2_disappearance_reset, solve_relations=solve_relations)


@pytest.mark.with_newton
def test_mdp2_mass_preserves_joint_reset_noise():
    assert run_function_with_persistent_simulation_app(_test_mdp2_mass_preserves_joint_reset_noise)


def test_mdp2_gear_insertion_seated_thresholds():
    assert run_function_with_persistent_simulation_app(_test_mdp2_gear_insertion_seated_thresholds)
