# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

r"""Run Arena's Newton gear insertion task as an Isaac Lab MDP2 environment and print a record per episode.

The DROID embodiment declares its MDP2 actions, observations, and events, the gear insertion task a partial MDP2 task
config, and relation placement adds a reset event. MDP2 compiles them into a step that replays as one CUDA graph,
Newton physics and Newton Warp cameras included. The demo holds the arm at its approach pose and stands in for a
policy that handles the gear, by world: world ``k`` seats its gear on the peg if ``k % 3 == 0``, drops it off the
table if ``k % 3 == 1``, and leaves it on the table otherwise. Its episodes end as a success, a dropped gear, or a
time out, and every reset draws a new layout.

Print the episode records:

    python isaaclab_arena/scripts/mdp2_gear_insertion_demo.py --num_envs 3 --episodes 6

Also save a GIF of the external camera of every world:

    python isaaclab_arena/scripts/mdp2_gear_insertion_demo.py --num_envs 3 --episodes 6 --enable_cameras \
        --save_gif /tmp/mdp2_gear_insertion.gif

Watch it in Newton's viewer, at the speed of simulated time:

    python isaaclab_arena/scripts/mdp2_gear_insertion_demo.py --num_envs 3 --viz newton --real_time

Enable and tune Arena variations with Hydra overrides, as for the policy runner. Run-time variations draw a value for
every episode, which the episode records print; build-time variations draw once, before the environment is built:

    python isaaclab_arena/scripts/mdp2_gear_insertion_demo.py --num_envs 3 --episodes 6 --enable_cameras \
        gear_insertion_medium_gear.mass.enabled=true \
        droid_abs_joint_pos.camera_extrinsics_wrist_camera.enabled=true \
        light.intensity.enabled=true 'light.intensity.sampler_cfg.low=[500.0]' 'light.intensity.sampler_cfg.high=[1500.0]'

Write Arena's episode results, with the layout and the variation values of every episode, then replay them with another
number of worlds. The replay needs the same variations enabled; its k-th episode to start takes the k-th result:

    python isaaclab_arena/scripts/mdp2_gear_insertion_demo.py --num_envs 3 --episodes 6 \
        --episode_results /tmp/mdp2_episode_results.jsonl gear_insertion_medium_gear.mass.enabled=true
    python isaaclab_arena/scripts/mdp2_gear_insertion_demo.py --num_envs 2 --episodes 6 \
        --replay /tmp/mdp2_episode_results.jsonl gear_insertion_medium_gear.mass.enabled=true
"""

from __future__ import annotations

import argparse
import time
import torch
from pathlib import Path
from typing import TYPE_CHECKING

from isaaclab.app import AppLauncher

from isaaclab_arena.utils.hydra_overrides import assert_hydra_overrides
from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext

if TYPE_CHECKING:
    from isaaclab_experimental.envs import MDP2RLEnv

    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.mdp2.episode_results import MDP2EpisodeResults

SEAT, DROP, LEAVE = 0, 1, 2
"""What the demo does with the gear of world ``k``, by ``k % 3``."""

GIF_CAMERA = "external_camera"
"""Camera whose images of all worlds, side by side, make the frames of the GIF."""

RECORD_COLUMNS = (
    "world",
    "episode",
    "length",
    "terminated",
    "truncated",
    "object_peak_speed",
    "relation_placement_row",
)
"""Episode record columns that every run has, apart from ``termination/*`` and ``progress/*``. The others hold the
values that run-time variations drew, and, in a replay, the rows of the recorded episodes that the episodes took."""


def _parse_args() -> tuple[argparse.Namespace, list[str]]:
    """Parse the simulation app and demo arguments.

    Returns:
        The arguments, and the Hydra overrides of the environment's variations.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument(
        "--enable_cameras", action="store_true", help="Add DROID's cameras and render them with Newton Warp."
    )
    parser.add_argument("--num_envs", type=int, default=3, help="Number of worlds; three show each outcome once.")
    parser.add_argument("--episodes", type=int, default=6, help="Episodes to run over all worlds, the episode budget.")
    parser.add_argument(
        "--episode_length_s",
        type=float,
        default=4.0,
        help="Time limit of an episode in seconds, shorter than the task's 70 s so that time outs come quickly.",
    )
    parser.add_argument(
        "--act_after_steps", type=int, default=15, help="Control steps into an episode before the gear is moved."
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed of the environment and of relation placement.")
    parser.add_argument(
        "--camera_size", type=int, nargs=2, default=(320, 180), metavar=("WIDTH", "HEIGHT"), help="Camera image size."
    )
    parser.add_argument(
        "--save_gif", type=Path, default=None, help=f"Write the {GIF_CAMERA} images of every step to this GIF."
    )
    parser.add_argument("--real_time", action="store_true", help="Step no faster than simulated time.")
    parser.add_argument(
        "--episode_results", type=Path, default=None, help="Write Arena's episode results to this JSONL file."
    )
    parser.add_argument(
        "--replay",
        type=Path,
        default=None,
        help="Replay the layouts and variation values of the episode results in this JSONL file, in order.",
    )
    args, hydra_overrides = parser.parse_known_args()
    assert_hydra_overrides(hydra_overrides, parser)
    assert args.num_envs > 0 and args.episodes > 0, "--num_envs and --episodes must be positive"
    assert args.episode_length_s > 0.0, "--episode_length_s must be positive"
    assert args.act_after_steps > 0, "--act_after_steps must be positive"
    assert args.save_gif is None or args.enable_cameras, "--save_gif needs --enable_cameras"
    return args, hydra_overrides


def _build_env(
    args: argparse.Namespace, hydra_overrides: list[str]
) -> tuple[MDP2RLEnv, IsaacLabArenaEnvironment, MDP2EpisodeResults]:
    """Build the registered gear insertion environment with DROID joint position actions as an MDP2 environment, with
    the variations that ``hydra_overrides`` enable.

    Returns:
        The environment, before its first reset, the Arena environment it was built from, and what turns its episode
        records into Arena's episode results.
    """
    from isaaclab.visualizers import VisualizerCfg
    from isaaclab_experimental.envs import MDP2RLEnv
    from isaaclab_visualizers.newton import NewtonGLBackendCfg

    from isaaclab_arena.assets.registries import EnvironmentRegistry
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena_environments.cli import (
        add_environment_cli_args,
        build_environment_from_cli,
        ensure_environments_registered,
    )

    ensure_environments_registered()
    factory_type = EnvironmentRegistry().get_component_by_name("gear_insertion")
    env_parser = argparse.ArgumentParser()
    add_environment_cli_args(env_parser, factory_type)
    width, height = args.camera_size
    # MDP2 has action terms for DROID's absolute joint positions only.
    env_args = env_parser.parse_args(
        ["--embodiment", "droid_abs_joint_pos", "--camera_width", str(width), "--camera_height", str(height)]
    )
    env_args.enable_cameras = args.enable_cameras
    # Uniform dome lighting, as in the MDP2 gear insertion test, rather than an HDR image.
    env_args.hdr = None
    arena_env = build_environment_from_cli(factory_type, env_args)
    arena_env.task.episode_length_s = args.episode_length_s

    # MDP2 captures the physics in CUDA graphs, which Isaac RTX cameras cannot take part in.
    builder_cfg = ArenaEnvBuilderCfg(
        env_type="mdp2",
        num_envs=args.num_envs,
        seed=args.seed,
        placement_seed=args.seed,
        camera_renderer="newton_warp",
        recorded_variation_samples_path=None if args.replay is None else str(args.replay),
    )
    builder = ArenaEnvBuilder(arena_env, builder_cfg, hydra_overrides=hydra_overrides)
    env_cfg, _ = builder.build_env_cfg()
    env_cfg.sim.device = args.device or "cuda:0"
    env_cfg.episode_budget = args.episodes
    if args.visualizer is not None and "newton" in args.visualizer:
        viewer = arena_env.task.get_viewer_cfg()
        env_cfg.sim.visualizer_cfgs = [
            VisualizerCfg(backend=NewtonGLBackendCfg(), eye=viewer.eye, lookat=viewer.lookat)
        ]
    return MDP2RLEnv(env_cfg), arena_env, builder.episode_results


def _move_gears(env: MDP2RLEnv, arena_env: IsaacLabArenaEnvironment, act_after_steps: int) -> None:
    """Seat or drop the gears of the worlds whose episode reached ``act_after_steps`` steps, as their role says."""
    from isaaclab.utils.math import quat_apply

    worlds = torch.arange(env.num_envs, device=env.device)
    due = env.episode_length_buf == act_after_steps
    seat_ids = worlds[due & (worlds % 3 == SEAT)]
    drop_ids = worlds[due & (worlds % 3 == DROP)]
    task = arena_env.task
    gear, base = env.scene[task.held_asset.name], env.scene[task.fixed_asset.name]
    if len(seat_ids) > 0:
        # The gear origin at the insertion target T, with the base's orientation: the pose the task calls seated.
        t_B_T = torch.tensor(task.insertion_target.initial_pose_relative_to_parent.position_xyz, device=env.device)
        T_W_B = base.data.root_link_pose_w.torch[seat_ids]
        T_W_G = T_W_B.clone()
        T_W_G[:, :3] = T_W_B[:, :3] + quat_apply(T_W_B[:, 3:7], t_B_T.expand(len(seat_ids), 3))
        gear.write_root_pose_to_sim_index(root_pose=T_W_G, env_ids=seat_ids)
        gear.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(len(seat_ids), 6, device=env.device), env_ids=seat_ids
        )
    if len(drop_ids) > 0:
        # Beside the table and below the background's minimum height, clear of the robot's stand.
        T_W_G = gear.data.root_link_pose_w.torch[drop_ids].clone()
        T_W_G[:, :3] = env.scene.env_origins[drop_ids] + torch.tensor([0.5, -0.7, -0.3], device=env.device)
        gear.write_root_pose_to_sim_index(root_pose=T_W_G, env_ids=drop_ids)
        gear.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros(len(drop_ids), 6, device=env.device), env_ids=drop_ids
        )


def _print_episode_records(records: dict[str, torch.Tensor]) -> None:
    """Print one line per episode: its world, length, how it ended, when insert_gear was done, the peak speed, and the
    values that run-time variations drew for it."""
    endings = [name.removeprefix("termination/") for name in records if name.startswith("termination/")]
    drawn = [
        name
        for name in records
        if name not in RECORD_COLUMNS
        and not name.startswith(("termination/", "progress/"))
        and not name.endswith("_row")
    ]
    print(
        f"\n{'world':>5} {'episode':>7} {'steps':>5}  {'ended by':<14} {'insert_gear':>11} {'peak speed':>10}"
        + "".join(f"  {name}" for name in drawn)
    )
    for row in range(len(records["world"])):
        ended_by = [name for name in endings if records[f"termination/{name}"][row] > 0.5]
        if records["truncated"][row] > 0.5:
            ended_by.append("time limit")
        done_at = int(records["progress/insert_gear"][row])
        print(
            f"{int(records['world'][row]):>5} {int(records['episode'][row]):>7} {int(records['length'][row]):>5}"
            f"  {','.join(ended_by) or 'none':<14} {'step ' + str(done_at) if done_at >= 0 else 'not done':>11}"
            f" {float(records['object_peak_speed'][row]):>8.3f} m/s"
            + "".join(f"  {float(records[name][row]):>{len(name)}.4f}" for name in drawn)
        )
    print(f"\nSuccess rate: {float(records['termination/success'].mean()):.2f} over {len(records['world'])} episodes")


def run_demo(args: argparse.Namespace, hydra_overrides: list[str]) -> None:
    """Run the episode budget with the arm held still and the gears moved by world, then print the episode records."""
    from isaaclab_arena.utils.rate_limiter import RateLimiter

    env, arena_env, episode_results = _build_env(args, hydra_overrides)
    step_dt = env.step_dt
    frames = []
    try:
        obs, _ = env.reset()
        robot = env.scene["robot"]
        # Hold the arm at its approach pose with the gripper open: the demo moves the gears, not the robot.
        actions = torch.zeros(env.num_envs, 8, device=env.device)
        actions[:, :7] = robot.data.default_joint_pos.torch[:, :7]
        rate_limiter = RateLimiter(period_seconds=step_dt) if args.real_time else None
        steps = 0
        start = None
        while env.episodes_completed < args.episodes:
            _move_gears(env, arena_env, args.act_after_steps)
            obs, _, _, _, _ = env.step(actions)
            steps += 1
            if steps == 2:
                # The first steps capture the graphs; time the replays after them.
                torch.cuda.synchronize()
                start = time.perf_counter()
            if args.save_gif is not None:
                images = obs["camera_obs"][f"{GIF_CAMERA}_rgb"]
                frames.append(torch.cat(list(images), dim=1).cpu().numpy())
            if rate_limiter is not None:
                rate_limiter.sleep()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start if start is not None else 0.0
        print(
            f"\nRan {steps} control steps of {env.num_envs} worlds; captured: {env.is_captured},"
            f" CUDA graphs per step: {env.num_graphs}"
        )
        if steps > 2:
            print(f"Replayed steps: {1000.0 * elapsed / (steps - 2):.2f} ms per control step")
        records = env.episode_records()
        _print_episode_records(records)
        if args.episode_results is not None:
            results = episode_results.write(args.episode_results, records, job_name="mdp2_gear_insertion_demo")
            print(f"Wrote {len(results)} episode results to {args.episode_results}")
    finally:
        env.close()
    if args.save_gif is not None and frames:
        import imageio.v2 as imageio

        args.save_gif.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.save_gif, frames, duration=1000.0 * step_dt, loop=0)
        print(f"Wrote {len(frames)} frames to {args.save_gif}")


def main() -> None:
    """Launch the simulation app and run the demo."""
    args, hydra_overrides = _parse_args()
    with SimulationAppContext(args):
        run_demo(args, hydra_overrides)


if __name__ == "__main__":
    main()
