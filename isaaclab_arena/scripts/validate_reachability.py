# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Validate sampled pick-and-place endpoints with cuRobo and independent collision meshes."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext


def main() -> None:
    """Build one scene, settle the source, search supplied endpoints, and save an auditable result."""
    parser = get_isaaclab_arena_cli_parser()
    parser.add_argument("--request", required=True, type=Path, help="JSON grasp and destination candidates.")
    parser.add_argument("--output", required=True, type=Path, help="New or empty evidence directory.")
    parser.add_argument("--ik_device", default="cuda:0")
    parser.add_argument("--render_endpoints", action="store_true")
    app_args, _ = parser.parse_known_args()
    output = app_args.output
    assert not output.exists() or not any(output.iterdir()), "Use an empty output directory."
    output.mkdir(parents=True, exist_ok=True)
    if app_args.render_endpoints:
        app_args.enable_cameras = True
    # Check optional dependencies before spending time building the scene.
    assert importlib.util.find_spec("fcl") is not None, "Install Arena's reachability extra (python-fcl)."
    with SimulationAppContext(app_args):
        import numpy as np
        import torch

        from isaaclab.sensors import CameraCfg
        from isaaclab.sim import PinholeCameraCfg

        from isaaclab_arena.utils.physics_settle import step_physics
        from isaaclab_arena_curobo.embodiment_curobo_registry import get_embodiment_curobo_cfg
        from isaaclab_arena_curobo.endpoint_validation.config import load_endpoint_config
        from isaaclab_arena_curobo.endpoint_validation.geometry import as_numpy
        from isaaclab_arena_curobo.endpoint_validation.report import render_endpoints, write_report
        from isaaclab_arena_curobo.endpoint_validation.validator import EndpointValidator
        from isaaclab_arena_environments.cli import (
            get_arena_builder_from_cli,
            get_isaaclab_arena_environments_cli_parser,
        )

        parser = get_isaaclab_arena_environments_cli_parser(parser)
        args, overrides = parser.parse_known_args()
        if args.render_endpoints:
            args.enable_cameras = True
        request = load_endpoint_config(args.request)
        builder = get_arena_builder_from_cli(args, hydra_overrides=overrides)
        cfg, kwargs = builder.build_env_cfg()
        cfg.sim.device = args.device
        assert cfg.scene.num_envs == 1, "Use --num_envs 1."
        if args.render_endpoints:
            cfg.scene.endpoint_camera = CameraCfg(
                prim_path="{ENV_REGEX_NS}/endpoint_camera",
                width=960,
                height=540,
                data_types=["rgb"],
                spawn=PinholeCameraCfg(focal_length=24.0, horizontal_aperture=36.0),
            )
        result = {
            "status": "error",
            "accepted": False,
            "request": asdict(request),
            "environment": str(getattr(args, "env_spec", None)),
            "overrides": overrides,
            "seed": builder.cfg.seed,
            "simulation_device": cfg.sim.device,
            "ik_device": args.ik_device,
        }
        env_spec = getattr(args, "env_spec", None)
        if env_spec:
            result["environment_sha256"] = hashlib.sha256(Path(env_spec).read_bytes()).hexdigest()
        wrapped = builder.make_registered(cfg, kwargs)
        env = wrapped.unwrapped
        try:
            wrapped.reset()
            placement = env.variation_recorder.placement_record
            if placement is not None:
                sample = placement.sample_for_episode(0, env.get_episode_index(0))
                if sample is not None:
                    (output / "placement_replay.jsonl").write_text(json.dumps({"placement": sample}) + "\n")
            robot = env.scene[request.robot_name]
            robot.set_joint_position_target(torch.tensor(as_numpy(robot.data.joint_pos), device=env.device))
            step_physics(wrapped, int(np.ceil(request.settle_time_s / env.sim.get_physics_dt())))
            target = env.scene[request.object_name]
            linear = float(np.linalg.norm(as_numpy(target.data.root_lin_vel_w)[0]))
            angular = float(np.linalg.norm(as_numpy(target.data.root_ang_vel_w)[0]))
            if not np.isfinite([linear, angular]).all():
                result.update(status="source_unstable", source_speed_nonfinite=True)
            else:
                result.update(source_linear_speed_m_s=linear, source_angular_speed_rad_s=angular)
                if linear > request.linear_speed_limit or angular > request.angular_speed_limit:
                    result["status"] = "source_unstable"
                else:
                    validator = EndpointValidator(
                        wrapped, get_embodiment_curobo_cfg(builder.arena_env.embodiment), request, args.ik_device
                    )
                    result.update(validator.search())
                    if args.render_endpoints and result["accepted"]:
                        render_endpoints(validator, result, output)
            write_report(output, result)
            if not result["accepted"]:
                raise RuntimeError(f"Endpoint validation: {result['status']}. See {output / 'index.html'}")
            print(f"Endpoint pair validated: {output / 'index.html'}", flush=True)
        except Exception as error:
            if result["accepted"]:
                result.update(status="error", accepted=False)
            result["error"] = str(error)
            write_report(output, result)
            raise
        finally:
            wrapped.close()


if __name__ == "__main__":
    main()
