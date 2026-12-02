# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Portable endpoint evidence and optional simulator-camera renderings."""

from __future__ import annotations

import html
import json
import numpy as np
import torch
from pathlib import Path

from isaaclab_arena_curobo.endpoint_validation.geometry import as_numpy


def write_report(output: Path, result: dict) -> None:
    """Write machine-readable evidence and a self-contained-text HTML review beside any PNGs."""
    (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    parts = [
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>cuRobo endpoint validation</title>",
        (
            "<style>body{font:16px system-ui;max-width:1100px;margin:2em"
            " auto;padding:1em}img{max-width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>"
        ),
        "<h1>cuRobo endpoint validation</h1>",
        f"<p><strong>{html.escape(result['status'])}</strong></p>",
        (
            "<p>Endpoint evidence only. This does not prove a continuous path, physical grasp stability, "
            "destination support, task completion, or feasibility for every randomized layout.</p>"
        ),
    ]
    for endpoint in ("start", "end"):
        if endpoint in result:
            parts.append(f"<h2>{endpoint.capitalize()}</h2>")
            if (output / f"{endpoint}.png").exists():
                parts.append(f"<img src='{endpoint}.png' alt='{endpoint} configuration'>")
            parts.append("<pre>" + html.escape(json.dumps(result[endpoint], indent=2)) + "</pre>")
    parts.append(
        "<details><summary>Full evidence and rejection diagnostics</summary><pre>"
        + html.escape(json.dumps(result, indent=2))
        + "</pre></details></html>"
    )
    (output / "index.html").write_text("\n".join(parts))


def render_endpoints(validator, result: dict, output: Path) -> None:
    """Render the saved checked poses with a diagnostic camera, without advancing physics."""
    from PIL import Image

    env = validator.env
    camera = env.scene["endpoint_camera"]
    for endpoint in ("start", "end"):
        record = result[endpoint]
        pose = torch.tensor([record["pose_W"]], dtype=torch.float32, device=env.device)
        validator.target.write_root_pose_to_sim(pose)
        valid_joints = validator.set_joints(result["joint_names"], record["q_rad"], result["grasp"]["joint_positions"])
        assert valid_joints, "Saved endpoint violates joint limits."
        t_W_O = np.asarray(record["pose_W"][:3])
        t_W_R = as_numpy(validator.robot.data.root_pose_w)[0, :3]
        axis_W = t_W_R - t_W_O
        axis_W[2] = 0
        if np.linalg.norm(axis_W) < 1e-6:
            axis_W = np.array([0.0, -1.0, 0.0])
        axis_W /= np.linalg.norm(axis_W)
        target_W = (t_W_R + t_W_O) / 2
        target_W[2] = t_W_O[2]
        eye_W = target_W + axis_W * 1.6 + np.array([-axis_W[1] * 0.4, axis_W[0] * 0.4, 0.8])
        view = validator.cfg.camera_views.get(endpoint, {})
        eye_W = view.get("eye_W", eye_W)
        target_W = view.get("target_W", target_W)
        camera.set_world_poses_from_view(
            torch.tensor([list(eye_W)], device=env.device), torch.tensor([list(target_W)], device=env.device)
        )
        # Flush FrameView's camera transform to the render backend without advancing physics.
        env.sim.forward()
        valid_frames = 0
        rgb = None
        for frame in range(120):
            env.sim.render()
            camera.update(env.sim.get_physics_dt(), force_recompute=True)
            rgb = as_numpy(camera.data.output["rgb"])[0, :, :, :3]
            valid_frames = valid_frames + 1 if np.isfinite(rgb).all() and np.std(rgb) > 1 else 0
            if frame >= 24 and valid_frames >= 8:
                break
        assert valid_frames >= 8, f"The {endpoint} camera did not produce a nonblank image."
        Image.fromarray(rgb).save(output / f"{endpoint}.png")
