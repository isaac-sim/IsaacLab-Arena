# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Fit OVPhysX dry and viscous friction to a legacy Kit PhysX fixture joint."""

import argparse
import csv
import json
import numpy as np
import subprocess
import sys
from contextlib import ExitStack
from html import escape
from itertools import product
from pathlib import Path

DT = 1 / 120


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", required=True, help="Arena asset registry name or local USD path.")
    parser.add_argument(
        "--joint", required=True, help="Revolute or prismatic joint name, or absolute USD prim path to disambiguate."
    )
    parser.add_argument("--output", type=Path, required=True, help="New or empty report directory.")
    parser.add_argument(
        "--efforts",
        type=float,
        nargs="+",
        default=[0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3],
        help="Opening pulse magnitudes (N·m or N). Use the range the robot applies to the joint.",
    )
    parser.add_argument("--pulse-steps", type=int, default=24, help="Powered steps at 120 Hz.")
    parser.add_argument(
        "--coast-seconds", type=float, default=30, help="Free-motion observation horizon after release."
    )
    parser.add_argument(
        "--dry",
        type=float,
        nargs="+",
        default=[0, 1e-7, 1e-5, 1e-3],
        help="Candidate equal static and dynamic friction efforts (N·m or N).",
    )
    parser.add_argument(
        "--viscous",
        type=float,
        nargs="+",
        default=[0, 1e-5, 1e-4, 1e-3, 1e-2],
        help="Candidate viscous coefficients (N·m·s/rad or N·s/m).",
    )
    parser.add_argument("--worker", choices=["kit", "ov"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in ("dry", "viscous", "efforts"):
        values = np.unique([0, *getattr(args, name)])
        assert np.all(np.isfinite(values)) and np.all(values >= 0), f"{name} must be finite and nonnegative"
        assert len(values) >= (4 if name == "efforts" else 2), f"Too few distinct positive {name} values"
        setattr(args, name, values.tolist())
    assert args.pulse_steps > 0 and np.isfinite(args.coast_seconds) and args.coast_seconds >= DT
    return args


def find_joint(args):
    """Locate the source articulation and retain its authored legacy friction for the reference run."""
    from pxr import Usd, UsdGeom, UsdPhysics

    path = Path(args.asset).expanduser()
    if not path.is_file():
        from isaaclab.utils.assets import retrieve_file_path

        from isaaclab_arena.assets.registries import AssetRegistry

        asset = AssetRegistry().get_asset_by_name(args.asset)()
        assert asset.usd_path, f"Asset '{args.asset}' must have a USD source"
        path = Path(retrieve_file_path(asset.usd_path))
    stage = Usd.Stage.Open(str(path.resolve()))
    joints = [
        p
        for p in stage.Traverse()
        if args.joint in (p.GetName(), str(p.GetPath()))
        and (p.IsA(UsdPhysics.RevoluteJoint) or p.IsA(UsdPhysics.PrismaticJoint))
    ]
    assert (
        len(joints) == 1
    ), f"Expected one revolute or prismatic joint '{args.joint}', found {[str(p.GetPath()) for p in joints]}"
    joint = joints[0]
    friction = joint.GetAttribute("physxJoint:jointFriction")
    assert friction and friction.HasAuthoredValueOpinion(), f"No legacy physxJoint:jointFriction on {joint.GetPath()}"
    root = joint
    while root and not root.HasAPI(UsdPhysics.ArticulationRootAPI):
        root = root.GetParent()
    assert root, f"Expected an articulation root on an ancestor of {joint.GetPath()}"
    revolute = joint.IsA(UsdPhysics.RevoluteJoint)
    schema = UsdPhysics.RevoluteJoint(joint) if revolute else UsdPhysics.PrismaticJoint(joint)
    travel = schema.GetUpperLimitAttr().Get() - schema.GetLowerLimitAttr().Get()
    max_opening = travel if revolute else travel * UsdGeom.GetStageMetersPerUnit(stage)
    assert np.isfinite(max_opening) and max_opening > 0, f"Expected finite travel limits on {joint.GetPath()}"
    return dict(
        max_opening=max_opening,
        usd=str(path.resolve()),
        root=str(root.GetPath()),
        joint=joint.GetName(),
        revolute=revolute,
        joint_path=str(joint.GetPath()),
        legacy_friction=friction.Get(),
    )


def simulate(args):
    """Run all pulses and parameter pairs for one backend as spatially separated fixture copies."""
    kit = args.worker == "kit"
    device = "cuda:0"
    with ExitStack() as stack:
        if kit:
            from isaaclab.app import launch_simulation

            # Start Kit before importing USD so its binary plugins use Kit's USD libraries.
            stack.enter_context(launch_simulation(None, {"require_kit": True, "headless": True}))
        import warp as wp
        from isaaclab.sim import SimulationCfg, SimulationContext, build_simulation_context
        from pxr import Gf, UsdGeom

        if kit:
            from isaaclab_isaacsim.physics import PhysxCfg

            sim = SimulationContext(SimulationCfg(physics=PhysxCfg(), device=device, dt=DT))
        else:
            from isaaclab_ov.physics import OvPhysxCfg
            from isaaclab_ov.sim.views import OvPhysxView

            sim = stack.enter_context(
                build_simulation_context(sim_cfg=SimulationCfg(physics=OvPhysxCfg(), device=device, dt=DT))
            )
        source_file = args.output / "source.json"
        if kit:
            source = find_joint(args)
            source_file.write_text(json.dumps(source, indent=2))
        else:
            source = json.loads(source_file.read_text())
        pairs = [(0, 0)] if kit else list(product(args.dry, args.viscous))
        trials = np.array([(dry, viscous, pulse_effort) for dry, viscous in pairs for pulse_effort in args.efforts])
        for i in range(len(trials)):
            root = f"/World/Trial_{i}"
            UsdGeom.Xform.Define(sim.stage, root).AddTranslateOp().Set(Gf.Vec3d((i % 16) * 10, (i // 16) * 10, 0))
            sim.stage.DefinePrim(root + "/Fixture").GetReferences().AddReference(source["usd"], source["root"])
        sim.reset()
        pattern = "/World/Trial_*/Fixture"
        if kit:
            view = sim.backend_manager.get_physics_sim_view().create_articulation_view(pattern)
            assert view.shared_metatype.fixed_base, "Calibrate an isolated fixed-base fixture"
            names = list(view.shared_metatype.dof_names)
            positions = view.get_dof_positions
            limits = view.get_dof_limits().numpy()
        else:
            view = OvPhysxView(sim.backend_manager.get_physx_instance(), pattern=pattern, device=device)
            stack.callback(view.close)
            names = list(view.binding_for("articulation_dof_velocity").dof_names)

            def positions():
                return view.get_attribute("articulation_dof_position")

            limits = view.get_attribute("articulation_dof_limit").numpy()
        joint = names.index(source["joint"])
        order = [int(path.split("/")[2].removeprefix("Trial_")) for path in view.prim_paths]
        assert sorted(order) == list(range(len(trials))), "Physics view omitted or duplicated fixture copies"
        ids = wp.array(np.arange(len(order), dtype=np.uint32), device=device)
        dry, viscous, pulse_effort = trials[order].T
        if not kit:
            friction = view.get_attribute("articulation_dof_friction_properties").numpy().copy()
            friction[:, joint, :] = np.column_stack((dry, dry, viscous))
            view.set_attribute("articulation_dof_friction_properties", friction)
            np.testing.assert_allclose(
                view.get_attribute("articulation_dof_friction_properties").numpy()[:, joint, :], friction[:, joint, :]
            )
        lower, upper = limits[:, joint, :].T
        assert np.all(np.isfinite([lower, upper])) and np.all(upper > lower)
        assert np.all(
            np.isclose(lower, 0) ^ np.isclose(upper, 0)
        ), "Expected a joint with its closed travel limit at zero"
        sign = np.where(np.isclose(lower, 0), 1, -1)
        q = positions().numpy().copy()
        q[:, joint] = 0
        zero = np.zeros_like(q)
        effort = zero.copy()
        effort[:, joint] = pulse_effort * sign
        if kit:
            view.set_dof_positions(wp.array(q, device=device), ids)
            view.set_dof_velocities(wp.array(zero, device=device), ids)

            def apply_effort(value):
                view.set_dof_actuation_forces(wp.array(value, device=device), ids)

        else:
            view.set_attribute("articulation_dof_position", q)
            view.set_attribute("articulation_dof_velocity", zero)

            def apply_effort(value):
                view.set_attribute("articulation_dof_actuation_force", value)

        steps = args.pulse_steps + round(args.coast_seconds / DT)
        openings = np.zeros((steps + 1, len(order)), dtype=np.float32)
        scale = 180 / np.pi if source["revolute"] else 1.0
        for step in range(steps):
            if step <= args.pulse_steps:
                apply_effort(effort if step < args.pulse_steps else zero)
            sim.step(render=False)
            openings[step + 1, order] = positions().numpy()[:, joint] * sign * scale
        assert np.isfinite(openings).all(), "Simulation produced non-finite joint positions"
        np.savez_compressed(
            args.output / f"{args.worker}.npz",
            opening=openings.reshape(steps + 1, len(pairs), -1),
            pairs=pairs,
            time_s=np.arange(steps + 1) * DT,
            efforts=args.efforts,
        )


def report(args):
    """Rank simulated coefficients on alternating nonzero pulses and report held-out errors."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source = json.loads((args.output / "source.json").read_text())
    unit, effort_unit, viscous_unit = ("deg", "N·m", "N·m·s/rad") if source["revolute"] else ("m", "N", "N·s/m")
    with np.load(args.output / "kit.npz") as ref, np.load(args.output / "ov.npz") as trial:
        reference = ref["opening"][:, 0, :]
        openings, pairs, time = trial["opening"], trial["pairs"], trial["time_s"]
    efforts = np.asarray(args.efforts)
    impulse = efforts * args.pulse_steps * DT
    train = np.arange(1, len(efforts), 2)
    held_out = np.arange(2, len(efforts), 2)
    ref_peak = reference.max(axis=0)
    assert np.ptp(ref_peak) > (
        0.05 if source["revolute"] else 1e-5
    ), "Kit peak openings barely vary. Adjust --efforts or the observation horizon."
    trace_mse = np.mean((openings - reference[:, None, :]).astype(float) ** 2, axis=0)
    peak = openings.max(axis=0)
    peak_error = peak - ref_peak

    def errors(indices):
        trajectory = np.sqrt(trace_mse[:, indices].mean(axis=1))
        opening = np.sqrt((peak_error[:, indices] ** 2).mean(axis=1))
        return trajectory, opening, np.hypot(trajectory, opening) / np.sqrt(2)

    trajectory, opening, score = errors(train)
    test_trace, test_peak, _ = errors(held_out)
    best = int(score.argmin())

    result = dict(
        asset=args.asset,
        **source,
        dt_s=DT,
        pulse_steps=args.pulse_steps,
        coast_seconds=args.coast_seconds,
        effort_unit=effort_unit,
        opening_unit=unit,
        viscous_unit=viscous_unit,
        efforts=args.efforts,
        fit_efforts=efforts[train].tolist(),
        held_out_efforts=efforts[held_out].tolist(),
        dry_friction=pairs[best, 0],
        viscous_friction=pairs[best, 1],
        trajectory_rmse=trajectory[best],
        peak_rmse=float(opening[best]),
        held_out_trajectory_rmse=test_trace[best],
        held_out_peak_rmse=float(test_peak[best]),
    )
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.output / "candidates.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            f"dry_{effort_unit}",
            f"viscous_{viscous_unit}",
            f"trajectory_RMSE_{unit}",
            f"peak_RMSE_{unit}",
            f"score_{unit}",
            f"held_out_trajectory_RMSE_{unit}",
            f"held_out_peak_RMSE_{unit}",
        ])
        for i in np.argsort(score):
            writer.writerow([*pairs[i], trajectory[i], opening[i], score[i], test_trace[i], test_peak[i]])
    with (args.output / "pulses.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            f"effort_{effort_unit}",
            f"impulse_{effort_unit}_s",
            "split",
            f"kit_peak_{unit}",
            f"ov_peak_{unit}",
            f"kit_final_{unit}",
            f"ov_final_{unit}",
        ])
        for i, pulse_effort in enumerate(efforts):
            split = "control" if i == 0 else "fit" if i in train else "held out"
            writer.writerow(
                [pulse_effort, impulse[i], split, ref_peak[i], peak[best, i], reference[-1, i], openings[-1, best, i]]
            )
    masks = {
        "No friction": np.all(pairs == 0, axis=1),
        "Dry only": (pairs[:, 0] > 0) & (pairs[:, 1] == 0),
        "Viscous only": (pairs[:, 0] == 0) & (pairs[:, 1] > 0),
        "Combined": np.all(pairs > 0, axis=1),
    }
    rows = []
    fig, ax = plt.subplots(layout="constrained")
    ax.plot(impulse, ref_peak, "ko-", label="Kit PhysX")
    for mode, mask in masks.items():
        indices = np.flatnonzero(mask)
        i = indices[score[indices].argmin()]
        ax.plot(impulse, peak[i], ".--", label=mode)
        rows.append(
            f"<tr><td>{mode}</td><td>{pairs[i, 0]:g}</td><td>{pairs[i, 1]:g}</td><td>{trajectory[i]:.3f}</td>"
            f"<td>{opening[i]:.3f}</td><td>{test_trace[i]:.3f}</td><td>{test_peak[i]:.3f}</td></tr>"
        )
    # Keep the zero-impulse control visible and space all positive pulse samples logarithmically.
    ax.set_xscale("symlog", linthresh=impulse[impulse > 0].min())
    ax.set(xlabel=f"Opening impulse ({effort_unit}·s)", ylabel=f"Maximum opening ({unit})")
    ax.legend()
    fig.savefig(args.output / "maximum-opening.png")
    plt.close(fig)
    fig, axes = plt.subplots(
        len(efforts), 1, figsize=(8, 1.6 * len(efforts)), sharex=True, sharey=True, layout="constrained"
    )
    for i, ax in enumerate(axes):
        ax.plot(time, reference[:, i], label="Kit PhysX")
        ax.plot(time, openings[:, best, i], "--", label="OVPhysX")
        ax.axvline(args.pulse_steps * DT, color="grey", linewidth=0.8)
        ax.set_ylabel(f"Opening ({unit})")
        ax.set_title(f"{efforts[i]:g} {effort_unit}")
    axes[0].set_ylim(0, source["max_opening"])
    axes[0].legend()
    axes[-1].set_xlabel("Time from closed position (s)")
    fig.savefig(args.output / "trajectories.png")
    plt.close(fig)
    (args.output / "report.html").write_text(
        f"""<!doctype html><meta charset="utf-8"><title>Joint friction calibration</title>
<style>body{{font:16px system-ui;max-width:960px;margin:2em auto}}td,th{{padding:.4em;text-align:right}}img{{max-width:100%}}</style>
<h1>{escape(args.asset)} · {escape(source['joint_path'])}</h1>
<p>Kit PhysX reference with authored joint friction {source['legacy_friction']:g}.
Best tested OVPhysX dry friction {pairs[best, 0]:g} {effort_unit} (equal static and dynamic), viscous friction {pairs[best, 1]:g} {viscous_unit}.</p>
<p>From closed, apply opening effort for {args.pulse_steps} steps at 120 Hz, then coast for {args.coast_seconds:g} s.
Rank by equally weighted mean squared trajectory and maximum-opening errors on alternating nonzero pulses.
The other nonzero pulses are held out. Peak and final positions are measured within this horizon.</p>
<table><tr><th>Model</th><th>Dry</th><th>Viscous</th><th>Fit trace RMSE ({unit})</th><th>Fit peak RMSE ({unit})</th>
<th>Held-out trace RMSE ({unit})</th><th>Held-out peak RMSE ({unit})</th></tr>{''.join(rows)}</table>
<h2>Maximum opening per pulse</h2><p>The impulse axis is logarithmic from the smallest positive pulse,
with a linear segment down to the zero-impulse control.</p>
<img src="maximum-opening.png" alt="Peak opening versus impulse">
<h2>Opening trajectories</h2><p>All panels show the full joint travel (0–{source['max_opening']:g} {unit}).</p>
<img src="trajectories.png" alt="Kit and fitted OVPhysX joint positions over time">
<p><a href="result.json">Selected coefficients</a> · <a href="candidates.csv">All candidates</a> ·
<a href="pulses.csv">Per-pulse results</a></p>"""
    )
    print(
        f"Best tested dry friction: {pairs[best, 0]:g} {effort_unit}; viscous friction:"
        f" {pairs[best, 1]:g} {viscous_unit}"
    )
    print(args.output / "report.html")


def main():
    args = parse_args()
    if args.worker:
        simulate(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    assert not any(args.output.iterdir()), f"Choose an empty output directory: {args.output}"
    # Kit PhysX and standalone OVPhysX must run in separate processes.
    for backend in ("kit", "ov"):
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--worker", backend], check=True)
    report(args)


if __name__ == "__main__":
    main()
