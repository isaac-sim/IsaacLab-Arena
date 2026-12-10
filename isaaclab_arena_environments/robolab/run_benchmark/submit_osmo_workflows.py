# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Submit the robolab benchmark to OSMO as one Experiment, with a pi0 and a GR00T Run per robolab task.

Each Run is named ``<task>_<policy>``, so ``isaaclab_arena.visualization.plot_success_rates --policies pi0 gr00t``
can plot the downloaded Experiment output.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import tempfile
import yaml
from datetime import datetime
from pathlib import Path
from typing import Any

POLICIES = ("pi0", "gr00t")
NUM_ENVS_BY_POLICY = {
    "pi0": 10,
    "gr00t": 6,
}
GR00T_POLICY_CONFIG_YAML_PATH = (
    "isaaclab_arena_policies/isaaclab_arena_gr00t/policy/config/droid_manip_gr00t_closedloop_config.yaml"
)
POLICY_CFG_BY_POLICY = {
    "pi0": {"type": "isaaclab_arena_openpi.policy.pi0_remote_policy.Pi0RemotePolicy"},
    "gr00t": {
        "type": "isaaclab_arena_gr00t.policy.gr00t_remote_closedloop_policy.Gr00tRemoteClosedloopPolicy",
        "policy_config_yaml_path": GR00T_POLICY_CONFIG_YAML_PATH,
    },
}
VARIATIONS = {
    "light": {
        "hdr_image": {
            "enabled": True,
            "sampler_cfg": {"choices": ["home_office_robolab"]},
        },
    },
    "droid_abs_joint_pos": {
        "camera_extrinsics_wrist_camera": {
            "enabled": True,
            "sampler_cfg": {
                "low": [-0.05, -0.05, -0.05],
                "high": [0.05, 0.05, 0.05],
            },
        },
    },
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _num_robolab_environments(value: str) -> int:
    num_environments = int(value)
    if num_environments == -1 or num_environments > 0:
        return num_environments
    raise argparse.ArgumentTypeError("must be -1 to submit all robolab environments, or a positive integer")


def get_robolab_task_paths(num_environments: int) -> list[Path]:
    """Return the first ``num_environments`` robolab task YAMLs in sorted order, or all of them for -1."""
    robolab_dir = Path(__file__).resolve().parents[1]
    robolab_task_paths = sorted(robolab_dir.glob("tasks/*.yaml"))
    if num_environments == -1:
        return robolab_task_paths
    return robolab_task_paths[:num_environments]


def _repo_relative(path: Path) -> str:
    return path.resolve().relative_to(_repo_root()).as_posix()


def _run_id() -> str:
    """Return the reverse datetime (year first) that names the submitted workflow."""
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def build_robolab_experiment(task_paths: list[Path], num_episodes: int, experiment_name: str) -> dict[str, Any]:
    """Build the Experiment Definition with one Run per robolab task and policy, named ``<task>_<policy>``.

    Args:
        task_paths: Robolab task YAMLs to evaluate.
        num_episodes: Episodes to evaluate in each Run.
        experiment_name: Name of the Experiment.

    Returns:
        The Experiment Definition as YAML-ready values.
    """
    runs = {}
    for task_path in task_paths:
        for policy in POLICIES:
            runs[f"{task_path.stem}_{policy}"] = {
                "environment": {"type": _repo_relative(task_path)},
                "policy": dict(POLICY_CFG_BY_POLICY[policy]),
                "environment_builder": {"num_envs": NUM_ENVS_BY_POLICY[policy]},
            }
    return {
        "name": experiment_name,
        "shared": {
            "environment": {"enable_cameras": True},
            "rollout_limit": {"num_episodes": num_episodes},
            "variations": VARIATIONS,
        },
        "runs": runs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--num_robolab_environments",
        type=_num_robolab_environments,
        default=2,
        help="Number of sorted robolab YAMLs to submit. Use -1 to submit all robolab environments.",
    )
    parser.add_argument("--num_episodes", type=int, default=100, help="Number of episodes to evaluate per Run")
    parser.add_argument("--workflow_name_prefix", default="robolab", help="Prefix of the OSMO workflow name")
    parser.add_argument("--dry-run", action="store_true", help="Render the workflow without submitting it")
    args = parser.parse_args()

    task_paths = get_robolab_task_paths(args.num_robolab_environments)
    if len(task_paths) < args.num_robolab_environments:
        print(f"Expected {args.num_robolab_environments} robolab YAMLs, found {len(task_paths)}.", file=sys.stderr)
        return 1

    workflow_name = f"{args.workflow_name_prefix}-{_run_id()}"
    experiment = build_robolab_experiment(task_paths, args.num_episodes, experiment_name=workflow_name)
    with tempfile.TemporaryDirectory(prefix="robolab_experiment_") as experiment_directory:
        experiment_path = Path(experiment_directory) / f"{workflow_name}.yaml"
        experiment_path.write_text(yaml.safe_dump(experiment, sort_keys=False), encoding="utf-8")
        command = [
            sys.executable,
            "-m",
            "osmo.submit_arena_experiment",
            "--experiment_cfg",
            str(experiment_path),
            f"osmo.workflow_name={workflow_name}",
            "experiment_runner.record_camera_video=true",
        ]
        if args.dry_run:
            command.append("--dry_run")
        print(f"\n$ {shlex.join(command)}", flush=True)
        # osmo is not an installed package, so it is importable only from the repository root.
        return subprocess.run(command, cwd=_repo_root()).returncode


if __name__ == "__main__":
    raise SystemExit(main())
