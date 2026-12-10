# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Test installed Arena plugins through Lab discovery and training in fresh processes."""

import os
import subprocess
from pathlib import Path

import pytest

from isaaclab_arena.tests.utils.constants import TestConstants

_REGISTER_ENVIRONMENT = """
from dataclasses import dataclass
from isaaclab_arena.assets.register import register_environment
from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentFactory
from isaaclab_arena_environments.lift_object_environment import LiftObjectEnvironmentCfg

@dataclass
class ExternalEnvironmentCfg(LiftObjectEnvironmentCfg):
    pass

@register_environment
class ExternalEnvironment(ArenaEnvironmentFactory[ExternalEnvironmentCfg]):
    name = "external_plugin_lift"

    def build(self, cfg):
        from isaaclab_arena_environments.lift_object_environment import LiftObjectEnvironment
        env = LiftObjectEnvironment().build(cfg)
        env.name = self.name
        return env
"""


def _install_environment_plugin(tmp_path: Path, module_source: str) -> dict[str, str]:
    """Write a plugin package with separate Arena and Lab entry points."""
    package = tmp_path / "external_test_environments"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "environments.py").write_text(module_source, encoding="utf-8")
    (package / "isaaclab_task_registration.py").write_text(
        "from isaaclab_arena.environments.isaaclab_interop import register_lab_task_placeholder\n\n"
        'register_lab_task_placeholder("external_plugin_lift")\n',
        encoding="utf-8",
    )
    dist_info = tmp_path / "external_test_environments-0.1.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: external-test-environments\nVersion: 0.1\n", encoding="utf-8"
    )
    (dist_info / "entry_points.txt").write_text(
        "[isaaclab_arena.plugins]\n"
        "external_test_environments = external_test_environments.environments\n\n"
        "[isaaclab.tasks]\n"
        "external_test_environments = external_test_environments.isaaclab_task_registration\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(tmp_path), env.get("PYTHONPATH")]))
    return env


def test_external_plugin_environment_discovery(tmp_path):
    source = "registration_calls = 0\n" + _REGISTER_ENVIRONMENT + "\nregistration_calls += 1\n"
    env = _install_environment_plugin(tmp_path, source)
    script = """
import gymnasium as gym
import sys
from isaaclab.cli import load_external_tasks
from isaaclab_tasks.utils.task_registration import TASK_REGISTRATION_CALLBACK_KEY
from isaaclab_arena.assets.registries import EnvironmentRegistry
from isaaclab_arena.evaluation.arena_experiment_config_loader import _registered_environment_cfg_types
from isaaclab_arena_environments.cli import ensure_environments_registered, import_external_environment_factory

load_external_tasks()
spec = gym.spec("external_plugin_lift")
load_external_tasks()
assert gym.spec("external_plugin_lift") is spec
assert spec.kwargs[TASK_REGISTRATION_CALLBACK_KEY].endswith(".environment_registration_callback")
assert not EnvironmentRegistry().is_registered(spec.id, ensure_loaded=False)
assert "pxr.Usd" not in sys.modules
assert "external_test_environments.environments" not in sys.modules
ensure_environments_registered()
from external_test_environments import environments as plugin
assert plugin.registration_calls == 1
factory = EnvironmentRegistry().get_component_by_name(spec.id)
cfg_type = _registered_environment_cfg_types()[factory.name]
assert cfg_type.__name__ == "ExternalEnvironmentCfg"
assert cfg_type().object == "dex_cube"
assert import_external_environment_factory("external_test_environments.environments.ExternalEnvironment") is factory
"""
    result = subprocess.run(
        [TestConstants.python_path, "-c", script], env=env, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "command",
    [
        ["-m", "isaaclab", "train", "--rl_library", "rsl_rl", "--task", "Isaac-Cartpole-Direct"],
        [
            f"{TestConstants.submodules_dir}/IsaacLab/scripts/tools/replay_demos.py",
            "--task=isaaclab_tasks:Isaac-Cartpole-Direct",
        ],
    ],
    ids=["native-train", "native-replay"],
)
def test_native_task_ignores_broken_arena_plugin(tmp_path, command):
    """Native Lab task setup must not import unrelated Arena plugins."""
    marker = tmp_path / "plugin_imported"
    source = (
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
        "raise RuntimeError('Unrelated Arena plugin failed to import')\n"
    )
    env = _install_environment_plugin(tmp_path, source)
    result = subprocess.run(
        [TestConstants.python_path, *command, "--help"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "preset selection:" in result.stdout
    assert not marker.exists()


@pytest.mark.with_subprocess
def test_external_plugin_environment_trains_through_lab_cli(tmp_path):
    env = _install_environment_plugin(tmp_path, _REGISTER_ENVIRONMENT)
    # Kit forks during startup. Limit OpenBLAS threads to avoid a race with worker teardown.
    env["OPENBLAS_NUM_THREADS"] = "1"
    log_dir = tmp_path / "training"
    result = subprocess.run(
        [
            TestConstants.python_path,
            "-m",
            "isaaclab",
            "train",
            "--rl_library",
            "rsl_rl",
            "--task",
            "external_plugin_lift",
            "--num_envs",
            "2",
            "--device",
            "cpu",
            "--viz",
            "none",
            "--max_iterations",
            "1",
            "--rl_training_mode",
            "agent.num_steps_per_env=4",
            "agent.algorithm.num_mini_batches=1",
            "agent.algorithm.num_learning_epochs=1",
            f"agent.experiment_name={log_dir}",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert list(log_dir.glob("*/model_*.pt")), result.stdout + result.stderr
