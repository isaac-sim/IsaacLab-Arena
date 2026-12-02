# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Test loading Arena Experiments at the evaluation boundary."""

import importlib
import re
import sys
import yaml
from pathlib import Path

import pytest

from isaaclab_arena.assets.registries import EnvironmentRegistry
from isaaclab_arena.evaluation import arena_experiment_config_loader, experiment_runner
from isaaclab_arena.evaluation.arena_experiment import ArenaExperimentCfg
from isaaclab_arena.evaluation.arena_experiment_config_loader import load_arena_experiment_from_config_file
from isaaclab_arena.evaluation.arena_run import ArenaRunCfg
from isaaclab_arena.evaluation.experiment_runner import _assert_camera_support_enabled
from isaaclab_arena.evaluation.legacy_graph_environment_cli import LegacyGraphEnvironmentCfg
from isaaclab_arena.hydra.typed_experiment_serializer import serialize_arena_experiment_to_yaml
from isaaclab_arena.policy.zero_action_policy import ZeroActionPolicyCfg
from isaaclab_arena.tests.test_environment_cfgs import _write_external_factory_module, _write_external_module
from isaaclab_arena.tests.utils.constants import TestConstants
from isaaclab_arena_environments.pick_and_place_maple_table_environment import PickAndPlaceMapleTableEnvironmentCfg

GETTING_STARTED_YAML_PATH = (
    Path(TestConstants.arena_environments_dir) / "experiment_configs" / "getting_started_experiment.yaml"
)
CAMERA_SENSITIVITY_YAML_PATH = (
    Path(TestConstants.arena_environments_dir)
    / "experiment_configs"
    / "droid_pnp_camera_sensitivity_openpi_experiment.yaml"
)


def _experiment_cfg(enable_cameras: bool = False) -> ArenaExperimentCfg:
    run_cfg = ArenaRunCfg(
        name="baseline",
        environment=PickAndPlaceMapleTableEnvironmentCfg(enable_cameras=enable_cameras),
        policy=ZeroActionPolicyCfg(),
    )
    return ArenaExperimentCfg(runs={run_cfg.name: run_cfg}, name="experiment")


def test_load_typed_yaml_experiment_applies_overrides_and_device(monkeypatch):
    monkeypatch.setattr(
        arena_experiment_config_loader,
        "_registered_environment_cfg_types",
        lambda: {"pick_and_place_maple_table": PickAndPlaceMapleTableEnvironmentCfg},
    )
    monkeypatch.setattr(
        arena_experiment_config_loader,
        "_resolve_policy_cfg_type_from_name_or_class_path",
        lambda policy_name_or_class_path: {"zero_action": ZeroActionPolicyCfg}[policy_name_or_class_path],
    )

    experiment_cfg = load_arena_experiment_from_config_file(
        GETTING_STARTED_YAML_PATH,
        device="cuda:1",
        overrides=["runs.baseline.environment.light_intensity=750.0"],
    )
    runs = experiment_cfg.runs

    assert isinstance(experiment_cfg, ArenaExperimentCfg)
    assert list(runs) == [
        "baseline",
        "swap_objects",
        "change_background_hdr",
        "parallel_envs",
    ]
    assert isinstance(runs["baseline"].environment, PickAndPlaceMapleTableEnvironmentCfg)
    assert runs["baseline"].environment.light_intensity == 750.0
    assert all(run.policy == ZeroActionPolicyCfg() for run in runs.values())
    assert all(run.environment_builder.device == "cuda:1" for run in runs.values())


def _patch_typed_loader_registries(monkeypatch):
    monkeypatch.setattr(
        arena_experiment_config_loader,
        "_registered_environment_cfg_types",
        lambda: {"pick_and_place_maple_table": PickAndPlaceMapleTableEnvironmentCfg},
    )
    monkeypatch.setattr(
        arena_experiment_config_loader,
        "_resolve_policy_cfg_type_from_name_or_class_path",
        lambda policy_name_or_class_path: {"zero_action": ZeroActionPolicyCfg}[policy_name_or_class_path],
    )


def test_name_defaults_to_the_yaml_stem(monkeypatch):
    _patch_typed_loader_registries(monkeypatch)

    experiment_cfg = load_arena_experiment_from_config_file(GETTING_STARTED_YAML_PATH, device="cuda:0")

    assert experiment_cfg.name == "getting_started_experiment"


def test_name_in_the_file_wins_over_the_stem(tmp_path, monkeypatch):
    _patch_typed_loader_registries(monkeypatch)
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(
        yaml.safe_dump({
            "name": "named-in-file",
            "runs": {
                "baseline": {
                    "environment": {"type": "pick_and_place_maple_table"},
                    "policy": {"type": "zero_action"},
                }
            },
        }),
        encoding="utf-8",
    )

    experiment_cfg = load_arena_experiment_from_config_file(config_path, device="cuda:0")

    assert experiment_cfg.name == "named-in-file"


def test_name_override_wins(monkeypatch):
    _patch_typed_loader_registries(monkeypatch)

    experiment_cfg = load_arena_experiment_from_config_file(
        GETTING_STARTED_YAML_PATH, device="cuda:0", overrides=["name=my-benchmark"]
    )

    assert experiment_cfg.name == "my-benchmark"


@pytest.mark.parametrize("name", [None, "", "two\nlines"])
def test_experiment_cfg_requires_a_non_empty_single_line_name(name):
    run_cfg = _experiment_cfg().runs["baseline"]

    with pytest.raises(AssertionError, match="name"):
        ArenaExperimentCfg(runs={"baseline": run_cfg}, name=name)


def test_load_typed_yaml_experiment_with_graph_spec_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(arena_experiment_config_loader, "_registered_environment_cfg_types", lambda: {})
    monkeypatch.setattr(
        arena_experiment_config_loader,
        "_resolve_policy_cfg_type_from_name_or_class_path",
        lambda policy_name_or_class_path: {"zero_action": ZeroActionPolicyCfg}[policy_name_or_class_path],
    )
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(
        """
runs:
  graph_run:
    environment:
      type: robolab/tasks/banana_in_bowl.yaml
      enable_cameras: true
      pick_up_object: banana
    policy:
      type: zero_action
    environment_builder:
      num_envs: 2
      language_instruction: Pick up the banana.
    rollout_limit:
      num_episodes: 4
""",
        encoding="utf-8",
    )

    experiment_cfg = load_arena_experiment_from_config_file(config_path, device="cuda:1")
    run = experiment_cfg.runs["graph_run"]

    assert isinstance(run.environment, LegacyGraphEnvironmentCfg)
    # Only environment values are stored (and later become CLI tokens at execution); the
    # environment_builder section stays typed and reaches the argparse path directly.
    assert run.environment.env_spec_path == "robolab/tasks/banana_in_bowl.yaml"
    assert run.environment.per_run_overrides == {"enable_cameras": True, "pick_up_object": "banana"}
    assert run.environment_builder.num_envs == 2
    assert run.environment_builder.device == "cuda:1"
    assert run.environment_builder.language_instruction == "Pick up the banana."
    assert run.rollout_limit.num_episodes == 4


def test_graph_spec_environment_serializes_to_reloadable_yaml(tmp_path, monkeypatch):
    monkeypatch.setattr(arena_experiment_config_loader, "_registered_environment_cfg_types", lambda: {})
    monkeypatch.setattr(
        arena_experiment_config_loader,
        "_resolve_policy_cfg_type_from_name_or_class_path",
        lambda policy_name_or_class_path: {"zero_action": ZeroActionPolicyCfg}[policy_name_or_class_path],
    )
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(
        """
runs:
  graph_run:
    environment:
      type: robolab/tasks/banana_in_bowl.yaml
      enable_cameras: true
      pick_up_object: banana
    policy:
      type: zero_action
    environment_builder:
      num_envs: 2
    rollout_limit:
      num_episodes: 4
""",
        encoding="utf-8",
    )
    experiment_cfg = load_arena_experiment_from_config_file(config_path, device="cuda:1")

    serialized_experiment = serialize_arena_experiment_to_yaml(experiment_cfg)
    serialized_values = yaml.safe_load(serialized_experiment)
    serialized_environment = serialized_values["runs"]["graph_run"]["environment"]
    assert serialized_environment == {
        "type": "robolab/tasks/banana_in_bowl.yaml",
        "enable_cameras": True,
        "pick_up_object": "banana",
    }

    serialized_path = tmp_path / "serialized_experiment.yaml"
    serialized_path.write_text(serialized_experiment, encoding="utf-8")
    assert load_arena_experiment_from_config_file(serialized_path, device="cuda:1") == experiment_cfg


def test_typed_graph_camera_run_requires_prelaunch_camera_flag():
    run_cfg = ArenaRunCfg(
        name="graph_run",
        environment=LegacyGraphEnvironmentCfg(
            env_spec_path="robolab/tasks/banana_in_bowl.yaml",
            enable_cameras=True,
        ),
        policy=ZeroActionPolicyCfg(),
    )
    experiment_cfg = ArenaExperimentCfg(runs={run_cfg.name: run_cfg}, name="experiment")

    with pytest.raises(AssertionError, match="enable environment cameras"):
        _assert_camera_support_enabled(experiment_cfg, enable_cameras=False)

    _assert_camera_support_enabled(experiment_cfg, enable_cameras=True)


def test_policy_config_type_resolves_from_dotted_class_path():
    policy_cfg_type = arena_experiment_config_loader._resolve_policy_cfg_type_from_name_or_class_path(
        "isaaclab_arena.policy.zero_action_policy.ZeroActionPolicy"
    )

    assert policy_cfg_type is ZeroActionPolicyCfg


def _write_experiment_selecting_environment_type(tmp_path: Path, environment_type: str) -> Path:
    """Write an Experiment whose Run 'selected' selects environment_type, after a Run with a built-in environment."""
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text(
        yaml.safe_dump({
            "runs": {
                "built_in": {
                    "environment": {"type": "pick_and_place_maple_table"},
                    "policy": {"type": "zero_action"},
                },
                "selected": {
                    "environment": {"type": environment_type, "object": "mug"},
                    "policy": {"type": "zero_action"},
                },
            }
        }),
        encoding="utf-8",
    )
    return config_path


def _assert_selected_run_cannot_resolve_environment_type(
    config_path: Path, environment_type: str, error_pattern: str
) -> BaseException:
    """Check that loading fails with an error naming Run 'selected', its environment type, and the cause.

    Returns:
        The raised error.
    """
    expected_message = (
        f"Run 'selected': could not resolve environment type '{re.escape(environment_type)}': .*{error_pattern}"
    )
    with pytest.raises(ValueError, match=expected_message) as raised_error:
        load_arena_experiment_from_config_file(config_path, device="cuda:0")
    return raised_error.value


@pytest.mark.parametrize("decorate", [True, False])
def test_environment_type_selects_an_external_factory_by_class_path(tmp_path, monkeypatch, decorate):
    """Import a factory that only the Experiment names, and build its config from the Run values."""
    environment_name = f"experiment_{'decorated' if decorate else 'undecorated'}_environment"
    module_name = f"{environment_name}_module"
    environment_class_path = _write_external_factory_module(
        tmp_path, monkeypatch, module_name, environment_name, decorate=decorate
    )
    config_path = _write_experiment_selecting_environment_type(tmp_path, environment_class_path)

    experiment_cfg = load_arena_experiment_from_config_file(config_path, device="cuda:0")

    external_module = sys.modules[module_name]
    assert experiment_cfg.runs["selected"].environment == external_module.ExternalEnvironmentCfg(object="mug")
    assert EnvironmentRegistry().get_component_by_name(environment_name) is external_module.ExternalEnvironment


@pytest.mark.parametrize(
    ("environment_type", "error_pattern"),
    [
        (
            "missing_environment",
            (
                "is neither an available environment name nor the class path module_path.ClassName of an environment"
                " factory. Available names: .*pick_and_place_maple_table"
            ),
        ),
        ("missing_package.environments.MissingEnvironment", "No module named 'missing_package'"),
        (
            "isaaclab_arena.utils.class_path.MissingEnvironment",
            r"isaaclab_arena\.utils\.class_path has no MissingEnvironment",
        ),
    ],
)
def test_unknown_environment_type_names_the_run(tmp_path, environment_type, error_pattern):
    config_path = _write_experiment_selecting_environment_type(tmp_path, environment_type)

    _assert_selected_run_cannot_resolve_environment_type(config_path, environment_type, error_pattern)


def test_environment_type_names_the_run_when_its_module_fails_to_import(tmp_path, monkeypatch):
    """Name the Run when the factory's module raises while it is imported, and keep that error as the cause."""
    _write_external_module(tmp_path, monkeypatch, "environment_module_failing_at_import", "undefined_helper()\n")
    environment_type = "environment_module_failing_at_import.ExternalEnvironment"
    config_path = _write_experiment_selecting_environment_type(tmp_path, environment_type)

    raised_error = _assert_selected_run_cannot_resolve_environment_type(
        config_path, environment_type, "name 'undefined_helper' is not defined"
    )

    chained_error_types = []
    chained_error = raised_error.__cause__
    while chained_error is not None:
        chained_error_types.append(type(chained_error))
        chained_error = chained_error.__cause__
    assert NameError in chained_error_types


def test_environment_type_rejects_a_factory_whose_name_is_taken(tmp_path, monkeypatch):
    environment_class_path = _write_external_factory_module(
        tmp_path, monkeypatch, "experiment_taken_name_environment_module", "kitchen_pick_and_place"
    )
    config_path = _write_experiment_selecting_environment_type(tmp_path, environment_class_path)

    _assert_selected_run_cannot_resolve_environment_type(
        config_path,
        environment_class_path,
        "uses the name 'kitchen_pick_and_place', which is taken by"
        r" isaaclab_arena_environments\.kitchen_pick_and_place_environment\.KitchenPickAndPlaceEnvironment",
    )


def test_external_environment_serializes_to_its_class_path(tmp_path, monkeypatch):
    """Save the factory's class path, which a new process can load before anything registers the factory's name."""
    environment_class_path = _write_external_factory_module(
        tmp_path, monkeypatch, "serialized_external_environment_module", "serialized_external_environment"
    )
    config_path = _write_experiment_selecting_environment_type(tmp_path, environment_class_path)
    experiment_cfg = load_arena_experiment_from_config_file(config_path, device="cuda:0")

    serialized_experiment = serialize_arena_experiment_to_yaml(experiment_cfg)

    serialized_runs = yaml.safe_load(serialized_experiment)["runs"]
    assert serialized_runs["built_in"]["environment"]["type"] == "pick_and_place_maple_table"
    assert serialized_runs["selected"]["environment"]["type"] == environment_class_path
    serialized_path = tmp_path / "serialized_experiment.yaml"
    serialized_path.write_text(serialized_experiment, encoding="utf-8")
    assert load_arena_experiment_from_config_file(serialized_path, device="cuda:0") == experiment_cfg


def test_serializer_rejects_a_nested_environment_factory(tmp_path, monkeypatch):
    """Stop instead of writing a class path that the loader cannot import."""
    _write_external_module(
        tmp_path,
        monkeypatch,
        "nested_environment_factory_module",
        """
        from dataclasses import dataclass

        from isaaclab_arena.assets.register import register_environment
        from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentCfg, ArenaEnvironmentFactory


        @dataclass
        class NestedEnvironmentCfg(ArenaEnvironmentCfg):
            pass


        class EnvironmentGroup:

            @register_environment
            class NestedEnvironment(ArenaEnvironmentFactory[NestedEnvironmentCfg]):
                name = "nested_environment_factory"

                def build(self, cfg):
                    raise NotImplementedError
        """,
    )
    nested_module = importlib.import_module("nested_environment_factory_module")
    run_cfg = ArenaRunCfg(name="nested", environment=nested_module.NestedEnvironmentCfg(), policy=ZeroActionPolicyCfg())
    experiment_cfg = ArenaExperimentCfg(runs={run_cfg.name: run_cfg}, name="experiment")

    with pytest.raises(
        AssertionError,
        match=(
            r"nested_environment_factory_module\.EnvironmentGroup\.NestedEnvironment cannot be imported as"
            r" 'nested_environment_factory_module\.NestedEnvironment'"
        ),
    ):
        serialize_arena_experiment_to_yaml(experiment_cfg)


def test_serializer_rejects_a_nested_policy(tmp_path, monkeypatch):
    """Stop instead of writing a policy class path that the loader cannot import."""
    _write_external_module(
        tmp_path,
        monkeypatch,
        "nested_policy_module",
        """
        from dataclasses import dataclass

        from isaaclab_arena.assets.register import register_policy
        from isaaclab_arena.policy.policy_base import PolicyBase, PolicyCfg


        @dataclass
        class NestedPolicyCfg(PolicyCfg):
            pass


        class PolicyGroup:

            @register_policy
            class NestedPolicy(PolicyBase[NestedPolicyCfg]):
                name = "nested_policy"

                def get_action(self, env, observation):
                    raise NotImplementedError
        """,
    )
    nested_module = importlib.import_module("nested_policy_module")
    run_cfg = ArenaRunCfg(
        name="nested", environment=PickAndPlaceMapleTableEnvironmentCfg(), policy=nested_module.NestedPolicyCfg()
    )
    experiment_cfg = ArenaExperimentCfg(runs={run_cfg.name: run_cfg}, name="experiment")

    with pytest.raises(
        AssertionError,
        match=(
            r"nested_policy_module\.PolicyGroup\.NestedPolicy cannot be imported as"
            r" 'nested_policy_module\.NestedPolicy'"
        ),
    ):
        serialize_arena_experiment_to_yaml(experiment_cfg)


def test_experiment_runner_loads_typed_experiment_after_simulation_starts(monkeypatch):
    simulation_is_running = False

    class _SimulationAppContext:
        def __init__(self, _args_cli):
            pass

        def __enter__(self):
            nonlocal simulation_is_running
            simulation_is_running = True

        def __exit__(self, _exception_type, _exception, _traceback):
            nonlocal simulation_is_running
            simulation_is_running = False

    def load_experiment_after_startup(*_args, **_kwargs):
        assert simulation_is_running
        return _experiment_cfg()

    monkeypatch.setattr(experiment_runner, "SimulationAppContext", _SimulationAppContext)
    monkeypatch.setattr(experiment_runner, "build_arena_experiment_cfg", load_experiment_after_startup)
    monkeypatch.setattr(experiment_runner, "list_variations", lambda _experiment: None)
    monkeypatch.setattr(
        "sys.argv",
        [
            "experiment_runner.py",
            "--experiment_config",
            str(GETTING_STARTED_YAML_PATH),
            "--list_variations",
        ],
    )

    experiment_runner.main()


def test_experiment_runner_rejects_a_run_without_a_type_before_simulation_starts(monkeypatch, tmp_path):
    class _SimulationAppContext:
        def __init__(self, _args_cli):
            pass

        def __enter__(self):
            raise AssertionError("SimulationApp must not start for an invalid Experiment")

        def __exit__(self, _exception_type, _exception, _traceback):
            pass

    monkeypatch.setattr(experiment_runner, "SimulationAppContext", _SimulationAppContext)
    # --record_camera_video enables cameras by itself, so the Experiment must still be read before startup.
    monkeypatch.setattr(
        "sys.argv",
        [
            "experiment_runner.py",
            "--record_camera_video",
            "--output_base_dir",
            str(tmp_path),
            "runs.smoke_test.rollout_limit.num_steps=200",
        ],
    )

    with pytest.raises(AssertionError, match=r"Run 'smoke_test': missing 'environment\.type'"):
        experiment_runner.main()
    assert not any(tmp_path.iterdir())


def test_camera_support_invariant_holds_for_composed_runs():
    experiment_cfg = _experiment_cfg(enable_cameras=True)

    with pytest.raises(AssertionError, match="AppLauncher started without camera support"):
        _assert_camera_support_enabled(experiment_cfg, enable_cameras=False)

    _assert_camera_support_enabled(experiment_cfg, enable_cameras=True)
    _assert_camera_support_enabled(_experiment_cfg(enable_cameras=False), enable_cameras=False)


QUICK_RUN_OVERRIDES = [
    "runs.quick.environment.type=pick_and_place_maple_table",
    "runs.quick.policy.type=zero_action",
]


@pytest.mark.parametrize(
    ("experiment_config_path", "overrides", "expected_enable_cameras"),
    [
        pytest.param(CAMERA_SENSITIVITY_YAML_PATH, [], True, id="file_enables"),
        pytest.param(GETTING_STARTED_YAML_PATH, [], False, id="file_disables"),
        pytest.param(
            GETTING_STARTED_YAML_PATH,
            ["runs.baseline.environment.enable_cameras=true"],
            True,
            id="run_override_enables",
        ),
        pytest.param(
            GETTING_STARTED_YAML_PATH, ["shared.environment.enable_cameras=true"], True, id="shared_override_enables"
        ),
        pytest.param(
            CAMERA_SENSITIVITY_YAML_PATH,
            ["runs.droid_pnp_camera_sensitivity_openpi.environment.enable_cameras=false"],
            False,
            id="run_override_disables",
        ),
        pytest.param(
            None,
            [*QUICK_RUN_OVERRIDES, "runs.quick.environment.enable_cameras=true"],
            True,
            id="command_line_enables",
        ),
        pytest.param(None, QUICK_RUN_OVERRIDES, False, id="command_line_default"),
    ],
)
def test_experiment_enables_camera_support_from_its_values(
    monkeypatch, experiment_config_path, overrides, expected_enable_cameras
):
    """An Experiment whose Runs enable cameras, in the file or by override, must not also need --enable_cameras."""
    launched_with_cameras = None

    class _SimulationAppContext:
        def __init__(self, args_cli):
            nonlocal launched_with_cameras
            launched_with_cameras = args_cli.enable_cameras

        def __enter__(self):
            pass

        def __exit__(self, _exception_type, _exception, _traceback):
            pass

    monkeypatch.setattr(experiment_runner, "SimulationAppContext", _SimulationAppContext)
    monkeypatch.setattr(
        experiment_runner,
        "build_arena_experiment_cfg",
        lambda *_args, **_kwargs: _experiment_cfg(enable_cameras=expected_enable_cameras),
    )
    monkeypatch.setattr(experiment_runner, "list_variations", lambda _experiment: None)
    config_arguments = [] if experiment_config_path is None else ["--experiment_config", str(experiment_config_path)]
    monkeypatch.setattr("sys.argv", ["experiment_runner.py", *config_arguments, "--list_variations", *overrides])

    experiment_runner.main()

    assert launched_with_cameras is expected_enable_cameras


def test_experiment_runner_rejects_nonempty_exact_output_before_starting_simulation(monkeypatch, tmp_path):
    exact_experiment_output_directory = tmp_path / "existing-experiment-output"
    exact_experiment_output_directory.mkdir()
    (exact_experiment_output_directory / "existing-result.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "experiment_runner.py",
            "--experiment_config",
            str(GETTING_STARTED_YAML_PATH),
            "--experiment_output_directory",
            str(exact_experiment_output_directory),
        ],
    )

    with pytest.raises(AssertionError, match="is not empty.*--output_base_dir"):
        experiment_runner.main()


@pytest.mark.parametrize("file_name", ["experiment.toml", "experiment.json"])
def test_unknown_experiment_config_file_type_is_rejected(tmp_path, file_name):
    config_path = tmp_path / file_name
    config_path.write_text("", encoding="utf-8")

    with pytest.raises(AssertionError, match="must be a YAML file"):
        load_arena_experiment_from_config_file(config_path, device="cpu")
