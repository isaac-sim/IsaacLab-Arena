# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for collecting the canonical Arena Experiment result."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from isaaclab_arena.assets.registries import EnvironmentRegistry, PolicyRegistry
from isaaclab_arena.environment_spec import arena_env_graph_yaml_loader
from isaaclab_arena.evaluation.arena_experiment_result import (
    ARENA_EXPERIMENT_RESULT_FILENAME,
    ArenaExperimentResult,
    build_arena_run_result_metadata,
)
from isaaclab_arena.utils import git_stamp as git_stamp_module
from isaaclab_arena.utils.git_stamp import GitStamp

START_TIMESTAMP_NS = 1792799000000000000
END_TIMESTAMP_NS = 1792800000000000000
EXPERIMENT_NAME = "pnp_benchmark"


def _metadata(
    environment_name: str,
    *,
    policy_variant: str = "pi05",
    status: str = "completed",
    tags: list[str] | None = None,
) -> dict:
    return {
        "environment": {
            "name": environment_name,
            "definition": f"environments/{environment_name}.yaml",
            "tags": tags or [],
        },
        "policy_variant": policy_variant,
        "status": status,
        "start_timestamp_ns": START_TIMESTAMP_NS,
        "end_timestamp_ns": END_TIMESTAMP_NS,
    }


def _write_jsonl(path: Path, records: list[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{json.dumps(record)}\n" for record in records), encoding="utf-8")


def test_collects_declared_runs_rebuilds_and_rank_files_without_changing_episode_objects(tmp_path):
    rank_zero_records = [
        {
            "env_id": 7,
            "episode_in_env": 3,
            "success": True,
            "custom": {"score": 0.75, "labels": ["kept", "raw"]},
        },
        {"anything": "is preserved", "nested": [{"value": None}]},
    ]
    rank_one_records = [{"rank": 1, "line": 1}]
    _write_jsonl(tmp_path / "completed/episode_results_rebuild1_rank1.jsonl", rank_one_records)
    _write_jsonl(tmp_path / "completed/episode_results_rebuild1_rank0.jsonl", rank_zero_records)
    _write_jsonl(tmp_path / "completed/nested/episode_results_rebuild0.jsonl", [{"rebuild": 0}])
    _write_jsonl(tmp_path / "completed/episode_results_rebuild2.jsonl", [])
    _write_jsonl(tmp_path / "failed/episode_results.jsonl", [{"partial": True}])
    _write_jsonl(tmp_path / "undeclared/episode_results.jsonl", [{"ignored": True}])

    result = ArenaExperimentResult.from_run_outputs(
        tmp_path,
        {
            "completed": _metadata("completed_task", tags=["pick_and_place"]),
            "failed": _metadata("failed_task", status="failed"),
        },
        GitStamp(git_sha="unknown", git_branch="unknown"),
        experiment_name=EXPERIMENT_NAME,
    )

    assert result.to_dict() == {
        "git_stamp": {"git_sha": "unknown", "git_branch": "unknown"},
        "experiment_name": EXPERIMENT_NAME,
        "runs": {
            "completed": {
                "environment": {
                    "name": "completed_task",
                    "definition": "environments/completed_task.yaml",
                    "tags": ["pick_and_place"],
                },
                "policy_variant": "pi05",
                "status": "completed",
                "start_timestamp_ns": START_TIMESTAMP_NS,
                "end_timestamp_ns": END_TIMESTAMP_NS,
                "rebuilds": [
                    {"index": 0, "episodes": [{"rebuild": 0}]},
                    {"index": 1, "episodes": [*rank_zero_records, *rank_one_records]},
                    {"index": 2, "episodes": []},
                ],
            },
            "failed": {
                "environment": {
                    "name": "failed_task",
                    "definition": "environments/failed_task.yaml",
                    "tags": [],
                },
                "policy_variant": "pi05",
                "status": "failed",
                "start_timestamp_ns": START_TIMESTAMP_NS,
                "end_timestamp_ns": END_TIMESTAMP_NS,
                "rebuilds": [{"index": 0, "episodes": [{"partial": True}]}],
            },
        },
    }

    result_path = result.write()
    assert result_path == tmp_path / ARENA_EXPERIMENT_RESULT_FILENAME
    assert json.loads(result_path.read_text(encoding="utf-8")) == result.to_dict()


def test_result_records_git_stamp_from_environment_outside_a_checkout(tmp_path, monkeypatch):
    monkeypatch.setenv("ARENA_GIT_SHA", "abc123")
    monkeypatch.setenv("ARENA_GIT_BRANCH", "main")
    monkeypatch.setattr(git_stamp_module, "ARENA_CHECKOUT_DIRECTORY", tmp_path / "installed_package")

    result = ArenaExperimentResult.from_run_outputs(
        tmp_path, {"run": _metadata("task", status="failed")}, experiment_name=EXPERIMENT_NAME
    )

    assert result.to_dict()["git_stamp"] == {"git_sha": "abc123", "git_branch": "main"}


@pytest.mark.parametrize("value", [None, "", "unknown", "abc123"])
def test_git_stamp_is_read_from_the_arena_checkout_when_arena_runs_from_one(tmp_path, monkeypatch, value):
    _set_git_stamp_environment(monkeypatch, value)
    checkout_directory = tmp_path / "checkout"
    commit_sha = _make_git_checkout(checkout_directory, branch="feature")
    monkeypatch.setattr(git_stamp_module, "ARENA_CHECKOUT_DIRECTORY", checkout_directory)

    result = ArenaExperimentResult.from_run_outputs(
        tmp_path, {"run": _metadata("task", status="failed")}, experiment_name=EXPERIMENT_NAME
    )

    assert result.to_dict()["git_stamp"] == {"git_sha": commit_sha, "git_branch": "feature"}


def test_git_stamp_is_unknown_for_an_installed_package_inside_another_repository(tmp_path, monkeypatch):
    _set_git_stamp_environment(monkeypatch, None)
    enclosing_repository_directory = tmp_path / "enclosing_repository"
    _make_git_checkout(enclosing_repository_directory, branch="other")
    installed_package_directory = enclosing_repository_directory / ".venv" / "site-packages"
    installed_package_directory.mkdir(parents=True)
    monkeypatch.setattr(git_stamp_module, "ARENA_CHECKOUT_DIRECTORY", installed_package_directory)

    assert GitStamp.current() == GitStamp(git_sha="unknown", git_branch="unknown")


def _set_git_stamp_environment(monkeypatch, value: str | None) -> None:
    for variable in ("ARENA_GIT_SHA", "ARENA_GIT_BRANCH"):
        if value is None:
            monkeypatch.delenv(variable, raising=False)
        else:
            monkeypatch.setenv(variable, value)


def _make_git_checkout(checkout_directory: Path, branch: str) -> str:
    """Create a git repository with one commit on ``branch`` and return the commit SHA."""
    subprocess.run(["git", "init", "-q", "-b", branch, str(checkout_directory)], check=True)
    git_in_checkout = ["git", "-C", str(checkout_directory)]
    commit_identity = ["-c", "user.name=Arena", "-c", "user.email=arena@example.com", "-c", "commit.gpgsign=false"]
    subprocess.run([*git_in_checkout, *commit_identity, "commit", "-q", "--allow-empty", "-m", "Initial"], check=True)
    rev_parse = subprocess.run([*git_in_checkout, "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    return rev_parse.stdout.strip()


def test_result_records_given_git_stamp(tmp_path):
    git_stamp = GitStamp(git_sha="abc123-dirty", git_branch="feature")

    result = ArenaExperimentResult.from_run_outputs(
        tmp_path, {"run": _metadata("task", status="failed")}, git_stamp, experiment_name=EXPERIMENT_NAME
    )

    assert result.to_dict()["git_stamp"] == {"git_sha": "abc123-dirty", "git_branch": "feature"}
    assert GitStamp.from_dict(result.to_dict()["git_stamp"]) == git_stamp


@pytest.mark.parametrize(
    "git_stamp",
    [
        {"git_sha": "abc123"},
        {"git_sha": "abc123", "git_branch": "main", "extra": "x"},
    ],
)
def test_git_stamp_rejects_unexpected_keys(git_stamp):
    with pytest.raises(AssertionError, match="git stamp"):
        GitStamp.from_dict(git_stamp)


def test_run_metadata_requires_integer_start_timestamp(tmp_path):
    metadata = _metadata("task", status="failed")
    metadata["start_timestamp_ns"] = "1792799000000000000"

    with pytest.raises(AssertionError, match="start_timestamp_ns for Run 'run' must be an int"):
        ArenaExperimentResult.from_run_outputs(tmp_path, {"run": metadata}, experiment_name=EXPERIMENT_NAME)


def test_run_metadata_requires_integer_end_timestamp(tmp_path):
    metadata = _metadata("task", status="failed")
    metadata["end_timestamp_ns"] = "1792800000000000000"

    with pytest.raises(AssertionError, match="end_timestamp_ns for Run 'run' must be an int"):
        ArenaExperimentResult.from_run_outputs(tmp_path, {"run": metadata}, experiment_name=EXPERIMENT_NAME)


def test_failed_runs_may_have_empty_or_missing_output_directories(tmp_path):
    (tmp_path / "empty").mkdir()

    result = ArenaExperimentResult.from_run_outputs(
        tmp_path,
        {
            "empty": _metadata("task", status="failed"),
            "missing": _metadata("task", status="failed"),
        },
        experiment_name=EXPERIMENT_NAME,
    )

    assert result.to_dict()["runs"]["empty"]["rebuilds"] == []
    assert result.to_dict()["runs"]["missing"]["rebuilds"] == []


def test_completed_run_requires_an_output_directory(tmp_path):
    with pytest.raises(AssertionError, match="completed Run 'missing' is missing its output directory"):
        ArenaExperimentResult.from_run_outputs(
            tmp_path, {"missing": _metadata("task")}, experiment_name=EXPERIMENT_NAME
        )


def test_malformed_and_nonobject_jsonl_records_fail_collection(tmp_path):
    run_output_directory = tmp_path / "run"
    run_output_directory.mkdir()
    (run_output_directory / "episode_results.jsonl").write_text(
        '{"valid": true}\n{bad json\n[1, 2, 3]\n',
        encoding="utf-8",
    )

    with pytest.raises(AssertionError) as error:
        ArenaExperimentResult.from_run_outputs(tmp_path, {"run": _metadata("task")}, experiment_name=EXPERIMENT_NAME)

    assert "run/episode_results.jsonl: line 2: invalid JSON" in str(error.value)
    assert "run/episode_results.jsonl: line 3: expected a JSON object" in str(error.value)


@pytest.mark.parametrize("run_name", ["", " ", "../outside", "nested/run", "nested\\run", ".", "C:run"])
def test_rejects_unsafe_run_paths(tmp_path, run_name):
    with pytest.raises(AssertionError):
        ArenaExperimentResult.from_run_outputs(
            tmp_path, {run_name: _metadata("task", status="failed")}, experiment_name=EXPERIMENT_NAME
        )


@dataclass
class _EnvironmentCfg:
    pass


@dataclass
class _GraphEnvironmentCfg:
    env_spec_path: str


@dataclass
class _PolicyCfg:
    policy_variant: object = None


@dataclass
class _RunCfg:
    environment: object
    policy: object


def test_builds_graph_environment_metadata_and_preserves_an_explicit_policy_variant(monkeypatch):
    monkeypatch.setattr(
        arena_env_graph_yaml_loader,
        "load_env_graph_spec_dict",
        lambda path: {"env_name": "banana_in_bowl", "tags": ["pick_and_place"]},
    )
    run_cfg = _RunCfg(
        environment=_GraphEnvironmentCfg("configs/../tasks/banana_in_bowl.yaml"),
        policy=_PolicyCfg(policy_variant="Pi0.5-Exact"),
    )

    assert build_arena_run_result_metadata(run_cfg) == {
        "environment": {
            "name": "banana_in_bowl",
            "definition": "configs/../tasks/banana_in_bowl.yaml",
            "tags": ["pick_and_place"],
        },
        "policy_variant": "Pi0.5-Exact",
    }


def test_records_empty_tags_for_a_graph_environment_without_tags(monkeypatch):
    monkeypatch.setattr(arena_env_graph_yaml_loader, "load_env_graph_spec_dict", lambda path: {"env_name": "untagged"})
    run_cfg = _RunCfg(environment=_GraphEnvironmentCfg("untagged.yaml"), policy=_PolicyCfg(policy_variant="pi05"))

    assert build_arena_run_result_metadata(run_cfg)["environment"]["tags"] == []


def test_builds_registered_environment_and_policy_metadata(monkeypatch):
    class _EnvironmentFactory:
        name = "registered_environment"
        tags = ("open_door",)

    class _Policy:
        name = "registered_policy"

    monkeypatch.setattr(
        EnvironmentRegistry,
        "get_factory_type_for_cfg",
        lambda registry, environment_cfg: _EnvironmentFactory,
    )
    monkeypatch.setattr(
        PolicyRegistry,
        "get_policy_type_for_cfg",
        lambda registry, policy_cfg: _Policy,
    )

    assert build_arena_run_result_metadata(_RunCfg(_EnvironmentCfg(), _PolicyCfg())) == {
        "environment": {
            "name": "registered_environment",
            "definition": "registered_environment",
            "tags": ["open_door"],
        },
        "policy_variant": "registered_policy",
    }


def _write_result(output_dir: Path, runs: dict, **extra) -> None:
    result = {
        "git_stamp": {"git_sha": "abc1234", "git_branch": "main"},
        "experiment_name": EXPERIMENT_NAME,
        "runs": runs,
        **extra,
    }
    (output_dir / ARENA_EXPERIMENT_RESULT_FILENAME).write_text(json.dumps(result), encoding="utf-8")


def _run(status: str = "completed", end_timestamp_ns: int = END_TIMESTAMP_NS) -> dict:
    return {**_metadata("env", status=status), "end_timestamp_ns": end_timestamp_ns, "rebuilds": []}


def test_from_experiment_output_rejects_missing_end_timestamp(tmp_path):
    run = _run()
    del run["end_timestamp_ns"]
    _write_result(tmp_path, {"run_a": run})

    with pytest.raises(AssertionError, match="no integer end_timestamp_ns"):
        ArenaExperimentResult.from_experiment_output(tmp_path)


def test_from_experiment_output_rejects_missing_git_stamp(tmp_path):
    result = {"experiment_name": EXPERIMENT_NAME, "runs": {"run_a": _run()}}
    (tmp_path / ARENA_EXPERIMENT_RESULT_FILENAME).write_text(json.dumps(result), encoding="utf-8")

    with pytest.raises(AssertionError, match="no git stamp"):
        ArenaExperimentResult.from_experiment_output(tmp_path)


def test_from_experiment_output_rejects_no_runs(tmp_path):
    _write_result(tmp_path, {})

    with pytest.raises(AssertionError, match="runs must not be empty"):
        ArenaExperimentResult.from_experiment_output(tmp_path)


def test_latest_run_end_timestamp_ns_is_the_maximum(tmp_path):
    _write_result(tmp_path, {"run_a": _run(end_timestamp_ns=5), "run_b": _run(end_timestamp_ns=9)})

    assert ArenaExperimentResult.from_experiment_output(tmp_path).latest_run_end_timestamp_ns == 9


def test_all_runs_completed_is_false_with_one_failed_run(tmp_path):
    _write_result(tmp_path, {"run_a": _run(), "run_b": _run(status="failed")})
    assert not ArenaExperimentResult.from_experiment_output(tmp_path).all_runs_completed

    _write_result(tmp_path, {"run_a": _run()})
    assert ArenaExperimentResult.from_experiment_output(tmp_path).all_runs_completed


def test_from_experiment_output_builds_git_stamp_from_result(tmp_path):
    _write_result(tmp_path, {"run_a": _run()})

    assert ArenaExperimentResult.from_experiment_output(tmp_path).git_stamp == GitStamp(
        git_sha="abc1234", git_branch="main"
    )


def test_result_round_trip_keeps_experiment_name(tmp_path):
    ArenaExperimentResult.from_run_outputs(
        tmp_path, {"run": _metadata("task", status="failed")}, experiment_name=EXPERIMENT_NAME
    ).write()

    result = ArenaExperimentResult.from_experiment_output(tmp_path)

    assert result.experiment_name == EXPERIMENT_NAME
    assert result.to_dict()["experiment_name"] == EXPERIMENT_NAME


@pytest.mark.parametrize("experiment_name", ["", "a\nb", None, 3])
def test_result_rejects_invalid_experiment_name(tmp_path, experiment_name):
    with pytest.raises(AssertionError, match="experiment_name"):
        ArenaExperimentResult.from_run_outputs(
            tmp_path, {"run": _metadata("task", status="failed")}, experiment_name=experiment_name
        )


@pytest.mark.parametrize("experiment_name", ["", "a\nb", 3])
def test_from_experiment_output_rejects_invalid_experiment_name(tmp_path, experiment_name):
    _write_result(tmp_path, {"run_a": _run()}, experiment_name=experiment_name)

    with pytest.raises(AssertionError, match="experiment_name"):
        ArenaExperimentResult.from_experiment_output(tmp_path)


def test_from_experiment_output_rejects_missing_experiment_name(tmp_path):
    result = {"git_stamp": {"git_sha": "abc1234", "git_branch": "main"}, "runs": {"run_a": _run()}}
    (tmp_path / ARENA_EXPERIMENT_RESULT_FILENAME).write_text(json.dumps(result), encoding="utf-8")

    with pytest.raises(AssertionError, match="no experiment_name"):
        ArenaExperimentResult.from_experiment_output(tmp_path)


def test_from_experiment_output_rejects_missing_runs(tmp_path):
    result = {"git_stamp": {"git_sha": "abc1234", "git_branch": "main"}, "experiment_name": EXPERIMENT_NAME}
    (tmp_path / ARENA_EXPERIMENT_RESULT_FILENAME).write_text(json.dumps(result), encoding="utf-8")

    with pytest.raises(AssertionError, match="has no runs"):
        ArenaExperimentResult.from_experiment_output(tmp_path)


def test_result_and_run_status_modules_import_without_torch_or_isaaclab():
    """Import the modules the OSMO collector and KPI exporters use in a fresh process."""
    code = (
        "import sys\n"
        "import isaaclab_arena.evaluation.arena_experiment_result\n"
        "import isaaclab_arena.evaluation.run_status\n"
        "import isaaclab_arena.utils.string_checks\n"
        "print(sorted(name for name in ('torch', 'isaaclab', 'isaacsim') if name in sys.modules))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=Path(__file__).resolve().parents[2],
        timeout=120,
    )

    assert result.stdout.splitlines()[-1] == "[]"
