# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Test how a Run's graph-spec environment is built from its config."""

from pathlib import Path

from isaaclab_arena.environment_spec.arena_env_graph_spec import ArenaEnvGraphSpec
from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
from isaaclab_arena.evaluation import legacy_graph_environment_cli
from isaaclab_arena.evaluation.legacy_graph_environment_cli import LegacyGraphEnvironmentCfg
from isaaclab_arena.policy.zero_action_policy import ZeroActionPolicyCfg
from isaaclab_arena.tests.utils.constants import TestConstants


def test_graph_environment_builder_applies_the_run_overrides(monkeypatch):
    graph_path = Path(TestConstants.test_data_dir) / "pick_and_place_maple_table_env_graph.yaml"
    # The YAML loader builds this from a Run's environment section {type: <graph path>, enable_cameras: true,
    # object: box}.
    environment_cfg = LegacyGraphEnvironmentCfg(
        env_spec_path=str(graph_path), enable_cameras=True, per_run_overrides={"object": "box"}
    )
    environment_builder_cfg = ArenaEnvBuilderCfg()
    policy_cfg = ZeroActionPolicyCfg()
    hydra_overrides = ["light.intensity.enabled=true"]
    expected_arena_env = object()
    expected_builder = object()
    captured = {}

    def to_arena_env(graph_spec, enable_cameras=False):
        captured["graph_spec"] = graph_spec
        captured["enable_cameras"] = enable_cameras
        return expected_arena_env

    monkeypatch.setattr(ArenaEnvGraphSpec, "to_arena_env", to_arena_env)

    def get_builder(arena_env, builder_cfg, hydra_overrides, rebuild_index, policy_cfg):
        captured["arena_env"] = arena_env
        captured["builder_cfg"] = builder_cfg
        captured["hydra_overrides"] = hydra_overrides
        captured["rebuild_index"] = rebuild_index
        captured["policy_cfg"] = policy_cfg
        return expected_builder

    # Patched by name so ArenaEnvBuilder is imported when the test runs rather than at
    # collection, which would pull Isaac Lab modules in before SimulationApp starts.
    monkeypatch.setattr("isaaclab_arena.environments.arena_env_builder.ArenaEnvBuilder", get_builder)

    builder = legacy_graph_environment_cli.build_arena_builder_from_legacy_graph(
        environment_cfg,
        environment_builder=environment_builder_cfg,
        hydra_overrides=hydra_overrides,
        rebuild_index=1,
        policy_cfg=policy_cfg,
    )

    assert builder is expected_builder
    graph_spec = captured["graph_spec"]
    object_override = next(override for override in graph_spec.cli_override_specs if override.arg == "object")
    overridden_object = next(asset for asset in graph_spec.objects if asset.id == object_override.target_node_id)
    assert overridden_object.registry_name == "box"
    assert captured["enable_cameras"] is True
    assert captured["builder_cfg"] is environment_builder_cfg
    assert captured["arena_env"] is expected_arena_env
    assert captured["hydra_overrides"] == hydra_overrides
    assert captured["rebuild_index"] == 1
    assert captured["policy_cfg"] is policy_cfg
