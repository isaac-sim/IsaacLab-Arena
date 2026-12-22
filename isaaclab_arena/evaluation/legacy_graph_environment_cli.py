# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build the environments of Runs whose ``environment.type`` names a graph-spec YAML."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from isaaclab_arena.environment_spec.arena_env_graph_spec import ArenaEnvGraphSpec
from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentCfg
from isaaclab_arena_environments.cli import ensure_environments_registered

if TYPE_CHECKING:
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.policy.policy_base import PolicyCfg

# TODO(cvolk, 2026-07-07): [typed-config-migration] Delete this module when graph-YAML environments have a
# typed configuration and factory.


@dataclass
class LegacyGraphEnvironmentCfg(ArenaEnvironmentCfg):
    """Environment config for graph-YAML environments

    The environment is stored as env_spec_path and the per-run overrides.
    """

    env_spec_path: str = ""
    """Graph-spec YAML path the environment was loaded from; serialized as the environment ``type``."""

    per_run_overrides: dict[str, str | None] = field(default_factory=dict)
    """Registry names for the overrides that the graph YAML declares under ``cli_override_specs``, keyed by the
    override's ``arg``, for example ``{"object": "dex_cube"}``. ``None`` keeps the authored asset."""


def build_arena_builder_from_legacy_graph(
    cfg: LegacyGraphEnvironmentCfg,
    environment_builder: ArenaEnvBuilderCfg,
    hydra_overrides: list[str],
    rebuild_index: int = 0,
    policy_cfg: PolicyCfg | None = None,
) -> ArenaEnvBuilder:
    """Build a graph-YAML environment with the Run's overrides applied.

    Args:
        cfg: Graph-spec environment selection and per-run overrides.
        environment_builder: Builder options for the environment.
        hydra_overrides: Variation overrides applied when the environment config is composed.
        policy_cfg: Config of the policy that will drive the environment, used by
            ``cameras.resolution_mode: policy_default`` to fit the embodiment cameras to the policy.
    """
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder

    arena_env = load_graph_spec_from_graph(cfg).to_arena_env(enable_cameras=cfg.enable_cameras)
    return ArenaEnvBuilder(
        arena_env,
        environment_builder,
        hydra_overrides=hydra_overrides,
        rebuild_index=rebuild_index,
        policy_cfg=policy_cfg,
    )


def load_graph_spec_from_graph(cfg: LegacyGraphEnvironmentCfg) -> ArenaEnvGraphSpec:
    """Load a Run's graph spec with its per-run overrides applied, as the environment is built from it."""
    # Graph specs may reference components registered by extension packages, so register first.
    ensure_environments_registered()
    graph_spec = ArenaEnvGraphSpec.from_yaml(cfg.env_spec_path)
    graph_spec.apply_registry_name_overrides(cfg.per_run_overrides)
    return graph_spec
