# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Typed configuration for compiling an Arena environment."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from isaaclab_arena.utils.camera_renderer import CameraRenderer
from isaaclab_arena.utils.physics_backend import PhysicsBackend


class CameraResolutionMode(str, Enum):
    """Which component decides the image size the embodiment cameras render."""

    EMBODIMENT_DEFAULT = "embodiment_default"
    """Keep every camera at the dimensions the embodiment's camera rig declares."""

    POLICY_DEFAULT = "policy_default"
    """Shrink every camera, keeping its aspect ratio, to fit inside the image size the policy declares."""

    def __str__(self) -> str:
        return self.value


@dataclass
class EmbodimentCamerasCfg:
    """Configure the image size and the renderer of the embodiment cameras."""

    resolution_mode: CameraResolutionMode = CameraResolutionMode.EMBODIMENT_DEFAULT
    """Which component decides the image size the embodiment cameras render.

    ``EMBODIMENT_DEFAULT`` keeps the dimensions the camera rig declares; ``POLICY_DEFAULT`` shrinks each
    camera, keeping its aspect ratio, to fit inside the image size the policy declares through
    ``PolicyBase.default_image_size``.
    """

    resolution_scale: float = 1.0
    """Multiplier on the policy's image size when ``resolution_mode`` is ``POLICY_DEFAULT``."""

    renderer: CameraRenderer = CameraRenderer.ISAAC_RTX
    """Which renderer draws the embodiment cameras.

    ``ISAAC_RTX`` renders through Kit. ``NEWTON_WARP`` renders with Newton's Warp ray tracer and requires tiled
    cameras with the same intrinsics in every environment.
    """

    def __post_init__(self) -> None:
        self.resolution_mode = CameraResolutionMode(self.resolution_mode)
        self.renderer = CameraRenderer(self.renderer)
        assert self.resolution_scale > 0, "cameras.resolution_scale must be greater than zero"
        assert (
            self.resolution_scale == 1.0 or self.resolution_mode == CameraResolutionMode.POLICY_DEFAULT
        ), "cameras.resolution_scale only applies when cameras.resolution_mode is POLICY_DEFAULT"


class EnvType(str, Enum):
    """Which kind of Isaac Lab environment the builder builds."""

    MANAGER_BASED = "manager_based"
    """A manager-based environment, whose managers compute the MDP's terms in Python on every step."""

    MDP2 = "mdp2"
    """An Isaac Lab MDP2 environment, ``MDP2RLEnv``, whose step replays as CUDA graphs.

    Experimental: the embodiment and the task must declare MDP2 terms, and Arena builds it on Newton only, although
    Isaac Lab also runs MDP2 on OvPhysX.
    """

    def __str__(self) -> str:
        return self.value


# TODO(cvolk, 2026-07-06): [typed-config-migration] Replace this flat legacy-CLI-shaped configuration with
# nested scene, placement, and physics configs once the typed run configuration
# owns configuration composition.
@dataclass
class ArenaEnvBuilderCfg:
    """Configure how Arena builds an Isaac Lab environment."""

    num_envs: int = 1
    env_spacing: float = 30.0
    seed: int = 42
    solve_relations: bool = True
    placement_seed: int | None = None
    resolve_on_reset: bool | None = None
    disable_fabric: bool = False
    mimic: bool = False
    env_type: EnvType = EnvType.MANAGER_BASED
    """Which kind of Isaac Lab environment to build: manager-based, or an experimental MDP2 environment.

    The policy runner and Experiment Runs support manager-based environments only. MDP2 builds do not call the
    environment's ``env_cfg_callback``.
    """
    presets: PhysicsBackend | None = None
    device: str = "cuda:0"
    language_instruction: str | None = None
    record_trajectories: bool = False
    """Whether to extend the recorder manager with per-step trajectory terms."""
    recorder_dataset_export_dir_path: str | None = None
    """If set, overrides the recorder manager's dataset export directory."""
    recorder_dataset_filename: str | None = None
    """If set, overrides the recorder manager's dataset filename."""

    recorded_variation_samples_path: str | None = None
    """Episode-result JSONL containing variation samples to replay; relative to the working directory."""

    cameras: EmbodimentCamerasCfg = field(default_factory=EmbodimentCamerasCfg)
    """Image size and renderer of the embodiment cameras."""

    visualizer: list[str] | None = None
    """Isaac Lab visualizers selected with --viz, or None to use the environment's declarations."""

    visualizer: list[str] | None = None
    """Isaac Lab visualizers selected with --viz, or None to use the environment's declarations."""

    env_cfg_override: dict[str, Any] = field(default_factory=dict)
    """Validated Isaac Lab config overrides applied after the environment's existing callback.
    An empty mapping leaves the environment config unchanged and supports Hydra's dictionary merging."""

    def __post_init__(self) -> None:
        assert self.num_envs > 0, "num_envs must be greater than zero"
        if self.presets is not None:
            self.presets = PhysicsBackend(self.presets)
        self.env_type = EnvType(self.env_type)
        assert not (self.mimic and self.env_type is EnvType.MDP2), "Mimic environments are manager-based, not MDP2"
