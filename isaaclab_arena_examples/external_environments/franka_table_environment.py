# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Example of an environment defined outside Arena, with its own task, embodiment and episode recorder terms.

Like the built-in environments, the environment is a config dataclass plus a factory with ``build(cfg)``. The task,
embodiment and environment register themselves when the module is imported. When a package declares this module as an
``isaaclab_arena.plugins`` entry point, every runner finds the environment by its name, ``my_package_franka_table``,
and its config fields become Run fields::

    python isaaclab_arena/evaluation/experiment_runner.py \\
        runs.franka_table.environment.type=my_package_franka_table \\
        runs.franka_table.environment.object=cracker_box \\
        runs.franka_table.policy.type=zero_action \\
        runs.franka_table.rollout_limit.num_steps=50

The name starts with ``my_package``, the package the docs copy this file into, so that it does not clash with an
environment from another package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from isaaclab.envs.common import ViewerCfg

from isaaclab_arena.assets.register import register_asset, register_environment, register_task
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.embodiments.franka.franka import FrankaIKEmbodiment
from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentCfg, ArenaEnvironmentFactory
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderTermCfg
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena.terms.episode_recorders import ObjectPeakSpeed

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment

# ---------------------------------------------------------------------------
# Custom task
# ---------------------------------------------------------------------------


@register_task
class SuccessAfterNStepsTask(TaskBase):
    """Minimal task: the episode succeeds after a fixed number of steps."""

    def __init__(
        self, num_steps_for_success: int = 50, episode_length_s: float = 10.0, task_description: str | None = None
    ):
        super().__init__(
            episode_length_s=episode_length_s,
            task_description=task_description or f"Succeed after {num_steps_for_success} steps",
        )
        self.num_steps_for_success = num_steps_for_success

    def get_scene_cfg(self):
        return None

    def get_termination_cfg(self) -> TaskTerminationCfg:
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[
                CompletionCriteria(
                    name="reach_step_count",
                    predicate_sequence=[self.has_reached_step_count],
                )
            ],
        )

    def has_reached_step_count(self, env):
        """Check whether each episode has reached the requested number of steps."""
        return env.episode_length_buf >= self.num_steps_for_success

    def get_events_cfg(self):
        return None

    def get_mimic_env_cfg(self, arm_mode: ArmMode):
        raise NotImplementedError

    def get_viewer_cfg(self) -> ViewerCfg:
        return ViewerCfg(eye=(-1.5, -1.5, 1.5), lookat=(0.0, 0.0, 0.5))


# ---------------------------------------------------------------------------
# Custom embodiment
# ---------------------------------------------------------------------------


@register_asset
class SoftFrankaIKEmbodiment(FrankaIKEmbodiment):
    """Franka IK embodiment with halved joint PD gains for more compliant behaviour.

    The standard ``franka_ik`` uses stiffness 400 / damping 80 on its shoulder
    and forearm actuator groups. This variant halves both, which is useful for
    contact-rich or force-sensitive tasks.
    """

    registry_name = "franka_ik_soft"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for actuator_name in ("panda_shoulder", "panda_forearm"):
            actuator = self.scene_config.robot.actuators[actuator_name]
            actuator.stiffness = 200.0
            actuator.damping = 40.0


# ---------------------------------------------------------------------------
# Custom episode recorder terms
# ---------------------------------------------------------------------------


def record_object_final_height(env, env_id: int, object_name: str) -> float:
    """Records the height [m] of an object when the episode ends."""
    return float(env.arena_world.get_pose_w(object_name)[env_id, 2])


# ---------------------------------------------------------------------------
# External environment
# ---------------------------------------------------------------------------


@dataclass
class ExternalFrankaTableEnvironmentCfg(ArenaEnvironmentCfg):
    """Configure the external Franka table environment."""

    object: str = "cracker_box"
    """Registered name of the object placed on the table."""


@register_environment
class ExternalFrankaTableEnvironment(ArenaEnvironmentFactory[ExternalFrankaTableEnvironmentCfg]):

    name: str = "my_package_franka_table"

    def build(self, cfg: ExternalFrankaTableEnvironmentCfg) -> IsaacLabArenaEnvironment:
        """Build the environment from its config."""
        from isaaclab_arena.assets.object_reference import ObjectReference
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
        from isaaclab_arena.relations.relations import IsAnchor, On
        from isaaclab_arena.scene.scene import Scene

        # Grab some assets from the registry. franka_ik_soft is the custom embodiment defined in this file.
        background = self.asset_registry.get_asset_by_name("maple_table_robolab")()
        light = self.asset_registry.get_asset_by_name("light")()
        pick_up_object = self.asset_registry.get_asset_by_name(cfg.object)()
        embodiment = self.asset_registry.get_asset_by_name("franka_ik_soft")(enable_cameras=cfg.enable_cameras)

        # Position the assets
        table_reference = ObjectReference(
            name="table",
            prim_path="{ENV_REGEX_NS}/maple_table_robolab/table",
            parent_asset=background,
        )
        table_reference.add_relation(IsAnchor())
        pick_up_object.add_relation(On(table_reference))

        # Build the scene and the custom task. The task counts every episode that runs 50 steps as a success,
        # so replace it with your own task, or NoTask, in your own environment.
        scene = Scene(assets=[background, table_reference, pick_up_object, light])
        task = SuccessAfterNStepsTask(
            num_steps_for_success=50,
            episode_length_s=10.0,
        )

        # Create the environment with the custom episode recorder terms
        return IsaacLabArenaEnvironment(
            name=self.name,
            embodiment=embodiment,
            scene=scene,
            task=task,
            episode_recorder_terms={
                "object_final_height": EpisodeRecorderTermCfg(
                    func=record_object_final_height, params={"object_name": pick_up_object.name}
                ),
                "object_peak_speed": EpisodeRecorderTermCfg(
                    func=ObjectPeakSpeed, params={"object_name": pick_up_object.name}
                ),
            },
        )
