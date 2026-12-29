# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


import numpy as np
from dataclasses import MISSING
from functools import partial
from typing import Literal

import isaaclab.envs.mdp as mdp_isaac_lab
from isaaclab.envs.common import ViewerCfg
from isaaclab.envs.mimic_env_cfg import MimicEnvCfg
from isaaclab.managers import EventTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils.configclass import configclass

import isaaclab_arena_environments.mdp as mdp
from isaaclab_arena.assets.asset import Asset
from isaaclab_arena.assets.register import register_task
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.recording.episode_recorder_manager import EpisodeRecorderTermCfg
from isaaclab_arena.tasks.events import randomize_poses_and_align_auxiliary_assets
from isaaclab_arena.tasks.predicates.spatial import objects_in_proximity
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena.terms.episode_recorders import ObjectPeakSpeed
from isaaclab_arena.utils.cameras import get_viewer_cfg_look_at_object


@register_task
class AssemblyTask(TaskBase):
    """
    Assembly task where an object needs to be assembled with a base object, like peg insert, gear mesh, etc.
    """

    def __init__(
        self,
        fixed_asset: Asset,
        held_asset: Asset,
        auxiliary_asset_list: list[Asset],
        background_scene: Asset,
        episode_length_s: float | None = None,
        max_x_separation: float = 0.020,
        max_y_separation: float = 0.020,
        max_z_separation: float = 0.020,
        task_description: str | None = None,
        pose_range: dict[str, tuple[float, float]] | None = None,
        min_separation: float = 0.10,
        randomization_mode: Literal["held_and_fixed_only", "held_fixed_and_auxiliary"] = "held_and_fixed_only",
    ):
        super().__init__(episode_length_s=episode_length_s, task_description=task_description)
        self.fixed_asset = fixed_asset
        self.held_asset = held_asset
        self.auxiliary_asset_list = auxiliary_asset_list
        self.background_scene = background_scene
        self.max_x_separation = max_x_separation
        self.max_y_separation = max_y_separation
        self.max_z_separation = max_z_separation
        self.scene_config = None
        # We use specialize randomization at reset for this task. So disable default pose resets.
        self.disable_default_pose_resets()
        self._reset_params = dict(
            pose_range=pose_range if pose_range is not None else {},
            min_separation=min_separation,
            asset_cfgs=[SceneEntityCfg(asset.name) for asset in [self.fixed_asset, self.held_asset]],
            fixed_asset_cfg=SceneEntityCfg(self.fixed_asset.name),
            auxiliary_asset_cfgs=[SceneEntityCfg(asset.name) for asset in self.auxiliary_asset_list],
            randomization_mode=randomization_mode,
        )
        self.events_cfg = EventsCfg(**self._reset_params)

    def get_task_description(self) -> str:
        """Return the task description passed to the task, or one that names the spawned assets.

        Each asset is named by its registry_name, or by its name when it has none.
        """
        if self.task_description is not None:
            return self.task_description
        held_asset_label = self.held_asset.registry_name or self.held_asset.name
        fixed_asset_label = self.fixed_asset.registry_name or self.fixed_asset.name
        return f"Assemble the {held_asset_label} with the {fixed_asset_label}"

    def disable_default_pose_resets(self):
        for asset in [self.fixed_asset, self.held_asset, *self.auxiliary_asset_list]:
            asset.disable_reset_pose()

    def get_scene_cfg(self):
        """Get scene configuration."""
        return self.scene_config

    def get_termination_cfg(self) -> TaskTerminationCfg:
        object_dropped = TerminationTermCfg(
            func=mdp_isaac_lab.root_height_below_minimum,
            params={
                "minimum_height": self.background_scene.object_min_z,
                "asset_cfg": SceneEntityCfg(self.held_asset.name),
            },
        )
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[
                CompletionCriteria(
                    name="assemble",
                    predicate_sequence=[
                        partial(
                            objects_in_proximity,
                            object_cfg=SceneEntityCfg(self.held_asset.name),
                            target_object_cfg=SceneEntityCfg(self.fixed_asset.name),
                            max_x_separation=self.max_x_separation,
                            max_y_separation=self.max_y_separation,
                            max_z_separation=self.max_z_separation,
                        )
                    ],
                ),
            ],
            failures={"object_dropped": object_dropped},
        )

    def get_events_cfg(self):
        """Get events configuration for assembly task."""
        return self.events_cfg

    def get_mdp2_task_cfg(self):
        """Check per-axis assembly tolerances after resetting the parts with Arena's assembly sampler."""
        from isaaclab_experimental import mdp2
        from isaaclab_experimental.mdp2 import mdp as mdp2_mdp

        from isaaclab_arena.tasks.events import reset_assembly_on_mask
        from isaaclab_arena.tasks.terms import metrics, spatial
        from isaaclab_arena.tasks.terms.spatial import object_dropped

        held = mdp2.Entity(self.held_asset.name)
        fixed = mdp2.Entity(self.fixed_asset.name)
        task = mdp2.compose(
            assemble=mdp2.sequence(objects_in_proximity=mdp2.Milestone(mdp2.quantities.objects_in_proximity))
        )
        task.quantities["objects_in_proximity"] = mdp2.Quantity(
            spatial.objects_in_proximity,
            inputs={"held_pose_w": held.root_link_pose_w, "fixed_pose_w": fixed.root_link_pose_w},
            params={"tolerance": (self.max_x_separation, self.max_y_separation, self.max_z_separation)},
        )
        task.quantities["object_peak_speed"] = metrics.object_peak_speed(held)
        task.terminations["object_dropped"] = object_dropped(held, self.background_scene.object_min_z)
        params = self._reset_params
        if params["randomization_mode"] == "held_and_fixed_only":
            # The sampler leaves these parts alone. Restore their spawn states on each new episode.
            for part in self.auxiliary_asset_list:
                entity = mdp2.Entity(part.name)
                task.events[f"reset_{part.name}"] = mdp2.Event(
                    mdp2_mdp.reset_root_state_uniform,
                    inputs={
                        "default_root_pose": entity.default_root_pose,
                        "default_root_vel": entity.default_root_vel,
                        "env_origins": mdp2.Entity("scene").env_origins,
                    },
                    outputs={"root_link_pose_w": entity.root_link_pose_w, "root_com_vel_w": entity.root_com_vel_w},
                    params={"pose_range": ((0.0, 0.0),) * 6, "velocity_range": ((0.0, 0.0),) * 6},
                )

        def init(ctx: mdp2.TermContext) -> None:
            ctx.cache["scene"] = ctx.scene_data.scene
            ctx.cache["params"] = params

        # Lab's assembly sampler uses Python to reject poses that put the parts too close together.
        task.events["randomize_asset_positions"] = mdp2.Event(
            mdp2.Term(init=init, torch=reset_assembly_on_mask, capturable=False)
        )
        return task

    def get_prompt(self):
        raise NotImplementedError("Function not implemented yet.")

    def get_mimic_env_cfg(self, embodiment_name: str):
        return FactoryAssemblyMimicEnvCfg()

    def get_episode_recorder_terms(self) -> dict[str, EpisodeRecorderTermCfg]:
        """Record the highest speed the object reached in each episode, in m/s."""
        return {
            "object_peak_speed": EpisodeRecorderTermCfg(
                func=ObjectPeakSpeed, params={"object_name": self.held_asset.name}
            )
        }

    def get_viewer_cfg(self) -> ViewerCfg:
        """Get viewer configuration to look at the held asset.

        Camera is positioned at right-back-top of the object for better view of assembly operations.
        """
        return get_viewer_cfg_look_at_object(
            lookat_object=self.held_asset,
            offset=np.array([1.5, -0.5, 1.0]),  # Rotated 180° around z-axis from original view
        )


@configclass
class EventsCfg:
    """
    Configuration for assembly task events.
    """

    reset_all: EventTermCfg = MISSING
    randomize_asset_positions: EventTermCfg = MISSING

    def __init__(
        self,
        pose_range: dict[str, tuple[float, float]],
        min_separation: float,
        asset_cfgs: list[SceneEntityCfg],
        fixed_asset_cfg: SceneEntityCfg,
        auxiliary_asset_cfgs: list[SceneEntityCfg],
        randomization_mode: Literal["held_and_fixed_only", "held_fixed_and_auxiliary"] = "held_and_fixed_only",
    ):
        self.reset_all = EventTermCfg(
            func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True}
        )

        self.randomize_asset_positions = EventTermCfg(
            func=randomize_poses_and_align_auxiliary_assets,
            mode="reset",
            params={
                "pose_range": pose_range,
                "min_separation": min_separation,
                "asset_cfgs": asset_cfgs,
                "fixed_asset_cfg": fixed_asset_cfg,
                "auxiliary_asset_cfgs": auxiliary_asset_cfgs,
                "randomization_mode": randomization_mode,
            },
        )


class FactoryAssemblyMimicEnvCfg(MimicEnvCfg):
    """
    Isaac Lab Mimic environment config class for assembly task.

    Note:
        This is a base configuration class. Specific assembly tasks
        (e.g., PegInsert, GearMesh) should create their own subclasses with
        appropriate asset names.
    """

    embodiment_name: str = MISSING
    fixed_asset_name: str = MISSING
    held_asset_name: str = MISSING
    assist_asset_list_names: list[str] = MISSING
