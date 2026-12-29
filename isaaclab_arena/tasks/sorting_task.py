# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch
from functools import partial

from isaaclab.envs.common import ViewerCfg
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg
from isaaclab.sensors.contact_sensor.contact_sensor_cfg import ContactSensorCfg

from isaaclab_arena.assets.asset import Asset
from isaaclab_arena.assets.register import register_task
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.tasks.predicates.spatial import object_on_destination
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena.tasks.terminations import SuccessMode, check_success, root_height_below_minimum_multi_objects
from isaaclab_arena.utils.cameras import get_viewer_cfg_look_at_object
from isaaclab_arena.utils.configclass import make_configclass


def _all_placed(*, cache: dict, **placements: torch.Tensor) -> torch.Tensor:
    """Score only the current arrangement. An earlier placement can be undone."""
    # Lab supplies a cache alongside the named placement inputs.
    return torch.stack(tuple(placements.values())).amin(dim=0)


@register_task
class SortMultiObjectTask(TaskBase):

    def __init__(
        self,
        pick_up_object_list: list[Asset],
        destination_location_list: list[Asset],
        background_scene: Asset,
        episode_length_s: float | None = None,
        force_threshold: float = 1.0,
    ):
        super().__init__(episode_length_s=episode_length_s)
        assert len(pick_up_object_list) == len(destination_location_list)

        self.pick_up_object_list = pick_up_object_list
        self.destination_location_list = destination_location_list
        self.background_scene = background_scene
        assert force_threshold >= 0.0, f"force_threshold must be non-negative, got {force_threshold}"
        self.force_threshold = force_threshold
        self.velocity_threshold = 0.1

        self.contact_sensor_name_list = [
            f"contact_sensor_{pick_up_object.name}" for pick_up_object in pick_up_object_list
        ]
        self.events_cfg = None

    def get_scene_cfg(self):

        # Support variable number of contact sensors.
        fields: list[tuple[str, type, ContactSensorCfg]] = []
        for contact_sensor_name, pick_up_object, destination in zip(
            self.contact_sensor_name_list, self.pick_up_object_list, self.destination_location_list, strict=True
        ):
            contact_sensor_cfg = pick_up_object.get_contact_sensor_cfg(contact_against_object=destination)
            fields.append((contact_sensor_name, type(contact_sensor_cfg), contact_sensor_cfg))
        SceneCfg = make_configclass("SceneCfg", fields)
        scene_cfg = SceneCfg()
        return scene_cfg

    def get_mdp2_task_cfg(self):
        """Require all objects to be supported by their destinations at the same time."""
        from isaaclab_experimental import mdp2

        from isaaclab_arena.mdp2.object_reference_terms import pose_input
        from isaaclab_arena.tasks.terms.spatial import object_dropped, placement_quantity

        task = mdp2.TaskCfg()
        placements = {}
        pairs = zip(
            self.pick_up_object_list, self.destination_location_list, self.contact_sensor_name_list, strict=True
        )
        for index, (asset, destination, sensor) in enumerate(pairs):
            obj = mdp2.Entity(asset.name)
            name = f"placed_{index}"
            target = pose_input(task.quantities, destination, f"destination_pose_{index}")
            task.quantities[name] = placement_quantity(
                obj,
                target,
                destination.name,
                sensor,
                force_threshold=self.force_threshold,
                max_linear_speed=self.velocity_threshold,
            )
            placements[name] = getattr(mdp2.quantities, name)
            task.terminations[f"object_dropped_{index}"] = object_dropped(obj, self.background_scene.object_min_z)
        task.quantities["all_placed"] = mdp2.Quantity(mdp2.Term(torch=_all_placed), inputs=placements)
        task.subtasks["sort_objects"] = mdp2.sequence(all_placed=mdp2.Milestone(mdp2.quantities.all_placed))
        return task

    def get_termination_cfg(self) -> TaskTerminationCfg:
        object_cfg_list = [SceneEntityCfg(pick_up_object.name) for pick_up_object in self.pick_up_object_list]
        destination_cfg_list = [
            SceneEntityCfg(destination_location.name) for destination_location in self.destination_location_list
        ]
        contact_sensor_cfg_list = [SceneEntityCfg(name) for name in self.contact_sensor_name_list]

        object_on_destination_terms = [
            TerminationTermCfg(
                func=object_on_destination,
                params={
                    "object_cfg": object_cfg,
                    "destination_cfg": destination_cfg,
                    "contact_sensor_cfg": contact_sensor_cfg,
                    "force_threshold": self.force_threshold,
                    "velocity_threshold": self.velocity_threshold,
                },
            )
            for object_cfg, destination_cfg, contact_sensor_cfg in zip(
                object_cfg_list,
                destination_cfg_list,
                contact_sensor_cfg_list,
                strict=True,
            )
        ]
        object_dropped = TerminationTermCfg(
            func=root_height_below_minimum_multi_objects,
            params={
                "minimum_height": self.background_scene.object_min_z,
                "asset_cfg_list": [SceneEntityCfg(pick_up_object.name) for pick_up_object in self.pick_up_object_list],
            },
        )
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[
                CompletionCriteria(
                    name="sort_objects",
                    predicate_sequence=[
                        partial(
                            check_success,
                            predicates=object_on_destination_terms,
                            mode=SuccessMode.ALL,
                        )
                    ],
                ),
            ],
            failures={"object_dropped": object_dropped},
        )

    def get_events_cfg(self):
        return self.events_cfg

    def get_prompt(self):
        raise NotImplementedError("Function not implemented yet.")

    def get_mimic_env_cfg(self, embodiment_name: str):
        raise NotImplementedError("Function not implemented yet.")

    def get_viewer_cfg(self) -> ViewerCfg:
        return get_viewer_cfg_look_at_object(
            lookat_object=self.pick_up_object_list[0],
            offset=np.array([-1.5, -1.5, 1.5]),
        )
