# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from abc import ABC, abstractmethod

from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.sensors.contact_sensor.contact_sensor_cfg import ContactSensorCfg
from isaaclab_tasks.contrib.stack.mdp.franka_stack_events import randomize_object_pose

from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.relations.placement_asset import PlaceableAsset
from isaaclab_arena.terms.events import reset_articulation_joints, set_object_pose, set_object_pose_per_env
from isaaclab_arena.utils.pose import Pose, PosePerEnv, PoseRange
from isaaclab_arena.utils.velocity import Velocity
from isaaclab_arena.variations.object_disappear_variation import ObjectDisappearVariation
from isaaclab_arena.variations.object_mass_variation import ObjectMassVariation


class ObjectBase(PlaceableAsset, ABC):
    """Parent class for Arena scene objects."""

    def __init__(
        self,
        name: str,
        prim_path: str | None = None,
        object_type: ObjectType = ObjectType.BASE,
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        if prim_path is None:
            prim_path = "{ENV_REGEX_NS}/" + self.name
        self.prim_path = prim_path
        self.object_type = object_type
        self.object_cfg: AssetBaseCfg | None = None

    def set_prim_path(self, prim_path: str) -> None:
        self.prim_path = prim_path

    def get_prim_path(self) -> str:
        return self.prim_path

    def get_object_cfg(self) -> tuple[str, AssetBaseCfg]:
        """Return the scene key and concrete asset config."""
        assert (
            self.object_cfg is not None
        ), f"Object '{self.name}' ({type(self).__name__}) did not initialize its object config."
        return self.name, self.object_cfg

    def get_event_cfgs(self) -> list[tuple[str, EventTermCfg]]:
        """Return this object's reset events, each paired with its event name."""
        event = self.get_pose_reset_event_cfg()
        return [(self.name, event)] if event is not None else []

    def get_mdp2_events(self):
        """Override this method to supply MDP2 reset events or return {} if the asset needs none."""
        raise NotImplementedError(f"Define MDP2 events for {type(self).__name__}")


class RootedObjectBase(ObjectBase):
    """Parent class for rigid, articulated, and static rooted objects."""

    def __init__(
        self,
        name: str,
        prim_path: str | None = None,
        object_type: ObjectType = ObjectType.BASE,
        **kwargs,
    ):
        super().__init__(name=name, prim_path=prim_path, object_type=object_type, **kwargs)
        assert self.object_type in {
            ObjectType.BASE,
            ObjectType.RIGID,
            ObjectType.ARTICULATION,
        }, f"RootedObjectBase does not support object type '{self.object_type}'."
        if self.object_type == ObjectType.RIGID:
            self.add_variation(ObjectMassVariation(self.name))
            self.add_variation(ObjectDisappearVariation(self.name))
        self.initial_velocity: Velocity | None = None
        self._pose_on_reset: Pose | PoseRange | PosePerEnv | None = None

    def _set_initial_pose(self, pose: Pose | PoseRange | PosePerEnv) -> None:
        """Store the pose and write its construction values into the object config."""
        self.initial_pose = pose
        initial_pose = self._get_initial_pose_as_pose()
        if initial_pose is not None and self.object_cfg is not None:
            self.object_cfg.init_state.pos = initial_pose.position_xyz
            self.object_cfg.init_state.rot = initial_pose.rotation_xyzw

    def set_initial_velocity(self, velocity: Velocity) -> None:
        """Set / override the initial velocity and rebuild derived configs.

        The velocity is applied as ``init_state.lin_vel`` and
        ``init_state.ang_vel`` on the underlying config
        (``RigidObjectCfg`` or ``ArticulationCfg``) and is also restored
        on every environment reset via the reset event.

        Args:
            velocity: A ``Velocity`` specifying linear and angular components.
        """
        self.initial_velocity = velocity
        if self.object_cfg is not None and hasattr(self.object_cfg.init_state, "lin_vel"):
            self.object_cfg.init_state.lin_vel = velocity.linear_xyz
        if self.object_cfg is not None and hasattr(self.object_cfg.init_state, "ang_vel"):
            self.object_cfg.init_state.ang_vel = velocity.angular_xyz
        self._configure_pose_reset()

    def _configure_pose_reset(self) -> None:
        """Keep the pose as data so either backend can build its reset event from it."""
        self._pose_on_reset = self.get_initial_pose() if self._requires_reset_pose_event() else None

    def has_pose_reset_event(self) -> bool:
        return self._pose_on_reset is not None

    def clear_pose_reset_event(self) -> None:
        self._pose_on_reset = None

    def _requires_reset_pose_event(self) -> bool:
        """Whether a reset-event for the initial pose should be generated.

        Subclasses may override to add extra conditions (e.g. a ``reset_pose`` flag).
        """
        return self.get_initial_pose() is not None and self.object_type in (
            ObjectType.RIGID,
            ObjectType.ARTICULATION,
        )

    def get_event_cfgs(self) -> list[tuple[str, EventTermCfg]]:
        """Return this object's reset events, each paired with its event name.

        An articulation also gets an event named ``<name>_joints`` that restores its default joint state, whether or
        not it has a root-pose reset event.
        """
        event_cfgs = super().get_event_cfgs()
        if self.object_type == ObjectType.ARTICULATION:
            joint_reset_cfg = EventTermCfg(
                func=reset_articulation_joints,
                mode="reset",
                params={"asset_cfg": SceneEntityCfg(self.name)},
            )
            event_cfgs.append((f"{self.name}_joints", joint_reset_cfg))
        return event_cfgs

    def get_mdp2_events(self):
        """Reset articulation joints even when the placement sampler controls the root pose."""
        from isaaclab_experimental import mdp2

        from isaaclab_arena.mdp2.embodiment_terms import reset_joint_pos_vel_to_default_event
        from isaaclab_arena.mdp2.scene_events import root_pose_event

        events = {}
        if self._pose_on_reset is not None:
            events[self.name] = root_pose_event(self.name, self._pose_on_reset, self.initial_velocity)
        if self.object_type == ObjectType.ARTICULATION:
            # Factory parts are articulation roots with no joint state. Lab rejects a selector matching no joints.
            initial = self.object_cfg.init_state
            if initial.joint_pos or initial.joint_vel:
                events[f"{self.name}_joints"] = reset_joint_pos_vel_to_default_event(mdp2.Entity(self.name))
        return events

    def get_pose_reset_event_cfg(self) -> EventTermCfg | None:
        """Build the manager term for the same reset pose and velocity."""
        initial_pose = self._pose_on_reset
        if initial_pose is None:
            return None
        if isinstance(initial_pose, PosePerEnv):
            return EventTermCfg(
                func=set_object_pose_per_env,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg(self.name),
                    "pose_list": initial_pose.poses,
                },
            )
        elif isinstance(initial_pose, PoseRange):
            return EventTermCfg(
                func=randomize_object_pose,
                mode="reset",
                params={
                    "pose_range": initial_pose.to_dict(),
                    "asset_cfgs": [SceneEntityCfg(self.name)],
                },
            )
        else:  # Pose
            return EventTermCfg(
                func=set_object_pose,
                mode="reset",
                params={
                    "pose": initial_pose,
                    "asset_cfg": SceneEntityCfg(self.name),
                    "velocity": self.initial_velocity,
                },
            )

    def _init_object_cfg(self) -> RigidObjectCfg | ArticulationCfg | AssetBaseCfg:
        if self.object_type == ObjectType.RIGID:
            object_cfg = self._generate_rigid_cfg()
        elif self.object_type == ObjectType.ARTICULATION:
            object_cfg = self._generate_articulation_cfg()
        elif self.object_type == ObjectType.BASE:
            object_cfg = self._generate_base_cfg()
        else:
            raise ValueError(f"Invalid object type: {self.object_type}")
        return object_cfg

    def set_object_pose(self, env: ManagerBasedEnv, pose: Pose, env_ids: torch.Tensor | None = None) -> None:
        """Set the pose of the object in the environment.

        Args:
            env: The environment.
            pose: The pose to set.
        """
        assert self.name in env.unwrapped.scene.keys(), f"Asset {self.name} not found in scene"
        if env_ids is None:
            env_ids = torch.arange(env.unwrapped.num_envs, device=env.unwrapped.device)
        # Grab the object
        asset = env.unwrapped.scene[self.name]
        num_envs = len(env_ids)
        # Convert the pose to the env frame
        pose_t_xyz_q_xyzw = pose.to_tensor(device=env.unwrapped.device).repeat(num_envs, 1)
        pose_t_xyz_q_xyzw[:, :3] += env.unwrapped.scene.env_origins[env_ids]
        # Set the pose and velocity
        asset.write_root_pose_to_sim(pose_t_xyz_q_xyzw, env_ids=env_ids)
        asset.write_root_velocity_to_sim(
            torch.zeros(env.unwrapped.num_envs, 6, device=env.unwrapped.device), env_ids=env_ids
        )

    def get_contact_sensor_cfg(self, contact_against_object: ObjectBase | None = None) -> ContactSensorCfg:
        assert self.object_type == ObjectType.RIGID, "Contact sensor is only supported for rigid objects"
        filter_prim_paths = [contact_against_object.get_prim_path()] if contact_against_object else []
        return ContactSensorCfg(
            prim_path=self.prim_path,
            filter_prim_paths_expr=filter_prim_paths,
        )

    @abstractmethod
    def _generate_rigid_cfg(self) -> RigidObjectCfg:
        # Subclasses must implement this method
        pass

    @abstractmethod
    def _generate_articulation_cfg(self) -> ArticulationCfg:
        # Subclasses must implement this method
        pass

    @abstractmethod
    def _generate_base_cfg(self) -> AssetBaseCfg:
        # Subclasses must implement this method
        pass
