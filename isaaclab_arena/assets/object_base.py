# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from abc import abstractmethod

from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.sensors.contact_sensor.contact_sensor_cfg import ContactSensorCfg
from isaaclab_experimental import mdp2
from isaaclab_tasks.contrib.stack.mdp.franka_stack_events import randomize_object_pose

from isaaclab_arena.assets.asset import Asset
from isaaclab_arena.terms.events import reset_articulation_joints, set_object_pose, set_object_pose_per_env
from isaaclab_arena.variations.object_disappear_variation import ObjectDisappearVariation
from isaaclab_arena.variations.object_mass_variation import ObjectMassVariation
from isaaclab_arena_relations.object_type import ObjectType
from isaaclab_arena_relations.placement_asset import PlaceableAsset
from isaaclab_arena_relations.utils.pose import Pose, PosePerEnv, PoseRange
from isaaclab_arena_relations.utils.velocity import Velocity


class ObjectBase(Asset, PlaceableAsset, mdp2.SceneObject):
    """Parent class for Arena scene objects.

    Each is an Isaac Lab ``mdp2.SceneObject``: a part of an MDP2 task that brings its scene entity and the uses that come
    with it, so that ``mdp2.compose`` takes it beside the embodiment and the task. Arena adds the relations that place
    it, its variations, and its manager-based events.
    """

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

    def get_asset_cfg(self) -> AssetBaseCfg:
        """Return the config of the object's scene entity."""
        return self.get_object_cfg()[1]

    def get_event_cfgs(self) -> list[tuple[str, EventTermCfg]]:
        """Return this object's reset events, each paired with its event name."""
        if self._pose_event_cfg is None:
            return []
        return [(self.name, self._pose_event_cfg)]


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
        self._pose_event_cfg = self._build_reset_event()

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

    def get_uses(self) -> mdp2.TaskCfg:
        """Return the object's MDP2 reset events, which mirror its manager-based ones.

        An object whose manager-based build resets its pose gets ``reset_<name>_pose``, which restores the default
        root pose and velocity, plus a uniform offset for a ``PoseRange``. Relation placement clears that event for the
        objects it places, whose poses its own event writes. An articulation also gets ``reset_<name>_joints``, which
        restores its default joint state.
        """
        events = {}
        if self.has_pose_reset_event():
            events[f"reset_{self.name}_pose"] = self._build_mdp2_pose_reset_event()
        if self.object_type == ObjectType.ARTICULATION:
            from isaaclab_arena.mdp2.embodiment_terms import reset_joints_event

            events[f"reset_{self.name}_joints"] = reset_joints_event(self.entity)
        return mdp2.TaskCfg(events=events)

    def _build_mdp2_pose_reset_event(self) -> mdp2.Event:
        """Build the MDP2 event that resets the object's root pose and velocity to their defaults, the construction
        pose and the initial velocity, offset by uniform samples within the object's ``PoseRange``, if it has one."""
        from isaaclab_experimental.mdp2 import mdp as mdp2_mdp

        initial_pose = self.get_initial_pose()
        assert not isinstance(initial_pose, PosePerEnv), (
            f"Object '{self.name}' resets to a pose per environment, which MDP2 environments do not support yet;"
            " place it with relations instead."
        )
        obj = self.entity
        return mdp2.Event(
            mdp2_mdp.reset_root_state_uniform,
            inputs={
                "default_root_pose": obj.default_root_pose,
                "default_root_vel": obj.default_root_vel,
                "env_origins": mdp2.Entity("scene").env_origins,
            },
            outputs={"root_link_pose_w": obj.root_link_pose_w, "root_com_vel_w": obj.root_com_vel_w},
            params={
                "pose_range": (
                    _pose_offset_ranges(initial_pose) if isinstance(initial_pose, PoseRange) else _ZERO_RANGES
                ),
                "velocity_range": _ZERO_RANGES,
            },
        )

    def _build_reset_event(self) -> EventTermCfg | None:
        """Build the ``EventTermCfg`` for resetting this object's pose and velocity."""
        if not self._requires_reset_pose_event():
            return None

        initial_pose = self.get_initial_pose()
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


_ZERO_RANGES = ((0.0, 0.0),) * 6
"""Ranges of a uniform offset that is always zero, for MDP2's ``reset_root_state_uniform``."""


def _pose_offset_ranges(pose_range: PoseRange) -> tuple[tuple[float, float], ...]:
    """Return the ranges of the offset from the midpoint of a ``PoseRange``, the default root pose, for MDP2's
    ``reset_root_state_uniform``: x, y, z [m], then roll, pitch, yaw [rad].

    MDP2 rotates the default orientation by the sampled roll, pitch, and yaw, which samples the same orientations as
    the manager-based event only when the yaw alone varies about an upright pose, or the orientation does not vary.
    """
    midpoint_xyz = [(low + high) / 2 for low, high in zip(pose_range.position_xyz_min, pose_range.position_xyz_max)]
    position_ranges = [
        (low - mid, high - mid)
        for low, high, mid in zip(pose_range.position_xyz_min, pose_range.position_xyz_max, midpoint_xyz)
    ]
    roll_pitch_fixed = tuple(pose_range.rpy_min[:2]) == tuple(pose_range.rpy_max[:2])
    yaw_fixed = pose_range.rpy_min[2] == pose_range.rpy_max[2]
    assert roll_pitch_fixed and (yaw_fixed or tuple(pose_range.rpy_min[:2]) == (0.0, 0.0)), (
        "MDP2 resets a PoseRange whose yaw alone varies about an upright pose, got roll and pitch from"
        f" {pose_range.rpy_min[:2]} to {pose_range.rpy_max[:2]}"
    )
    half_yaw = (pose_range.rpy_max[2] - pose_range.rpy_min[2]) / 2
    return (*position_ranges, (0.0, 0.0), (0.0, 0.0), (-half_yaw, half_yaw))
