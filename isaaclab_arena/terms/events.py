# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Scene operations shared by Arena's manager-based and MDP2 resets.

Helpers that take a scene or asset directly can run in either environment. Manager
terms unpack their environment and asset config before calling the same helpers.
"""

import torch
from dataclasses import dataclass
from typing import Any

import warp as wp
from isaaclab.assets import ArticulationCfg, BaseArticulation, BaseRigidObject, RigidObjectCfg
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import math as math_utils

from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.utils.pose import Pose
from isaaclab_arena.utils.usd.helpers import is_enabled_dynamic_rigid_body, is_rigid_body
from isaaclab_arena.utils.usd.prim_tree import exclude_referenced_physics_roots, find_nested_physics_roots
from isaaclab_arena.utils.velocity import Velocity


def _deformable_nodal_state_for_pose(
    scene: InteractiveScene,
    env_ids: torch.Tensor,
    asset_name: str,
    pose: Pose,
    velocity: Velocity | None = None,
) -> torch.Tensor:
    """Transform an asset's default nodal state to an environment-local pose."""
    asset = scene[asset_name]
    nodal_state = asset.data.default_nodal_state_w.torch[env_ids].clone()
    default_pos_w = nodal_state[..., :3]
    default_centroid_w = default_pos_w.mean(dim=1)

    target_root_pos_w = torch.tensor(pose.position_xyz, device=scene.env_origins.device).repeat(len(env_ids), 1)
    target_root_pos_w += scene.env_origins[env_ids]
    target_quat = torch.tensor(pose.rotation_xyzw, device=scene.env_origins.device).repeat(len(env_ids), 1)
    default_quat = torch.tensor(asset.cfg.init_state.rot, device=scene.env_origins.device).repeat(len(env_ids), 1)
    delta_quat = math_utils.quat_mul(target_quat, math_utils.quat_inv(default_quat))
    if isinstance(asset.cfg.spawn, UsdFileCfg):
        default_root_pos_w = torch.tensor(asset.cfg.init_state.pos, device=scene.env_origins.device).repeat(
            len(env_ids), 1
        )
        default_root_pos_w += scene.env_origins[env_ids]
        root_to_centroid_w = default_centroid_w - default_root_pos_w
        target_centroid_w = target_root_pos_w + math_utils.quat_apply(delta_quat, root_to_centroid_w)
    else:
        target_centroid_w = target_root_pos_w
    nodal_state[..., :3] = asset.transform_nodal_pos(
        default_pos_w,
        target_centroid_w - default_centroid_w,
        delta_quat,
    )
    if velocity is None:
        nodal_state[..., 3:] = 0.0
    else:
        nodal_state[..., 3:] = torch.tensor(velocity.linear_xyz, device=scene.env_origins.device)
    return nodal_state


def reset_deformable_nodes(
    scene: InteractiveScene,
    env_ids: torch.Tensor,
    asset_name: str,
    pose: Pose | list[Pose],
    velocity: Velocity | None = None,
) -> None:
    """Restore the default mesh at a shared pose or a distinct pose per environment.

    A pose list uses the original environment IDs even when only a subset resets.
    Per-environment poses start at rest. A shared pose can supply an initial velocity.
    """
    asset = scene[asset_name]
    if isinstance(pose, list):
        assert env_ids.ndim == 1, "env_ids must be one-dimensional"
        assert len(pose) == scene.env_origins.shape[0], "pose_list must contain one pose per environment"
        for env_id in env_ids.tolist():
            ids = env_ids.new_tensor([env_id])
            state = _deformable_nodal_state_for_pose(scene, ids, asset_name, pose[env_id])
            asset.write_nodal_state_to_sim_index(state, env_ids=ids)
    else:
        state = _deformable_nodal_state_for_pose(scene, env_ids, asset_name, pose, velocity)
        asset.write_nodal_state_to_sim_index(state, env_ids=env_ids)
    asset.reset(env_ids=env_ids)


def set_deformable_object_pose(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    pose: Pose,
    velocity: Velocity | None = None,
) -> None:
    """Restore a deformable by transforming its default nodal state."""
    if env_ids is not None:
        reset_deformable_nodes(env.scene, env_ids, asset_cfg.name, pose, velocity)


def set_deformable_object_pose_per_env(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    pose_list: list[Pose],
) -> None:
    """Restore selected deformable instances from absolute environment-indexed poses."""
    if env_ids is not None:
        reset_deformable_nodes(env.scene, env_ids, asset_cfg.name, pose_list)


@dataclass(frozen=True)
class _RigidReset:
    """A private rigid asset and its env-local initial pose."""

    asset: Any
    root_pose_local: torch.Tensor
    """Root pose with shape ``(7,)``."""
    reset_velocity: bool = True
    """When False, skip velocity writes for kinematic bodies that reject them in PhysX."""

    def restore(self, env_ids: torch.Tensor, env_origins: torch.Tensor) -> None:
        root_pose = self.root_pose_local.unsqueeze(0).repeat(len(env_ids), 1)
        root_pose[:, :3] += env_origins[env_ids]
        self.asset.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        if not self.reset_velocity:
            return
        root_velocity = torch.zeros_like(self.asset.data.root_vel_w.torch[env_ids])
        self.asset.write_root_velocity_to_sim_index(root_velocity=root_velocity, env_ids=env_ids)


@dataclass(frozen=True)
class _ArticulationReset:
    """A private articulation asset and its env-local initial state."""

    asset: Any
    root_pose_local: torch.Tensor
    """Root pose with shape ``(7,)``."""
    joint_position: torch.Tensor
    """Joint positions with shape ``(num_joints,)``."""

    def restore(self, env_ids: torch.Tensor, env_origins: torch.Tensor) -> None:
        root_pose = self.root_pose_local.unsqueeze(0).repeat(len(env_ids), 1)
        root_pose[:, :3] += env_origins[env_ids]
        self.asset.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
        root_velocity = torch.zeros_like(self.asset.data.root_vel_w.torch[env_ids])
        joint_velocity = torch.zeros_like(self.asset.data.joint_vel.torch[env_ids])
        self.asset.write_root_velocity_to_sim_index(root_velocity=root_velocity, env_ids=env_ids)
        joint_position = self.joint_position.unsqueeze(0).repeat(len(env_ids), 1)
        self.asset.write_joint_position_to_sim_index(position=joint_position, env_ids=env_ids)
        self.asset.write_joint_velocity_to_sim_index(velocity=joint_velocity, env_ids=env_ids)


class BackgroundPhysics:
    """Reset the movable parts of a background that have no separate Arena asset.

    A background USD can contain rigid bodies or articulations of its own. Capture
    their initial state once the physics backend can expose them, on the first reset.
    """

    def __init__(
        self,
        background_prim_paths: dict[str, str],
        physics_paths: dict[str, dict[str, ObjectType]],
        referenced_paths: dict[str, dict[str, ObjectType]],
    ):
        self._background_prim_paths = background_prim_paths
        self._physics_paths = physics_paths
        self._referenced_paths = referenced_paths
        self._is_initialized = False
        self._rigid_resets: list[_RigidReset] = []
        self._articulation_resets: list[_ArticulationReset] = []

    @staticmethod
    def _runtime_path(path_template: str, env_prim_path: str) -> str:
        return path_template.format(ENV_REGEX_NS=env_prim_path)

    @staticmethod
    def _is_unavailable_backend_error(exc: Exception) -> bool:
        """Return whether initialization failed because no live backend view exists."""
        if isinstance(exc, RuntimeError):
            message = str(exc)
            return message.endswith("Please check PhysX logs.") and message.startswith(
                ("Failed to create rigid body at:", "Failed to create articulation at:")
            )
        if isinstance(exc, KeyError) and len(exc.args) == 1:
            message = str(exc.args[0])
            return message.startswith("No articulations matching pattern '") and message.endswith("'")
        return False

    @staticmethod
    def _initialize_asset(asset_cfg: Any, prim_path: str, asset_kind: str) -> Any | None:
        """Initialize a private asset, returning None when no backend object exists."""
        asset = asset_cfg.class_type(asset_cfg)
        try:
            asset._initialize_callback(None)
        except Exception as exc:
            asset._clear_callbacks()
            # Composed USD APIs may expose authored physics roots that the active
            # backend does not materialize. Backends do not share an exception
            # type for that case, so accept only their known error signatures.
            if not BackgroundPhysics._is_unavailable_backend_error(exc):
                raise
            import carb

            carb.log_warn(f"Skipping unavailable background {asset_kind} '{prim_path}': {exc}")
            return None
        return asset

    def _validate_runtime_composition(self, scene: InteractiveScene) -> None:
        """Verify source-stage discovery covers every live background-owned physics root."""
        env_prim_path = scene.env_prim_paths[0]
        for background_name, background_path_template in self._background_prim_paths.items():
            background_path = self._runtime_path(background_path_template, env_prim_path)
            background_prim = scene.stage.GetPrimAtPath(background_path)
            assert background_prim.IsValid(), f"Missing reset-enabled background prim at '{background_path}'"
            referenced_paths = {
                self._runtime_path(path, env_prim_path): object_type
                for path, object_type in self._referenced_paths[background_name].items()
            }
            runtime_paths = set(
                exclude_referenced_physics_roots(
                    find_nested_physics_roots(background_prim),
                    referenced_paths,
                )
            )
            expected_paths = {self._runtime_path(path, env_prim_path) for path in self._physics_paths[background_name]}
            unregistered_runtime_paths = sorted(runtime_paths - expected_paths)
            missing_runtime_paths = sorted(expected_paths - runtime_paths)
            assert not unregistered_runtime_paths and not missing_runtime_paths, (
                f"Nested physics discovery for background '{background_name}' differs from the live composed stage. "
                f"Unregistered runtime roots: {unregistered_runtime_paths}. "
                f"Missing runtime roots for generated entities: {missing_runtime_paths}."
            )

    def _capture_initial_state(self, scene: InteractiveScene) -> None:
        """Create private assets after simulation initialization and snapshot their state."""
        # Source-USD discovery happens before runtime composition. Validate it once
        # here, after deferred RTX/backend initialization has completed.
        self._validate_runtime_composition(scene)
        for physics_paths in self._physics_paths.values():
            for path_template, object_type in physics_paths.items():
                prim_path = self._runtime_path(path_template, scene.env_regex_ns)
                if object_type == ObjectType.ARTICULATION:
                    asset_cfg = ArticulationCfg(
                        prim_path=prim_path,
                        actuators={},
                        init_state=ArticulationCfg.InitialStateCfg(joint_pos={}, joint_vel={}),
                    )
                    asset = self._initialize_asset(asset_cfg, prim_path, "articulation")
                    if asset is None:
                        continue
                    self._articulation_resets.append(
                        _ArticulationReset(
                            asset=asset,
                            root_pose_local=self._env_local_root_pose(asset, scene),
                            joint_position=asset.data.joint_pos.torch[0].clone(),
                        )
                    )
                elif object_type == ObjectType.RIGID:
                    asset_cfg = RigidObjectCfg(prim_path=prim_path)
                    asset = self._initialize_asset(asset_cfg, prim_path, "rigid body")
                    if asset is None:
                        continue
                    runtime_prim = scene.stage.GetPrimAtPath(self._runtime_path(path_template, scene.env_prim_paths[0]))
                    self._rigid_resets.append(
                        _RigidReset(
                            asset=asset,
                            root_pose_local=self._env_local_root_pose(asset, scene),
                            reset_velocity=is_enabled_dynamic_rigid_body(runtime_prim),
                        )
                    )
                else:
                    raise ValueError(f"Unsupported nested background physics type: {object_type}")
        self._is_initialized = True

    @staticmethod
    def _env_local_root_pose(asset: Any, scene: InteractiveScene) -> torch.Tensor:
        """Return env 0's root pose in its environment-local frame."""
        root_pose_local = asset.data.root_pose_w.torch[0].clone()
        root_pose_local[:3] -= scene.env_origins[0]
        return root_pose_local

    def restore(self, scene: InteractiveScene, env_ids: torch.Tensor) -> None:
        """Restore only the selected environments from the shared initial state."""
        if not self._is_initialized:
            self._capture_initial_state(scene)
        for reset in self._rigid_resets:
            reset.restore(env_ids, scene.env_origins)
        for reset in self._articulation_resets:
            reset.restore(env_ids, scene.env_origins)


class ResetBackgroundPhysics(ManagerTermBase, BackgroundPhysics):
    """Manager term for resetting nested background assets."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        BackgroundPhysics.__init__(self, **cfg.params)
        self._all_env_ids = torch.arange(env.scene.num_envs, device=env.device)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        background_prim_paths: dict[str, str],  # noqa: ARG002
        physics_paths: dict[str, dict[str, ObjectType]],  # noqa: ARG002
        referenced_paths: dict[str, dict[str, ObjectType]],  # noqa: ARG002
    ) -> None:
        if env_ids is None:
            env_ids = self._all_env_ids
        else:
            env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long).reshape(-1)
        self.restore(env.scene, env_ids)


def write_root_velocity_to_sim(
    env: ManagerBasedEnv,
    asset: BaseRigidObject | BaseArticulation,
    velocity: torch.Tensor,
    env_ids: torch.Tensor,
) -> None:
    """Write root velocities for articulations and enabled dynamic rigid instances.

    Args:
        env: Environment owning the live scene and composed USD stage.
        asset: Scene rigid object or articulation to update.
        velocity: World-frame velocities with shape ``(len(env_ids), 6)``.
        env_ids: Environment indices corresponding to the velocity rows.
    """
    _write_root_velocity(scene=env.scene, asset=asset, velocity=velocity, env_ids=env_ids)


def _write_root_velocity(
    scene: InteractiveScene,
    asset: BaseRigidObject | BaseArticulation,
    velocity: torch.Tensor,
    env_ids: torch.Tensor,
) -> None:
    if isinstance(asset, BaseRigidObject):
        # Resolve the same instances and ordering as the velocity write, independent of config regex spelling.
        view = asset.root_view
        if asset.__backend_name__ == "physx":
            view_paths = view.prim_paths
            prim_paths = [view_paths[env_id] for env_id in env_ids.tolist()]
        else:
            assert asset.__backend_name__ == "newton", f"Unsupported rigid backend: {asset.__backend_name__}"
            articulation_ids = wp.to_torch(view.articulation_ids).flatten()[env_ids].tolist()
            prim_paths = [view.model.articulation_label[index] for index in articulation_ids]
        dynamic_rows = []
        for row, prim_path in enumerate(prim_paths):
            rigid_prim = scene.stage.GetPrimAtPath(prim_path)
            assert rigid_prim.IsValid() and is_rigid_body(rigid_prim), f"Missing rigid body at '{prim_path}'"
            if is_enabled_dynamic_rigid_body(rigid_prim):
                dynamic_rows.append(row)
        if not dynamic_rows:
            return
        velocity = velocity[dynamic_rows]
        env_ids = env_ids[dynamic_rows]
    asset.write_root_velocity_to_sim(velocity, env_ids=env_ids)


def set_object_pose(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    pose: Pose,
    velocity: Velocity | None = None,
) -> None:
    """Apply a manager reset term's pose to the selected instances of a scene asset."""
    if env_ids is not None:
        set_scene_object_pose(env.scene, env_ids, asset_cfg.name, pose, velocity)


def set_scene_object_pose(
    scene: InteractiveScene,
    env_ids: torch.Tensor,
    asset_name: str,
    pose: Pose,
    velocity: Velocity | None = None,
) -> None:
    """Write an environment-local pose and world-frame velocity to selected instances."""
    asset = scene[asset_name]
    device = scene.env_origins.device
    T_W_O = pose.to_tensor(device=device).repeat(len(env_ids), 1)
    T_W_O[:, :3] += scene.env_origins[env_ids]
    asset.write_root_pose_to_sim(T_W_O, env_ids=env_ids)
    vel_W = (velocity or Velocity.zero()).to_tensor(device=device).expand(len(env_ids), -1)
    _write_root_velocity(scene, asset, vel_W, env_ids)


def reset_cable_to_default(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
) -> None:
    """Restore selected cable instances to their configured default segment state."""
    if env_ids is None:
        return
    reset_cable_segments(env.scene[asset_cfg.name], env_ids)


def reset_cable_segments(cable: Any, env_ids: torch.Tensor) -> None:
    """Write the default pose and velocity of each segment for the selected cables."""
    segment_pose = cable.data.default_segment_pose_w.torch[env_ids].clone()
    segment_velocity = cable.data.default_segment_velocity_w.torch[env_ids].clone()
    cable.write_segment_pose_to_sim_index(segment_pose=segment_pose, env_ids=env_ids)
    cable.write_segment_velocity_to_sim_index(segment_velocity=segment_velocity, env_ids=env_ids)


def reset_articulation_joints(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
) -> None:
    """Restore default joint positions and velocities for selected articulation instances."""
    if env_ids is None:
        return
    asset = env.scene[asset_cfg.name]
    joint_position = asset.data.default_joint_pos.torch[env_ids].clone()
    joint_velocity = asset.data.default_joint_vel.torch[env_ids].clone()
    asset.write_joint_position_to_sim_index(position=joint_position, env_ids=env_ids)
    asset.write_joint_velocity_to_sim_index(velocity=joint_velocity, env_ids=env_ids)


def set_object_pose_per_env(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    pose_list: list[Pose],
) -> None:
    if env_ids is None:
        return

    # Grab the object
    asset = env.scene[asset_cfg.name]

    # Set the objects pose in each environment independently
    assert env_ids.ndim == 1
    for cur_env in env_ids.tolist():
        # Convert the pose to the env frame
        pose = pose_list[cur_env]
        pose_t_xyz_q_xyzw = pose.to_tensor(device=env.device).unsqueeze(0)
        pose_t_xyz_q_xyzw[0, :3] += env.scene.env_origins[cur_env, :]
        # Set the pose and velocity
        asset.write_root_pose_to_sim(pose_t_xyz_q_xyzw, env_ids=torch.tensor([cur_env], device=env.device))
        write_root_velocity_to_sim(
            env, asset, torch.zeros(1, 6, device=env.device), torch.tensor([cur_env], device=env.device)
        )


def _write_scene_pose(env: ManagerBasedEnv, scene_name: str, pose: Pose, env_ids: torch.Tensor) -> None:
    """Write one env-local ``pose`` to a scene entity's root across ``env_ids`` (env origins added)."""
    asset = env.scene[scene_name]
    num_envs = len(env_ids)
    pose_t_xyz_q_xyzw = pose.to_tensor(device=env.device).repeat(num_envs, 1)
    pose_t_xyz_q_xyzw[:, :3] += env.scene.env_origins[env_ids]
    asset.write_root_pose_to_sim(pose_t_xyz_q_xyzw, env_ids=env_ids)
    write_root_velocity_to_sim(env, asset, torch.zeros(num_envs, 6, device=env.device), env_ids)


def reset_placement_asset_pose(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    scene_writes: list[tuple[str, Pose]],
) -> None:
    """Restore a placement asset to fixed env-local poses on reset.

    Each ``(scene entity name, pose)`` in ``scene_writes`` is written to every resetting env,
    letting a compound asset place several prims (e.g. a robot and its stand) together.
    """
    if env_ids is None:
        return
    for scene_name, pose in scene_writes:
        _write_scene_pose(env, scene_name, pose, env_ids)


def reset_placement_asset_pose_per_env(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    write_pose_list: list[list[tuple[str, Pose]]],
) -> None:
    """Restore a placement asset to a distinct per-env pose on reset.

    ``write_pose_list[env]`` holds that env's ``(scene entity name, pose)`` writes, so different
    environments can hold different solved layouts for the same asset (and its auxiliary prims).
    """
    if env_ids is None:
        return
    assert env_ids.ndim == 1, "env_ids must be a 1-D tensor of environment indices"
    num_scene_envs = env.scene.env_origins.shape[0]
    assert len(write_pose_list) == num_scene_envs, (
        f"per-env pose writes cover {len(write_pose_list)} envs, but the scene has {num_scene_envs}; "
        "write_pose_list is indexed by absolute env id and must span every environment."
    )
    for cur_env in env_ids.tolist():
        single_env = torch.tensor([cur_env], device=env.device)
        for scene_name, pose in write_pose_list[cur_env]:
            _write_scene_pose(env, scene_name, pose, single_env)


def deactivate_lights_outside_first_env(
    env: ManagerBasedEnv, env_ids: torch.Tensor | None, light_prim_paths: list[str]
) -> None:
    """Deactivate the given lights in every environment except the first, as a prestartup event.

    A light such as a dome light lights the whole stage, so a copy per environment would make the scene brighter
    with every environment. Keeping only the first environment's copy lights every environment once.

    Args:
        env: The environment whose stage is edited.
        env_ids: Unused; prestartup events apply to the whole stage.
        light_prim_paths: Light prim paths containing ``{ENV_REGEX_NS}``.
    """
    for env_prim_path in env.scene.env_prim_paths[1:]:
        for light_prim_path in light_prim_paths:
            light = env.scene.stage.GetPrimAtPath(light_prim_path.format(ENV_REGEX_NS=env_prim_path))
            assert light.IsValid(), f"Missing shared light at '{light_prim_path}' in '{env_prim_path}'"
            light.SetActive(False)


def reset_all_articulation_joints(env: ManagerBasedEnv, env_ids: torch.Tensor):
    """Reset the articulation joints to the initial state."""
    for articulation_asset in env.scene.articulations.values():
        # obtain default and deal with the offset for env origins
        default_root_state = wp.to_torch(articulation_asset.data.default_root_state)[env_ids].clone()
        default_root_state[:, 0:3] += env.scene.env_origins[env_ids]
        # set into the physics simulation
        articulation_asset.write_root_pose_to_sim(default_root_state[:, :7], env_ids=env_ids)
        articulation_asset.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids=env_ids)
        # obtain default joint positions
        default_joint_pos = wp.to_torch(articulation_asset.data.default_joint_pos)[env_ids].clone()
        default_joint_vel = wp.to_torch(articulation_asset.data.default_joint_vel)[env_ids].clone()
        # set into the physics simulation
        articulation_asset.write_joint_state_to_sim(default_joint_pos, default_joint_vel, env_ids=env_ids)
