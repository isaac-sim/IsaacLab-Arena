# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Search supplied grasp/goal candidates for a pair of independently checked robot configurations."""

from __future__ import annotations

import gc
import numpy as np
import torch
import trimesh
from dataclasses import asdict
from scipy.spatial.transform import Rotation

from isaaclab_arena_curobo.endpoint_validation.collision import check_mesh_endpoint, collision_manager
from isaaclab_arena_curobo.endpoint_validation.config import matrix_to_pose, pose_to_matrix
from isaaclab_arena_curobo.endpoint_validation.geometry import (
    as_numpy,
    belongs_to,
    extract_live_collision_pieces,
    live_body_transforms,
)


class EndpointValidator:
    """Validate one reset of a single-environment scene without advancing physics during the IK search."""

    def __init__(self, env, curobo_cfg, cfg, device="cuda:0"):
        self.env = env.unwrapped
        assert self.env.num_envs == 1, "Endpoint validation currently inspects exactly one environment."
        self.cfg = cfg
        self.curobo_cfg = curobo_cfg
        self.device = device
        self.robot = self.env.scene.articulations[cfg.robot_name]
        self.target = self.env.scene.rigid_objects[cfg.object_name]
        assert cfg.tool_body in self.robot.body_names
        self.initial_joints = as_numpy(self.robot.data.joint_pos)[0]
        self.T_W_R = pose_to_matrix(as_numpy(self.robot.data.root_pose_w)[0].tolist())
        self.T_R_W = np.linalg.inv(self.T_W_R)
        self.T_W_O = pose_to_matrix(as_numpy(self.target.data.root_pose_w)[0].tolist())
        pieces = extract_live_collision_pieces(self.env)
        robot_path = self.robot.root_physx_view.prim_paths[0]
        object_path = self.target.root_physx_view.prim_paths[0]
        self.robot_pieces = [p for p in pieces if belongs_to(p.path, robot_path)]
        target_pieces = [p for p in pieces if belongs_to(p.path, object_path)]
        self.world_pieces = [
            p for p in pieces if not belongs_to(p.path, robot_path) and not belongs_to(p.path, object_path)
        ]
        assert self.robot_pieces and target_pieces and self.world_pieces
        self.object_mesh_O = trimesh.util.concatenate([p.mesh_world() for p in target_pieces])
        self.object_mesh_O.apply_transform(np.linalg.inv(self.T_W_O))
        self.world = collision_manager([(p.path, p.mesh_world()) for p in self.world_pieces])
        self.geometry = [{"path": p.path, "approximation": p.approximation} for p in pieces]

    def set_joints(self, names, values, gripper_positions):
        """Write by joint name, retaining unmentioned joints, and update kinematics without a physics step."""
        positions = self.initial_joints.copy()
        updates = dict(zip(names, values, strict=True))
        assert not set(updates) & set(gripper_positions), "An IK joint cannot also be locked."
        updates.update(gripper_positions)
        assert set(updates) <= set(self.robot.joint_names), "Unknown simulator joint."
        for name, value in updates.items():
            positions[self.robot.joint_names.index(name)] = value
        limits = as_numpy(self.robot.data.soft_joint_pos_limits)[0]
        if not np.isfinite(positions).all() or np.any(positions < limits[:, 0]) or np.any(positions > limits[:, 1]):
            return False
        tensor = torch.tensor(positions[None], device=self.env.device, dtype=torch.float32)
        self.robot.write_joint_state_to_sim(tensor, torch.zeros_like(tensor))
        self.robot.set_joint_position_target(tensor)
        self.env.scene.write_data_to_sim()
        self.env.sim.forward()
        self.env.scene.update(0.0)
        return True

    def _check(self, names, q, grasp, T_W_O):
        if not self.set_joints(names, q, grasp.joint_positions):
            return {"passed": False, "reason": "joint_limits"}
        live = live_body_transforms(self.env)
        robot_meshes = [(p.path, p.mesh_B, live[p.body_path] if p.body_path else p.T_W_B) for p in self.robot_pieces]
        check = check_mesh_endpoint(robot_meshes, self.object_mesh_O, T_W_O, self.world, self.cfg)
        T_W_S = pose_to_matrix(
            as_numpy(self.robot.data.body_pose_w)[0, self.robot.body_names.index(self.cfg.tool_body)].tolist()
        )
        desired_T_W_S = T_W_O @ pose_to_matrix(grasp.pose_O_tool)
        check["position_error_m"] = float(np.linalg.norm(T_W_S[:3, 3] - desired_T_W_S[:3, 3]))
        check["orientation_error_rad"] = float(
            Rotation.from_matrix(T_W_S[:3, :3].T @ desired_T_W_S[:3, :3]).magnitude()
        )
        check["passed"] = bool(
            check["passed"]
            and check["position_error_m"] <= self.cfg.position_tolerance_m
            and check["orientation_error_rad"] <= self.cfg.rotation_tolerance_rad
        )
        return check

    def search(self) -> dict:
        """Return endpoint witnesses or an explicit bounded-search failure with rejection details."""
        from curobo.scene import Mesh, Scene
        from curobo.types import JointState

        from isaaclab_arena_curobo.ik_solver import CuroboIKSolver

        result = {
            "status": "not_found",
            "accepted": False,
            "scope": (
                "Sampled endpoint reachability only; no path, grasp stability, destination support or task-success"
                " proof."
            ),
            "request": asdict(self.cfg),
            "source_pose_W": matrix_to_pose(self.T_W_O),
            "robot_pose_W": matrix_to_pose(self.T_W_R),
            "geometry": self.geometry,
            "attempts": [],
        }
        world_mesh_R = trimesh.util.concatenate([p.mesh_world() for p in self.world_pieces])
        world_mesh_R.apply_transform(self.T_R_W)
        scene = Scene(
            mesh=[
                Mesh(
                    name="scene",
                    vertices=world_mesh_R.vertices.tolist(),
                    faces=world_mesh_R.faces.tolist(),
                    pose=[0, 0, 0, 1, 0, 0, 0],
                )
            ]
        )
        for grasp in self.cfg.grasps:
            print(f"Checking grasp {grasp.name}", flush=True)
            solver = CuroboIKSolver(
                self.curobo_cfg,
                device=self.device,
                num_seeds=self.cfg.num_seeds,
                max_batch_size=1,
                collision_cache_size={"mesh": 1},
                scene_model=scene,
                locked_joint_positions=grasp.joint_positions,
                position_threshold=self.cfg.position_tolerance_m,
                rotation_threshold=self.cfg.rotation_tolerance_rad,
                use_cuda_graph=False,
            )
            try:
                ik = solver.ik_solver
                names = list(ik.joint_names)
                q0 = [float(self.initial_joints[self.robot.joint_names.index(name)]) for name in names]
                if not self.set_joints(names, q0, grasp.joint_positions):
                    result["attempts"].append({"grasp": grasp.name, "reason": "initial_joint_limits"})
                    continue
                state = ik.compute_kinematics(
                    JointState.from_position(torch.tensor([q0], device=solver.device), joint_names=names)
                )
                pose_R_U = state.tool_poses.get_link_pose(ik.tool_frames[0])
                T_R_U = pose_to_matrix(
                    as_numpy(pose_R_U.position)[0].tolist() + np.roll(as_numpy(pose_R_U.quaternion)[0], -1).tolist()
                )
                T_W_S = pose_to_matrix(
                    as_numpy(self.robot.data.body_pose_w)[0, self.robot.body_names.index(self.cfg.tool_body)].tolist()
                )
                # U is cuRobo's tool frame; S is the simulator tool body named in the request.
                T_U_S = np.linalg.inv(self.T_W_R @ T_R_U) @ T_W_S
                source = self._solve_endpoint(solver, grasp, self.T_W_O, T_U_S, "start", result)
                if source is None:
                    continue
                for goal_index, pose_W in enumerate(self.cfg.goal_poses_W):
                    goal = self._solve_endpoint(solver, grasp, pose_to_matrix(pose_W), T_U_S, "end", result)
                    if goal is not None:
                        result.update(
                            status="endpoint_pair_found",
                            accepted=True,
                            grasp=asdict(grasp),
                            joint_names=names,
                            start=source,
                            end=goal,
                            goal_index=goal_index,
                            T_U_S=T_U_S.tolist(),
                        )
                        return result
            finally:
                del solver
                gc.collect()
        return result

    def _solve_endpoint(self, solver, grasp, T_W_O, T_U_S, endpoint, result):
        T_R_U = self.T_R_W @ T_W_O @ pose_to_matrix(grasp.pose_O_tool) @ np.linalg.inv(T_U_S)
        pose = matrix_to_pose(T_R_U)
        target = solver._make_pose(torch.tensor([pose[:3]]), torch.tensor([pose[3:]]))
        solved = solver.ik_solver.solve_pose(solver._make_goal_tool_pose(target), return_seeds=self.cfg.return_seeds)
        audit = {
            "grasp": grasp.name,
            "endpoint": endpoint,
            "pose_W": matrix_to_pose(T_W_O),
            "ik_successes": int(solved.success.sum()),
            "rejections": [],
        }
        result["attempts"].append(audit)
        for batch, seed in torch.nonzero(solved.success).cpu().tolist():
            q = as_numpy(solved.solution)[batch, seed].tolist()
            check = self._check(solver.ik_solver.joint_names, q, grasp, T_W_O)
            if check["passed"]:
                return {"q_rad": q, "pose_W": matrix_to_pose(T_W_O), "check": check}
            audit["rejections"].append(check)
        return None
