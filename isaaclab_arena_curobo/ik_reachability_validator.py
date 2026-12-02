# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build-time cuRobo IK-reachability gate for pooled placement, sim-free (no SimApp).

The pool's solve loop calls it on each geometry-valid candidate; a candidate is stored only when the robot can reach a
grasp, top-down or tilted away from the robot base, at every reachability target, so the loop keeps solving
(reject-&-refill) until every env has enough reachable layouts.

With the placement debug view on (``ObjectPlacerParams.debug_visualize``), the check also draws what it solved for each
candidate -- the robot base, the grasps, their IK errors; see ``isaaclab_arena_curobo.reachability_visualizer``.
"""

from __future__ import annotations

import math
import torch
from dataclasses import dataclass
from typing import TYPE_CHECKING

from isaaclab_arena.relations.optimization.placement_candidate_batch import PlacementCandidateBatch
from isaaclab_arena.relations.placement_diagnostics import Rejection
from isaaclab_arena.relations.relations import RequiresReachability, get_anchor_objects
from isaaclab_arena.relations.runtime.placement_events import get_base_rotation_per_asset
from isaaclab_arena.relations.validation.pre_physics import PrePhysicsPlacementValidator
from isaaclab_arena.relations.validation.registry import register_validator
from isaaclab_arena.relations.validation.types import PlacementCheck
from isaaclab_arena.utils.pose import Pose
from isaaclab_arena.utils.yaw import rotate_quat_by_yaw, yaw_from_quat_xyzw
from isaaclab_arena_curobo.embodiment_curobo_registry import get_embodiment_curobo_cfg
from isaaclab_arena_curobo.ik_solver import CuroboIKSolver
from isaaclab_arena_curobo.utils.frame_utils import (
    ee_link_pose_for_grasp,
    tilt_grasp_approach_away_from_base,
    top_down_grasp_pose_from_world_poses,
)
from isaaclab_arena_curobo.utils.ik_solver_utils import (
    AABBCollisionCuboid,
    IKFeasibility,
    SelectedGrasps,
    get_aabb_collision_cuboid_for_object,
    hand_sphere_mask,
    robot_collision_spheres,
    solve_ik_feasibility,
)

if TYPE_CHECKING:
    from isaaclab_arena.assets.object_base import ObjectBase
    from isaaclab_arena.relations.geometry.collision_object import CollisionObject
    from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena.relations.validation.placement_visualizer import PlacementRerunVisualizer
    from isaaclab_arena_curobo.reachability_visualizer import ReachabilityRerunLayer

# Maximum number of grasps a cuRobo solve can hold.
IK_MAX_BATCH_SIZE = 256

# TODO(xinjieyao, 2026.11.30): Let tasks configure the approach tilts, or give their own grasp poses.
GRASP_APPROACH_TILTS_RAD = (0.0, math.radians(30.0))
"""Approach tilts (rad) from vertical, tried in order until one is reachable; 0 is top-down, positive leans away from
the robot base."""


@dataclass
class CandidateLayoutGrasps:
    """The grasps to check in one candidate layout, and the object poses they are checked against.

    A candidate layout is one proposed arrangement of all the objects in one environment.
    """

    targets: list[ObjectBase]
    """Objects whose grasp is checked."""
    grasp_poses: torch.Tensor
    """``(len(targets), 4, 4)`` top-down grasp transforms in the robot base frame, before any approach tilt."""
    cuboid_per_object: dict[ObjectBase, AABBCollisionCuboid]
    """Collision cuboid of every object in the layout but the robot, at its world pose in the layout."""
    robot_base_pose_w: Pose
    """World pose of the robot base."""


def get_object_world_pose_from_layout(
    positions: dict[ObjectBase, tuple[float, float, float]],
    orientations: dict[ObjectBase, float],
    obj: ObjectBase,
    base_rotations: dict,
) -> Pose:
    """Return the world pose an object gets under a layout."""
    pos_w = positions[obj]
    base_quat_xyzw = base_rotations[obj]
    marker_yaw = yaw_from_quat_xyzw(base_quat_xyzw)
    total_yaw = orientations.get(obj, marker_yaw)
    quat_w_xyzw = rotate_quat_by_yaw(base_quat_xyzw, total_yaw - marker_yaw)
    return Pose(
        position_xyz=tuple(float(v) for v in pos_w),
        rotation_xyzw=tuple(float(v) for v in quat_w_xyzw),
    )


_SHARED_SOLVERS: dict[tuple, CuroboIKSolver] = {}
"""IK solvers shared by all validators, keyed by cuRobo config, convergence thresholds and batch size."""


def _get_shared_solver(
    curobo_cfg, position_threshold: float, rotation_threshold: float, max_batch_size: int
) -> CuroboIKSolver:
    """Return the IK solver for these settings, building it on first use.

    A solver that has solved a full batch holds about 2 GiB of GPU memory, and a validator stays alive as long as
    the environment config that references it, so a solver per validator exhausts the GPU after a few dozen
    environments in one process. Every solve loads its own collision worlds, so validators can share one solver.

    Args:
        curobo_cfg: The embodiment's registered cuRobo config. Registered configs are singletons, so it is keyed by identity.
        position_threshold: cuRobo internal IK position convergence threshold (m).
        rotation_threshold: cuRobo internal IK rotation convergence threshold (rad).
        max_batch_size: Maximum number of grasps one solve can hold.

    Returns:
        The solver shared by every validator with these settings.
    """
    key = (id(curobo_cfg), position_threshold, rotation_threshold, max_batch_size)
    solver = _SHARED_SOLVERS.get(key)
    if solver is None:
        solver = CuroboIKSolver(
            curobo_cfg,
            position_threshold=position_threshold,
            rotation_threshold=rotation_threshold,
            max_batch_size=max_batch_size,
        )
        _SHARED_SOLVERS[key] = solver
    return solver


@register_validator
class ReachabilityValidator(PrePhysicsPlacementValidator):
    """Build-time placement gate: the robot can reach a grasp at the target objects (cuRobo IK).

    A target is reachable when IK reaches its grasp at any tilt in ``GRASP_APPROACH_TILTS_RAD``.
    Can be delisted (see ``is_available``) when the params carry no embodiment with a registered cuRobo config.
    """

    check = PlacementCheck.IK_REACHABLE
    run_after_inexpensive_checks = True

    def __init__(self, params: ObjectPlacerParams, visualizer: PlacementRerunVisualizer | None = None) -> None:
        super().__init__(params, visualizer)
        config = params.reachability_config
        self._grasp_z_offset = config.grasp_z_offset_m
        self._grasp_approach_tilts_rad = GRASP_APPROACH_TILTS_RAD
        self._ik_pos_threshold = config.ik_position_threshold_m
        self._ik_rot_threshold = config.ik_rotation_threshold_rad
        self._require_collision_free = config.require_collision_free
        curobo_cfg = get_embodiment_curobo_cfg(config.embodiment)
        self._t_E_G = tuple(curobo_cfg.t_E_G)
        self._solver = _get_shared_solver(
            curobo_cfg,
            position_threshold=self._ik_pos_threshold,
            rotation_threshold=self._ik_rot_threshold,
            max_batch_size=IK_MAX_BATCH_SIZE,
        )
        self._embodiment = config.embodiment
        # Used only when the robot is not itself relation-placed, in which case it never appears in a layout.
        self._configured_robot_base_pose_w = config.embodiment.get_initial_pose()
        # Guards the zero-target warning so it fires once per validator, not once per candidate layout.
        self._warned_no_targets = False
        self._rerun_layer = self._make_rerun_layer()

    def _make_rerun_layer(self) -> ReachabilityRerunLayer | None:
        """Return this check's layer of the placement visualizer, or None when no one asked for it."""
        if self._visualizer is None:
            return None
        from isaaclab_arena_curobo.reachability_visualizer import ReachabilityRerunLayer

        return ReachabilityRerunLayer(self._visualizer)

    @classmethod
    def is_available(cls, params: ObjectPlacerParams) -> bool:
        """True when an IK solver can be built for the reachability embodiment (set, with a cuRobo config)."""
        embodiment = params.reachability_config.embodiment
        if embodiment is None:
            return False
        try:
            get_embodiment_curobo_cfg(embodiment)
        except AssertionError:
            # The embodiment has no registered cuRobo config -- treat reachability as unavailable.
            return False
        return True

    def _validate_batch(
        self, batch: PlacementCandidateBatch, collision_objects: list[CollisionObject], rejections: list[Rejection]
    ) -> list[bool]:
        # Batching: instead of one cuRobo call per candidate layout, first collect the grasps of all candidate
        # layouts, then solve them together (each in its own collision world), and only afterwards split the
        # results back into one verdict per layout.
        candidate_grasps = [
            self._get_candidate_grasps_for_layout(candidate.positions, candidate.orientations)
            for candidate in batch.candidates
        ]
        selected_grasps_per_layout = self._solve_candidate_grasps(candidate_grasps)
        verdict_per_layout = []
        for layout_index_within_batch, (layout_grasps, selected_grasps) in enumerate(
            zip(candidate_grasps, selected_grasps_per_layout, strict=True)
        ):
            if layout_grasps is None:
                # No movable object is a reachability target, so the layout is trivially reachable.
                verdict_per_layout.append(True)
                continue
            self._visualize_layout(layout_grasps, selected_grasps, layout_index_within_batch)
            self._record_failure(rejections, layout_grasps.targets, selected_grasps)
            # A layout is reachable only if every target's grasp is.
            verdict_per_layout.append(bool(selected_grasps.ik.feasible.all().item()))
        return verdict_per_layout

    def _get_candidate_grasps_for_layout(
        self,
        positions: dict[ObjectBase, tuple[float, float, float]],
        orientations: dict[ObjectBase, float],
    ) -> CandidateLayoutGrasps | None:
        """Return the grasps to check in one candidate layout, or None when it has nothing to grasp.

        Rebuilds each object's world pose and builds a collision cuboid per object -- what makes them block a
        grasp when collision checking is on. The robot stands where this layout puts it when it is
        relation-placed too, so the grasps are solved from the base pose the layout would actually spawn.

        Args:
            positions: Solved (x, y, z) per object.
            orientations: Absolute world Z-yaw per object.
        """
        objects = list(positions.keys())
        anchors = set(get_anchor_objects(objects))
        base_rotations = get_base_rotation_per_asset(objects)

        world_poses = {
            obj: get_object_world_pose_from_layout(positions, orientations, obj, base_rotations) for obj in objects
        }
        # non-anchor objects with a RequiresReachability relation
        targets = self._select_reachability_targets(objects, anchors)
        if not targets:
            # The check is enabled but no movable object is stamped as a reachability target, so it passes every
            # layout trivially.
            if not self._warned_no_targets:
                print(
                    "[ReachabilityValidator] WARNING: enabled but resolved zero reachability targets; every layout "
                    "passes the IK check trivially. No reachability targets found in the task."
                )
                self._warned_no_targets = True
            return None
        robot_base_pose_w = world_poses.get(self._embodiment, self._configured_robot_base_pose_w)
        # The robot's own body is not an obstacle: cuRobo already carries it as collision spheres.
        cuboid_per_object = {
            obj: get_aabb_collision_cuboid_for_object(
                obj, world_poses[obj].position_xyz, world_poses[obj].rotation_xyzw
            )
            for obj in objects
            if obj is not self._embodiment
        }
        grasp_poses = torch.stack([
            top_down_grasp_pose_from_world_poses(
                world_poses[obj].position_xyz,
                world_poses[obj].rotation_xyzw,
                robot_base_pose_w.position_xyz,
                robot_base_pose_w.rotation_xyzw,
                self._grasp_z_offset,
                device=self._solver.device,
            )
            for obj in targets
        ])
        return CandidateLayoutGrasps(targets, grasp_poses, cuboid_per_object, robot_base_pose_w)

    def _solve_candidate_grasps(
        self, candidate_grasps: list[CandidateLayoutGrasps | None]
    ) -> list[SelectedGrasps | None]:
        """IK-solve every target grasp of every candidate layout, each against a world holding every object but that target.

        The tilts in ``GRASP_APPROACH_TILTS_RAD`` are tried in order, each only on the grasps no earlier tilt reached.

        Args:
            candidate_grasps: Per candidate layout, its grasps, or None when it has nothing to grasp.

        Returns:
            Per candidate layout, the selected grasp of each target, ordered like that layout's targets; None where
            the layout has nothing to grasp.
        """
        # Flatten to one IK problem per (layout, target): the target's grasp pose, the robot base pose, and the
        # obstacles of that layout (every object except the target itself, which the gripper must touch).
        problem_layout_indices: list[int] = []
        problem_obstacles: list[list[AABBCollisionCuboid]] = []
        problem_base_poses: list[Pose] = []
        problem_grasp_poses: list[torch.Tensor] = []
        for layout_index, layout_grasps in enumerate(candidate_grasps):
            if layout_grasps is None:
                continue
            for target_index, target in enumerate(layout_grasps.targets):
                problem_layout_indices.append(layout_index)
                problem_obstacles.append(
                    [cuboid for obj, cuboid in layout_grasps.cuboid_per_object.items() if obj is not target]
                )
                problem_base_poses.append(layout_grasps.robot_base_pose_w)
                problem_grasp_poses.append(layout_grasps.grasp_poses[target_index])
        if not problem_layout_indices:
            return [None] * len(candidate_grasps)
        top_down_grasp_poses = torch.stack(problem_grasp_poses)

        selected = None
        for tilt_rad in self._grasp_approach_tilts_rad:
            if selected is None:
                problem_indices = list(range(len(problem_layout_indices)))
            else:
                problem_indices = (~selected.ik.feasible).nonzero().squeeze(-1).tolist()
                if not problem_indices:
                    break
            grasp_poses = tilt_grasp_approach_away_from_base(top_down_grasp_poses[problem_indices], tilt_rad)
            ik = self._solve_grasps(
                grasp_poses,
                [problem_obstacles[i] for i in problem_indices],
                [problem_base_poses[i] for i in problem_indices],
            )
            grasps = SelectedGrasps(grasp_poses, torch.full_like(ik.position_error, tilt_rad), ik)
            if selected is None:
                selected = grasps
                continue
            # A retry replaces a problem's kept grasp when it is reachable, or else when it misses by less.
            is_better = ik.feasible | (ik.position_error < selected.ik.position_error[problem_indices])
            selected[torch.tensor(problem_indices, device=is_better.device)[is_better]] = grasps[is_better]

        # Split the per-problem selections back into one per layout: each layout owns the consecutive problems of
        # its targets.
        selected_grasps_per_layout: list[SelectedGrasps | None] = [None] * len(candidate_grasps)
        next_problem = 0
        for layout_index, layout_grasps in enumerate(candidate_grasps):
            if layout_grasps is None:
                continue
            problems = slice(next_problem, next_problem + len(layout_grasps.targets))
            next_problem = problems.stop
            selected_grasps_per_layout[layout_index] = selected[problems]
        return selected_grasps_per_layout

    def _solve_grasps(
        self,
        grasp_poses: torch.Tensor,
        obstacles_per_grasp: list[list[AABBCollisionCuboid]],
        base_pose_per_grasp: list[Pose],
    ) -> IKFeasibility:
        """IK-solve the end-effector link pose that puts the grasp point on each grasp.

        Args:
            grasp_poses: ``(n, 4, 4)`` grasp transforms in the robot base frame.
            obstacles_per_grasp: Collision cuboids of each grasp's own world.
            base_pose_per_grasp: World pose of the robot base for each grasp.

        Returns:
            One ``IKFeasibility`` with an entry per grasp, in order.
        """
        ee_link_poses = ee_link_pose_for_grasp(grasp_poses, self._t_E_G)
        results: list[IKFeasibility] = []
        for start in range(0, grasp_poses.shape[0], IK_MAX_BATCH_SIZE):
            chunk = slice(start, start + IK_MAX_BATCH_SIZE)
            base_poses = base_pose_per_grasp[chunk]
            self._solver.load_collision_worlds(
                obstacles_per_grasp[chunk],
                [pose.position_xyz for pose in base_poses],
                [pose.rotation_xyzw for pose in base_poses],
            )
            results.append(
                solve_ik_feasibility(
                    self._solver,
                    ee_link_poses[chunk],
                    position_threshold=self._ik_pos_threshold,
                    rotation_threshold=self._ik_rot_threshold,
                    require_collision_free=self._require_collision_free,
                )
            )
        return IKFeasibility.cat(results)

    def _visualize_layout(
        self, layout_grasps: CandidateLayoutGrasps, selected_grasps: SelectedGrasps, layout_index_within_batch: int
    ) -> None:
        """Draw one layout's selected grasps and IK errors in the placement visualizer, when it is on.

        Args:
            layout_grasps: The layout's targets and robot base pose.
            selected_grasps: Selected grasp of each target, ordered like the layout's targets.
            layout_index_within_batch: Index of the layout in its candidate batch.
        """
        if self._rerun_layer is None:
            return
        ik = selected_grasps.ik
        layout_index_across_batch = self._visualizer.get_layout_index_across_batch(layout_index_within_batch)
        self._rerun_layer.log_layout(
            layout_index_across_batch=layout_index_across_batch,
            robot_base_pos_w=layout_grasps.robot_base_pose_w.position_xyz,
            robot_base_quat_w_xyzw=layout_grasps.robot_base_pose_w.rotation_xyzw,
            target_names=[obj.name for obj in layout_grasps.targets],
            grasp_poses_base_frame=selected_grasps.grasp_poses,
            feasible=ik.feasible,
            position_error=ik.position_error,
            rotation_error=ik.rotation_error,
            # The pose the arm ended up in is what explains a rejection, so it is drawn alongside it.
            robot_spheres=robot_collision_spheres(self._solver, ik.joint_positions),
            muted_sphere_mask=hand_sphere_mask(self._solver) if self._require_collision_free else None,
        )

    def _record_failure(
        self, rejections: list[Rejection], targets: list[ObjectBase], selected_grasps: SelectedGrasps
    ) -> None:
        """Record a rejection for each target with no reachable grasp, with the IK errors of its closest grasp.

        When the closest grasp is within both IK thresholds, only a collision blocks it, and the detail says so.

        Args:
            rejections: Rejections to append to.
            targets: Reachability targets of one layout.
            selected_grasps: Selected grasp of each target, ordered like ``targets``.
        """
        ik = selected_grasps.ik
        for target_index, target in enumerate(targets):
            if ik.feasible[target_index].item():
                continue
            position_error = ik.position_error[target_index].item()
            rotation_error = ik.rotation_error[target_index].item()
            in_collision = position_error < self._ik_pos_threshold and rotation_error < self._ik_rot_threshold
            rejections.append(
                Rejection(
                    f"'{target.name}' {PlacementCheck.IK_REACHABLE}: grasp unreachable at every approach tilt",
                    detail=(
                        f"closest at tilt {selected_grasps.approach_tilts_rad[target_index].item():.3f} rad:"
                        f" IK position error {position_error:.3f} m, rotation error {rotation_error:.3f} rad"
                        + (", in collision" if in_collision else "")
                    ),
                )
            )

    def _select_reachability_targets(self, objects: list[ObjectBase], anchors: set[ObjectBase]) -> list[ObjectBase]:
        """Movable objects the task marked as reachability targets (carry a RequiresReachability relation)."""
        return [obj for obj in objects if obj not in anchors and obj.has_relation(RequiresReachability)]
