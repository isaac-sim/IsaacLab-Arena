# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Pose USD articulation geometry without spawning a simulation.

Placement geometry is computed before an Isaac Lab articulation exists, so runtime link poses are
unavailable. This USD-joint implementation also avoids requiring a separate CuRobo kinematics
configuration for every embodiment. Matrices follow USD's row-vector convention:
``point_parent = point_local @ matrix``.
"""

from __future__ import annotations

import numpy as np
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from isaaclab_arena_relations.utils.usd.pose import get_prim_scale_in_spawned_asset

_AXIS_VECTORS: dict[str, Gf.Vec3d] = {
    "X": Gf.Vec3d(1.0, 0.0, 0.0),
    "Y": Gf.Vec3d(0.0, 1.0, 0.0),
    "Z": Gf.Vec3d(0.0, 0.0, 1.0),
}


def find_owning_rigid_body_prim(prim: Usd.Prim) -> Usd.Prim:
    """Return the nearest rigid body at or above prim, or an invalid prim when there is none."""
    while prim and not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        prim = prim.GetParent()
    return prim


def articulation_joint_prims(root_prim: Usd.Prim) -> dict[str, Usd.Prim]:
    """Return movable joint prims under root_prim, keyed by joint name."""
    joint_prims: dict[str, Usd.Prim] = {}
    for prim in Usd.PrimRange(root_prim):
        if not prim.IsA(UsdPhysics.RevoluteJoint) and not prim.IsA(UsdPhysics.PrismaticJoint):
            continue
        name = prim.GetName()
        assert name not in joint_prims, (
            f"Duplicate joint name '{name}' under {root_prim.GetPath()}:"
            f" {joint_prims[name].GetPath()} and {prim.GetPath()}."
        )
        joint_prims[name] = prim
    return joint_prims


def resolve_joint_pos_patterns(
    joint_names: Iterable[str],
    joint_pos: Mapping[str, float],
) -> dict[str, float]:
    """Expand Isaac Lab-style joint keys against the joint names an articulation actually has.

    Isaac Lab full-matches ``init_state.joint_pos`` keys as regexes, so one key such as
    ``"right_outer.*"`` sets several joints at once. Keys matching no joint are dropped rather than
    rejected, because a config may name joints only some variants of an asset carry; those joints
    stay at zero.

    Args:
        joint_names: Joint names the articulation has.
        joint_pos: Joint positions keyed by exact joint name or by regex.

    Returns:
        Joint positions keyed by exact joint name. Later keys win where patterns overlap.
    """
    names = list(joint_names)
    resolved: dict[str, float] = {}
    for pattern, value in joint_pos.items():
        for name in names:
            if name == pattern or re.fullmatch(pattern, name):
                resolved[name] = float(value)
    return resolved


def adjust_prismatic_joint_positions_for_spawn_scale(
    joint_prims: Mapping[str, Usd.Prim],
    joint_pos: Mapping[str, float],
    spawn_scale: Sequence[float],
) -> dict[str, float]:
    """Return Isaac Lab joint positions in the units an asset's USD joints move in.

    Isaac Lab applies prismatic positions in metres of the spawned asset, while a USD prismatic joint translates in
    its body0 frame, which the spawn scale and any scale authored inside the asset both stretch. Revolute positions
    stay in radians.

    Args:
        joint_prims: Movable joint prims keyed by joint name, as returned by articulation_joint_prims.
        joint_pos: Joint positions keyed by exact joint name.
        spawn_scale: Per-axis scale the asset is spawned with.

    Returns:
        Joint positions keyed by joint name, in the units compute_posed_prim_world_deltas expects.
    """
    usd_joint_pos = dict(joint_pos)
    for name, position in joint_pos.items():
        joint_prim = joint_prims[name]
        if position == 0.0 or not joint_prim.IsA(UsdPhysics.PrismaticJoint):
            continue
        stage = joint_prim.GetStage()
        body0_paths = UsdPhysics.Joint(joint_prim).GetBody0Rel().GetTargets()
        body0_target = stage.GetPrimAtPath(body0_paths[0]) if body0_paths else stage.GetDefaultPrim()
        body0_prim = find_owning_rigid_body_prim(body0_target) or body0_target
        body0_scale = get_prim_scale_in_spawned_asset(body0_prim, spawn_scale)
        assert np.allclose(body0_scale, body0_scale[0]), f"Prismatic joint '{name}' requires a uniform scale."
        usd_joint_pos[name] = position / body0_scale[0]
    return usd_joint_pos


def compute_posed_prim_world_deltas(
    stage: Usd.Stage,
    root_prim_path: str,
    joint_pos: Mapping[str, float],
) -> dict[str, np.ndarray]:
    """Return the world-transform delta that posing at joint_pos applies to each articulated body.

    A point already in stage world space moves to its posed location via ``point @ delta`` for the
    delta of the body it belongs to. Bodies absent from the result do not move, so a caller resolves
    a geometry prim's delta from its nearest ancestor present in the mapping.

    Joints not named in joint_pos are posed at zero. Revolute values are radians, matching Isaac
    Lab rather than USD's degrees. Prismatic values are distances in the joint's body0 frame, so that
    body's scale applies to them. They coincide with metres for an unscaled body in a USD authored at
    ``metersPerUnit = 1``; adjust_prismatic_joint_positions_for_spawn_scale converts Isaac Lab
    positions into them.

    Args:
        stage: Stage holding the articulation.
        root_prim_path: Prim path to search for joints and bodies under.
        joint_pos: Joint positions keyed by joint name.

    Returns:
        Row-vector 4x4 world deltas keyed by body prim path.
    """
    root_prim = stage.GetPrimAtPath(root_prim_path)
    assert root_prim, f"No prim found at path {root_prim_path}"

    joint_prims = articulation_joint_prims(root_prim)
    unknown_joints = set(joint_pos) - set(joint_prims)
    assert not unknown_joints, (
        f"Joint positions name joints absent under {root_prim_path}: {sorted(unknown_joints)}."
        f" Available joints: {sorted(joint_prims)}."
    )

    edges = _joint_edges(root_prim, joint_prims, joint_pos)
    if not edges:
        return {}

    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    default_prim = stage.GetDefaultPrim()
    if default_prim:
        # Rest transforms include the default prim's transform, which Isaac Lab replaces at spawn. Splitting them
        # into rigid and scale parts is only exact when that transform's scale commutes with rotations.
        default_prim_scale = np.linalg.norm(
            np.array(xform_cache.GetLocalToWorldTransform(default_prim))[:3, :3], axis=1
        )
        assert np.allclose(default_prim_scale, default_prim_scale[0]), (
            f"Posing requires a uniform scale on the default prim {default_prim.GetPath()}, "
            f"got {default_prim_scale.tolist()}."
        )
    rest_transforms: dict[str, np.ndarray] = {}
    for path in {path for edge in edges for path in (edge.parent, edge.child) if path}:
        prim = stage.GetPrimAtPath(path)
        assert prim, f"Joint references a missing prim: {path}"
        rest_transforms[path] = np.array(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
    posed_transforms = _propagate_joint_motion(edges, rest_transforms)
    return {path: np.linalg.inv(rest_transforms[path]) @ posed for path, posed in posed_transforms.items()}


def resolve_prim_world_delta(prim_path: str, body_deltas: Mapping[str, np.ndarray]) -> np.ndarray | None:
    """Return the delta of the nearest ancestor of prim_path in body_deltas, or None if unposed."""
    candidate = prim_path
    while candidate and candidate != "/":
        if candidate in body_deltas:
            return body_deltas[candidate]
        candidate = candidate.rsplit("/", 1)[0]
    return None


@dataclass(frozen=True, slots=True)
class _JointEdge:
    """A parent-to-child articulation link with the motion its joint applies."""

    parent: str
    """Prim path of the joint's body0, empty when the joint attaches to the world."""

    child: str
    """Prim path of the joint's body1."""

    motion: np.ndarray
    """Row-vector 4x4 mapping the child joint frame into the parent joint frame."""

    local_0: np.ndarray
    """Row-vector 4x4 mapping the joint frame into body0."""

    local_1: np.ndarray
    """Row-vector 4x4 mapping the joint frame into body1."""


def _joint_edges(
    root_prim: Usd.Prim,
    joint_prims: Mapping[str, Usd.Prim],
    joint_pos: Mapping[str, float],
) -> list[_JointEdge]:
    """Build the articulation's parent-to-child edges, including fixed joints that carry no motion."""
    root_sdf_path = root_prim.GetPath()
    joint_pos_by_path = {prim.GetPath().pathString: joint_pos.get(name, 0.0) for name, prim in joint_prims.items()}

    edges: list[_JointEdge] = []
    for prim in Usd.PrimRange(root_prim):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint_path = prim.GetPath().pathString
        parent, child = _joint_body_paths(prim)
        # Compare path components: a plain prefix test would also match a sibling root's children.
        if child is None or not Sdf.Path(child).HasPrefix(root_sdf_path):
            continue
        if joint_path in joint_pos_by_path:
            motion = _joint_motion(prim, joint_pos_by_path[joint_path])
        else:
            motion = np.eye(4)
        parent, local_0 = _joint_frame_in_body(prim.GetStage(), parent, _joint_local_frame(prim, index=0))
        child, local_1 = _joint_frame_in_body(prim.GetStage(), child, _joint_local_frame(prim, index=1))
        edges.append(
            _JointEdge(
                parent=parent if parent is not None else "",
                child=child,
                motion=motion,
                local_0=local_0,
                local_1=local_1,
            )
        )
    return edges


def _joint_frame_in_body(stage: Usd.Stage, target_path: str | None, T_T_J: np.ndarray) -> tuple[str | None, np.ndarray]:
    """Express joint frame J, authored in the joint's target prim T, in the rigid body B that owns T.

    Args:
        stage: Stage holding the joint.
        target_path: Path of the joint's body0 or body1 target, None for a world attachment.
        T_T_J: Row-vector 4x4 mapping the joint frame J into the target T.

    Returns:
        The owning body's path and T_B_J. The path is target_path when T is itself a rigid body or has no
        rigid body above it.
    """
    if target_path is None:
        return target_path, T_T_J
    target = stage.GetPrimAtPath(target_path)
    body = find_owning_rigid_body_prim(target)
    if not body or body == target:
        return target_path, T_T_J
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    T_B_T = np.array(cache.GetLocalToWorldTransform(target) * cache.GetLocalToWorldTransform(body).GetInverse())
    R_B_T = np.array(Gf.Matrix4d().SetRotate(Gf.Transform(Gf.Matrix4d(T_B_T.tolist())).GetRotation()))
    # T_B_T may scale; J keeps its rigid orientation, and only its origin takes the scale.
    T_B_J = T_T_J @ R_B_T
    T_B_J[3, :3] = (T_T_J[3] @ T_B_T)[:3]
    return body.GetPath().pathString, T_B_J


def _propagate_joint_motion(
    edges: list[_JointEdge],
    rest_transforms: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Walk the articulation outward from its roots, composing each joint's motion."""
    edges_by_parent: dict[str, list[_JointEdge]] = {}
    for edge in edges:
        edges_by_parent.setdefault(edge.parent, []).append(edge)

    child_paths = {edge.child for edge in edges}
    root_paths = [edge.parent for edge in edges if edge.parent not in child_paths]
    assert root_paths, "articulation has no root body: every body is a joint child, so it is fully cyclic"

    # Split each rest transform into rest = scale @ rigid, a rigid pose preceded by the body's scale.
    # Joint motion moves bodies rigidly, so it composes the rigid poses; each body's scale is reapplied
    # to its posed transform.
    rigid_transforms: dict[str, np.ndarray] = {"": np.eye(4)}
    scale_transforms: dict[str, np.ndarray] = {"": np.eye(4)}
    for path, rest in rest_transforms.items():
        rotation = Gf.Transform(Gf.Matrix4d(rest.tolist())).GetRotation()
        rigid = np.array(Gf.Matrix4d().SetRotate(rotation), dtype=np.float64)
        rigid[3, :3] = rest[3, :3]
        rigid_transforms[path] = rigid
        scale_transforms[path] = rest @ np.linalg.inv(rigid)

    posed: dict[str, np.ndarray] = {}
    queue: list[tuple[str, np.ndarray]] = []
    for path in dict.fromkeys(root_paths):
        # A world-attached joint has no body0 prim, so its parent frame is the stage origin.
        parent_world = rigid_transforms[path]
        if path:
            posed[path] = rest_transforms[path]
        queue.append((path, parent_world))

    while queue:
        parent_path, parent_world = queue.pop()
        for edge in edges_by_parent.get(parent_path, ()):
            # Closed loops reach a body through a second joint: Agibot's gripper four-bars, Galbot's
            # fixed suction-cup mount. Keep the first path to the body and drop the loop closure, as
            # PhysX also poses a spanning tree and enforces the remaining joint as a constraint.
            if edge.child in posed:
                continue
            # Joint frame offsets and prismatic travel are authored in the bodies' unscaled coordinates.
            # Convert them to the rigid frames: scale each offset by its body's scale, and the travel by the
            # parent's scale along the joint axis.
            parent_scale = scale_transforms[parent_path]
            child_scale = scale_transforms[edge.child]
            local_0 = edge.local_0.copy()
            local_1 = edge.local_1.copy()
            local_0[3, :3] = local_0[3, :3] @ parent_scale[:3, :3]
            local_1[3, :3] = local_1[3, :3] @ child_scale[:3, :3]
            motion = edge.motion.copy()
            distance = np.linalg.norm(motion[3, :3])
            if distance > 0.0:
                axis_B = (motion[3, :3] / distance) @ local_0[:3, :3]
                motion[3, :3] *= np.linalg.norm(axis_B @ parent_scale[:3, :3])
            child_world = np.linalg.inv(local_1) @ motion @ local_0 @ parent_world
            posed[edge.child] = child_scale @ child_world
            queue.append((edge.child, child_world))
    return posed


def _joint_body_paths(joint_prim: Usd.Prim) -> tuple[str | None, str | None]:
    """Return the (body0, body1) prim paths a joint connects, using None for a world attachment."""
    joint = UsdPhysics.Joint(joint_prim)
    body_paths: list[str | None] = []
    for relationship in (joint.GetBody0Rel(), joint.GetBody1Rel()):
        targets = relationship.GetTargets() if relationship else []
        body_paths.append(targets[0].pathString if targets else None)
    return body_paths[0], body_paths[1]


def _joint_local_frame(joint_prim: Usd.Prim, index: int) -> np.ndarray:
    """Return the joint frame relative to the joint's body at index (0 or 1)."""
    joint = UsdPhysics.Joint(joint_prim)
    position_attr = joint.GetLocalPos0Attr() if index == 0 else joint.GetLocalPos1Attr()
    rotation_attr = joint.GetLocalRot0Attr() if index == 0 else joint.GetLocalRot1Attr()
    position = position_attr.Get() or Gf.Vec3f(0.0, 0.0, 0.0)
    rotation = rotation_attr.Get() or Gf.Quatf(1.0, 0.0, 0.0, 0.0)
    quaternion = Gf.Quatd(float(rotation.GetReal()), Gf.Vec3d(*rotation.GetImaginary()))
    matrix = Gf.Matrix4d()
    matrix.SetTransform(Gf.Rotation(quaternion), Gf.Vec3d(*position))
    return np.array(matrix, dtype=np.float64)


def _joint_motion(joint_prim: Usd.Prim, value: float) -> np.ndarray:
    """Return the motion a movable joint applies at value, in its own joint frame."""
    axis_token = (
        UsdPhysics.RevoluteJoint(joint_prim).GetAxisAttr().Get()
        if joint_prim.IsA(UsdPhysics.RevoluteJoint)
        else UsdPhysics.PrismaticJoint(joint_prim).GetAxisAttr().Get()
    )
    axis = _AXIS_VECTORS.get(axis_token or "X")
    assert axis is not None, f"Joint {joint_prim.GetPath()} has unsupported axis '{axis_token}'."

    matrix = Gf.Matrix4d()
    if joint_prim.IsA(UsdPhysics.RevoluteJoint):
        matrix.SetRotate(Gf.Rotation(axis, np.degrees(value)))
    else:
        matrix.SetTranslate(axis * value)
    return np.array(matrix, dtype=np.float64)
