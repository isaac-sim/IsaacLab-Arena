# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Independent triangle-mesh checks for the robot, fixed mount, held object and required finger pads."""

from __future__ import annotations

import re
import trimesh


def collision_manager(meshes: list[tuple[str, trimesh.Trimesh]]):
    """Build an FCL manager; fail explicitly when the optional dependency is absent."""
    try:
        manager = trimesh.collision.CollisionManager()
    except ValueError as error:
        raise RuntimeError("Endpoint mesh checks require python-fcl. Install Arena's reachability extra.") from error
    for name, mesh in meshes:
        manager.add_object(name, mesh)
    return manager


def penetrating_contacts(manager, mesh, transform, tolerance: float) -> list[dict]:
    """Return contacts deeper than tolerance, preserving obstacle names and penetration depths."""
    hit, contacts = manager.in_collision_single(mesh, transform=transform, return_data=True)
    if not hit:
        return []
    return [
        {"names": sorted(contact.names), "depth_m": float(contact.depth)}
        for contact in contacts
        if contact.depth > tolerance
    ]


def check_mesh_endpoint(robot_meshes, object_mesh_O, T_W_O, world, cfg) -> dict:
    """Check placed robot meshes and object, allowing shallow contact only at every declared finger pad."""
    object_mesh_W = object_mesh_O.copy()
    object_mesh_W.apply_transform(T_W_O)
    target = collision_manager([("held_object", object_mesh_W)])
    robot_world = []
    unintended = []
    pad_distances = {pattern: [] for pattern in cfg.finger_pad_patterns}
    for path, mesh_B, T_W_B in robot_meshes:
        contacts = penetrating_contacts(world, mesh_B, T_W_B, cfg.world_penetration_tolerance_m)
        if contacts:
            robot_world.append({"robot_mesh": path, "contacts": contacts})
        matching = [pattern for pattern in pad_distances if re.search(pattern, path)]
        assert len(matching) <= 1, f"Finger pad patterns overlap on {path}"
        tolerance = cfg.pad_penetration_tolerance_m if matching else 0.0
        contacts = penetrating_contacts(target, mesh_B, T_W_B, tolerance)
        if contacts:
            unintended.append({"robot_mesh": path, "contacts": contacts})
        for pattern in matching:
            pad_distances[pattern].append(float(target.min_distance_single(mesh_B, transform=T_W_B)))
    distances = {pattern: min(values) if values else None for pattern, values in pad_distances.items()}
    pads_close = all(value is not None and value <= cfg.pad_distance_tolerance_m for value in distances.values())
    object_world = penetrating_contacts(world, object_mesh_W, None, cfg.world_penetration_tolerance_m)
    return {
        "passed": not robot_world and not unintended and not object_world and pads_close,
        "robot_world_contacts": robot_world,
        "unintended_robot_object_contacts": unintended,
        "object_world_contacts": object_world,
        "pad_distances_m": distances,
        "all_pads_close": pads_close,
    }
