# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for mesh-based collision detection: sphere decomposition, dispatch, and end-to-end solver."""

from __future__ import annotations

import math
import numpy as np
import torch
import trimesh

import pytest

from isaaclab_arena.relations.geometry.warp_mesh_manager import WarpMeshAndSphereCache, greedy_sphere_decomposition
from isaaclab_arena.relations.optimization.losses.relation_loss_strategies import NoCollisionLossStrategy
from isaaclab_arena.relations.optimization.relation_solver import RelationSolver
from isaaclab_arena.relations.relation_solver_params import CollisionMode, RelationSolverParams
from isaaclab_arena.relations.relations import IsAnchor, On
from isaaclab_arena.tests.dummy_object import DummyObject, make_candidate_batch
from isaaclab_arena.utils.bounding_box import AxisAlignedBoundingBox
from isaaclab_arena.utils.pose import Pose

try:
    import warp as wp

    wp.init()
    _WARP_AVAILABLE = True
except Exception:
    _WARP_AVAILABLE = False

requires_warp = pytest.mark.skipif(not _WARP_AVAILABLE, reason="Warp not available")


# Unit tests


def _make_cylinder(name: str, radius: float = 0.033, height: float = 0.1) -> DummyObject:
    mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=32)
    return DummyObject(
        name=name,
        bounding_box=AxisAlignedBoundingBox(
            min_point=(-radius, -radius, -height / 2),
            max_point=(radius, radius, height / 2),
        ),
        collision_mesh=mesh,
    )


def _make_box_obj(name: str, sx: float, sy: float, sz: float) -> DummyObject:
    mesh = trimesh.creation.box(extents=(sx, sy, sz))
    return DummyObject(
        name=name,
        bounding_box=AxisAlignedBoundingBox(
            min_point=(-sx / 2, -sy / 2, -sz / 2),
            max_point=(sx / 2, sy / 2, sz / 2),
        ),
        collision_mesh=mesh,
    )


def _make_table() -> DummyObject:
    mesh = trimesh.creation.box(extents=(1.0, 1.0, 0.05))
    table = DummyObject(
        name="table",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.5, -0.5, -0.025), max_point=(0.5, 0.5, 0.025)),
        collision_mesh=mesh,
    )
    table.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))
    table.add_relation(IsAnchor())
    return table


def _env_bboxes_for(
    positions: dict[DummyObject, tuple[float, float, float]],
) -> dict[DummyObject, AxisAlignedBoundingBox]:
    """Return default bboxes keyed by the positioned objects."""
    return {obj: obj.get_bounding_box() for obj in positions}


def _compute_no_overlap_loss_mesh_serial_for_test(
    state,
    mesh_cache,
    mesh_manager,
    orientations,
    clearance_m: float,
    slope: float,
) -> torch.Tensor:
    """Reference the pre-batching per-candidate mesh loss for equivalence testing."""
    from isaaclab_arena.relations.geometry.warp_sdf_kernels import clamp_sdf_sentinel, multi_mesh_sdf
    from isaaclab_arena.relations.optimization.losses.no_overlap_mesh import _rotate_bbox_extents
    from isaaclab_arena.utils.yaw import rotate_points_by_yaw_batch

    total_loss = torch.zeros(state.batch_size, device=state.device, dtype=torch.float32)
    num_pairs = mesh_cache.num_pairs

    for batch_idx in range(state.batch_size):
        subject_positions = torch.stack(
            [state.get_position(mesh_cache.pair_subject_objs[pair_idx])[batch_idx] for pair_idx in range(num_pairs)]
        )
        obstacle_positions = torch.stack([
            (
                mesh_cache.pair_fixed_obstacle_pos[pair_idx]
                if mesh_cache.pair_obstacle_is_fixed[pair_idx]
                else state.get_position(mesh_cache.pair_obstacle_objs[pair_idx])[batch_idx].detach()
            )
            for pair_idx in range(num_pairs)
        ])

        fixed_obstacle_yaws = mesh_cache.pair_fixed_obstacle_yaw
        has_any_yaw = orientations is not None or any(yaw != 0.0 for yaw in fixed_obstacle_yaws)
        if has_any_yaw:
            candidate_orientations = orientations[batch_idx] if orientations is not None else {}
            subject_yaws = torch.tensor(
                [
                    (
                        candidate_orientations.get(mesh_cache.pair_subject_objs[pair_idx], 0.0)
                        if mesh_cache.pair_subject_applies_yaw[pair_idx]
                        else 0.0
                    )
                    for pair_idx in range(num_pairs)
                ],
                dtype=torch.float32,
                device=state.device,
            )
            obstacle_yaws = torch.tensor(
                [
                    candidate_orientations.get(mesh_cache.pair_obstacle_objs[pair_idx], fixed_obstacle_yaws[pair_idx])
                    for pair_idx in range(num_pairs)
                ],
                dtype=torch.float32,
                device=state.device,
            )

        margins = mesh_cache.pair_max_radius + clearance_m
        subject_bbox_min = mesh_cache.pair_subject_bbox_min[:, batch_idx, :]
        subject_bbox_max = mesh_cache.pair_subject_bbox_max[:, batch_idx, :]
        obstacle_bbox_min = mesh_cache.pair_obstacle_bbox_min[:, batch_idx, :]
        obstacle_bbox_max = mesh_cache.pair_obstacle_bbox_max[:, batch_idx, :]
        if has_any_yaw:
            subject_bbox_yaws = torch.where(
                mesh_cache.pair_subject_bbox_includes_yaw,
                torch.zeros(num_pairs, device=state.device),
                subject_yaws,
            )
            obstacle_bbox_yaws = torch.where(
                mesh_cache.pair_obstacle_bbox_includes_yaw,
                torch.zeros(num_pairs, device=state.device),
                obstacle_yaws - mesh_cache.pair_fixed_obstacle_yaw_tensor,
            )
            subject_bbox_min, subject_bbox_max = _rotate_bbox_extents(
                subject_bbox_min, subject_bbox_max, subject_bbox_yaws
            )
            obstacle_bbox_min, obstacle_bbox_max = _rotate_bbox_extents(
                obstacle_bbox_min, obstacle_bbox_max, obstacle_bbox_yaws
            )

        subject_min = subject_positions + subject_bbox_min
        subject_max = subject_positions + subject_bbox_max
        obstacle_min = obstacle_positions + obstacle_bbox_min
        obstacle_max = obstacle_positions + obstacle_bbox_max
        separated = ((subject_min - margins.unsqueeze(1)) > obstacle_max).any(dim=1) | (
            (obstacle_min - margins.unsqueeze(1)) > subject_max
        ).any(dim=1)
        active_pair = ~separated
        if not active_pair.any():
            continue

        offsets = subject_positions - obstacle_positions
        active_idx = active_pair[mesh_cache.sphere_pair_id].nonzero(as_tuple=True)[0]
        active_pair_ids = mesh_cache.sphere_pair_id[active_idx]
        active_centers = mesh_cache.all_centers_local[active_idx]
        if has_any_yaw:
            active_centers = rotate_points_by_yaw_batch(active_centers, (subject_yaws - obstacle_yaws)[active_pair_ids])
            active_offsets = rotate_points_by_yaw_batch(offsets[active_pair_ids], -obstacle_yaws[active_pair_ids])
        else:
            active_offsets = offsets[active_pair_ids]
        active_centers = active_centers + active_offsets

        active_mesh_indices = wp.from_torch(mesh_cache.sphere_mesh_idx[active_idx].contiguous(), dtype=wp.int32)
        sdf_values = multi_mesh_sdf(active_centers, mesh_cache.mesh_id_array, active_mesh_indices)
        mesh_manager.warn_sdf_sentinel(sdf_values)
        penetration = torch.relu(mesh_cache.all_radii[active_idx] + clearance_m - clamp_sdf_sentinel(sdf_values))
        pair_sum = torch.zeros(num_pairs, device=state.device, dtype=penetration.dtype)
        pair_sum.index_add_(0, active_pair_ids, penetration)
        pair_mean = pair_sum / mesh_cache.pair_sphere_count
        total_loss[batch_idx] = slope * pair_mean[active_pair].sum()

    return total_loss


def test_sphere_decomposition_covers_surface():
    mesh = trimesh.creation.cylinder(radius=0.05, height=0.1, sections=32)
    spheres = greedy_sphere_decomposition(mesh, num_spheres=20, n_surface=500)
    assert spheres.shape[1] == 4
    assert spheres.shape[0] <= 20

    surface_pts = trimesh.sample.sample_surface(mesh, 200)[0]
    centers = spheres[:, :3]
    radii = spheres[:, 3]
    covered = 0
    for pt in surface_pts:
        dists = np.linalg.norm(centers - pt, axis=1)
        if (dists < radii).any():
            covered += 1
    coverage = covered / len(surface_pts)
    assert coverage > 0.8, f"Coverage only {coverage:.1%}"


@pytest.mark.parametrize("watertight", [True, False])
def test_sphere_decomposition_without_embree_preserves_input(monkeypatch, watertight):
    """Sphere decomposition works when Embree is unusable and leaves the source mesh intact."""
    if trimesh.ray.has_embree:
        from trimesh.ray.ray_pyembree import RayMeshIntersector as EmbreeIntersector

        def fail_embree_query(*args, **kwargs):
            raise RuntimeError("Embree is unavailable in this process")

        monkeypatch.setattr(EmbreeIntersector, "intersects_id", fail_embree_query)

    mesh = trimesh.creation.cylinder(radius=0.05, height=0.1, sections=32)
    if not watertight:
        mesh.update_faces(np.arange(1, len(mesh.faces)))
    vertices_before = mesh.vertices.copy()
    faces_before = mesh.faces.copy()
    ray_before = mesh.ray
    hull_before = mesh.convex_hull
    hull_ray_before = hull_before.ray

    spheres = greedy_sphere_decomposition(mesh, num_spheres=20, n_surface=500)

    assert 0 < len(spheres) <= 20
    assert np.isfinite(spheres).all()
    assert (spheres[:, 3] > 0).all()
    surface_pts = trimesh.sample.sample_surface(mesh, 200, seed=42)[0]
    distances = np.linalg.norm(surface_pts[:, None, :] - spheres[None, :, :3], axis=-1)
    assert (distances < spheres[None, :, 3]).any(axis=1).mean() > 0.8
    np.testing.assert_array_equal(mesh.vertices, vertices_before)
    np.testing.assert_array_equal(mesh.faces, faces_before)
    assert mesh.ray is ray_before
    assert mesh.convex_hull is hull_before
    assert hull_before.ray is hull_ray_before


def test_object_placer_aabb_proxy_uses_candidate_bbox():
    """Mesh validation builds AABB proxies from the candidate bbox."""
    from isaaclab_arena.relations.validation.pre_physics import NoOverlapValidator

    bbox = AxisAlignedBoundingBox(min_point=(-0.2, -0.1, -0.05), max_point=(0.2, 0.1, 0.05))
    proxy = NoOverlapValidator._collision_mesh_or_aabb_proxy(None, bbox)

    np.testing.assert_allclose(proxy.extents, [0.4, 0.2, 0.1], atol=1e-6)


def test_effective_yaw_ignores_placed_initial_pose_unless_allowed():
    """Placed non-anchors do not inherit initial_pose yaw unless the caller explicitly allows pose yaw."""
    from isaaclab_arena.relations.validation.pre_physics import NoOverlapValidator

    obj = _make_box_obj("placed", sx=0.1, sy=0.02, sz=0.05)
    obj.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, 0.7071068, 0.7071068)))

    assert NoOverlapValidator._effective_yaw(obj, orientations=None, use_pose_yaw=False) == 0.0
    assert NoOverlapValidator._effective_yaw(obj, orientations=None, use_pose_yaw=True) > 1.5


def test_mesh_broadphase_rotates_bbox_about_object_origin():
    """Mesh broadphase bbox rotation matches AxisAlignedBoundingBox origin-frame semantics."""
    from isaaclab_arena.relations.optimization.losses.no_overlap_mesh import _rotate_bbox_extents

    bbox = AxisAlignedBoundingBox(min_point=(0.1, -0.01, -0.02), max_point=(0.3, 0.01, 0.02))
    expected = bbox.rotated_around_z(torch.tensor([math.pi / 2]))
    min_point, max_point = _rotate_bbox_extents(bbox.min_point, bbox.max_point, torch.tensor([math.pi / 2]))

    torch.testing.assert_close(min_point, expected.min_point)
    torch.testing.assert_close(max_point, expected.max_point)


@requires_warp
def test_warp_mesh_caching():
    mesh = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    manager = WarpMeshAndSphereCache(num_spheres=10)
    m1 = manager.get_warp_mesh(mesh)
    m2 = manager.get_warp_mesh(mesh)
    assert m1 is m2


@requires_warp
def test_warp_mesh_cache_follows_mesh_content():
    """Equal-content meshes share a Warp mesh, and an in-place vertex edit builds a new one."""
    mesh = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    manager = WarpMeshAndSphereCache(num_spheres=10, device="cpu")
    warp_mesh = manager.get_warp_mesh(mesh)
    assert manager.get_warp_mesh(mesh.copy()) is warp_mesh

    mesh.vertices[:, 0] += 1.0
    assert manager.get_warp_mesh(mesh) is not warp_mesh


@requires_warp
def test_warp_mesh_raw_mesh_flag_skips_convex_hull(monkeypatch):
    """Raw background meshes should bypass convex-hull repair when explicitly requested."""
    mesh = trimesh.Trimesh(
        vertices=np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        ),
        faces=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64),
        process=False,
    )
    raw_obj = DummyObject(
        "raw_background",
        bounding_box=AxisAlignedBoundingBox(min_point=(0.0, 0.0, 0.0), max_point=(1.0, 1.0, 0.0)),
        collision_mesh=mesh,
    )
    raw_obj.repair_collision_mesh_non_watertight = False
    normal_obj = DummyObject(
        "normal_background",
        bounding_box=AxisAlignedBoundingBox(min_point=(0.0, 0.0, 0.0), max_point=(1.0, 1.0, 0.0)),
        collision_mesh=mesh,
    )

    def fail_convex_hull(self):
        raise RuntimeError("convex hull should not be requested for raw mesh objects")

    monkeypatch.setattr(trimesh.Trimesh, "convex_hull", property(fail_convex_hull))

    manager = WarpMeshAndSphereCache(device="cpu")
    manager.get_warp_mesh(mesh, obj=raw_obj)
    with pytest.raises(RuntimeError, match="convex hull"):
        manager.get_warp_mesh(mesh, obj=normal_obj)


def _batched_aabb_loss(strategy, clearance_m, child_pos, child_bbox, parent_world_bbox):
    """Helper: compute single-pair AABB loss via compute_loss_batched."""
    subject_min = (child_pos + child_bbox.min_point).unsqueeze(0).unsqueeze(0)
    subject_max = (child_pos + child_bbox.max_point).unsqueeze(0).unsqueeze(0)
    obstacle_min = parent_world_bbox.min_point.unsqueeze(0)
    obstacle_max = parent_world_bbox.max_point.unsqueeze(0)
    loss = strategy.compute_loss_batched(clearance_m, subject_min, subject_max, obstacle_min, obstacle_max)
    return loss.squeeze()


def test_aabb_zero_loss_well_separated():
    strategy = NoCollisionLossStrategy(slope=10.0)

    obj_a = _make_cylinder("a")
    obj_b = _make_cylinder("b")

    loss = _batched_aabb_loss(
        strategy,
        clearance_m=0.0,
        child_pos=torch.tensor([0.0, 0.0, 0.0]),
        child_bbox=obj_a.get_bounding_box(),
        parent_world_bbox=obj_b.get_bounding_box().translated((0.5, 0.0, 0.0)),
    )
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-5)


def test_aabb_positive_loss_fully_overlapping():
    strategy = NoCollisionLossStrategy(slope=10000.0)
    a = _make_cylinder("a")
    b = _make_cylinder("b")

    loss = _batched_aabb_loss(
        strategy,
        clearance_m=0.0,
        child_pos=torch.tensor([0.0, 0.0, 0.0]),
        child_bbox=a.get_bounding_box(),
        parent_world_bbox=b.get_bounding_box().translated((0.0, 0.0, 0.0)),
    )
    assert loss.item() > 0.0


def test_aabb_clearance_m_increases_loss():
    strategy = NoCollisionLossStrategy(slope=10000.0)
    a = _make_cylinder("a", radius=0.03)
    b = _make_cylinder("b", radius=0.03)
    child_pos = torch.tensor([0.0, 0.0, 0.0])
    parent_world_bbox = b.get_bounding_box().translated((0.07, 0.0, 0.0))

    loss_no_clearance = _batched_aabb_loss(
        strategy,
        clearance_m=0.0,
        child_pos=child_pos,
        child_bbox=a.get_bounding_box(),
        parent_world_bbox=parent_world_bbox,
    )
    loss_with_clearance = _batched_aabb_loss(
        strategy,
        clearance_m=0.05,
        child_pos=child_pos,
        child_bbox=a.get_bounding_box(),
        parent_world_bbox=parent_world_bbox,
    )
    assert loss_with_clearance.item() > loss_no_clearance.item()


# Integration tests


@requires_warp
def test_solver_separates_overlapping_cylinders_mesh_mode():
    table = _make_table()
    a = _make_cylinder("cyl_a")
    b = _make_cylinder("cyl_b")
    a.add_relation(On(table))
    b.add_relation(On(table))

    objects = [table, a, b]
    initial = [{table: (0.0, 0.0, 0.0), a: (0.0, 0.0, 0.03), b: (0.01, 0.0, 0.03)}]

    solver = RelationSolver(
        params=RelationSolverParams(
            collision_mode=CollisionMode.MESH, max_iters=200, convergence_threshold=1e-4, verbose=False
        )
    )
    result = solver.solve(objects, initial)[0]

    pos_a = np.array(result[a])
    pos_b = np.array(result[b])
    dist = np.linalg.norm(pos_a[:2] - pos_b[:2])
    # Must be separated by at least sum of radii (0.033 + 0.033 = 0.066)
    assert dist > 0.066, f"Cylinders not separated: dist={dist:.4f}, need > 0.066"


@requires_warp
def test_on_pairs_skipped_in_mesh_mode():
    table = _make_table()
    obj = _make_cylinder("can")
    obj.add_relation(On(table))

    objects = [table, obj]
    # Place can directly on table surface -- should converge without fighting On
    initial = [{table: (0.0, 0.0, 0.0), obj: (0.0, 0.0, 0.03)}]

    solver = RelationSolver(
        params=RelationSolverParams(
            collision_mode=CollisionMode.MESH, max_iters=100, convergence_threshold=1e-4, verbose=False
        )
    )
    result = solver.solve(objects, initial)[0]

    z = result[obj][2]
    assert 0.0 < z < 0.15, f"Object pushed too far: z={z}"


# Guard tests


@requires_warp
def test_random_yaw_mesh_mode_places_successfully():
    """random_yaw_init=True + CollisionMode.MESH should place objects without error."""
    from isaaclab_arena.relations.object_placer import ObjectPlacer
    from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams

    params = ObjectPlacerParams(
        solver_params=RelationSolverParams(
            collision_mode=CollisionMode.MESH,
            max_iters=50,
        ),
        random_yaw_init=True,
    )
    placer = ObjectPlacer(params=params)

    table = _make_table()
    cyl_a = _make_cylinder("a")
    cyl_b = _make_cylinder("b")
    cyl_a.add_relation(On(table))
    cyl_b.add_relation(On(table))

    results = placer.place([table, cyl_a, cyl_b])
    assert results[0].success


@requires_warp
def test_anchor_with_rotate_around_solution_rejected():
    """Anchor + RotateAroundSolution must fail loudly (not silently mismatch)."""
    from isaaclab_arena.relations.object_placer import ObjectPlacer
    from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena.relations.relations import RotateAroundSolution

    params = ObjectPlacerParams(
        solver_params=RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=5),
        random_yaw_init=True,
    )
    placer = ObjectPlacer(params=params)

    table = _make_table()
    table.add_relation(RotateAroundSolution(yaw_rad=0.5))
    child = _make_cylinder("child")
    child.add_relation(On(table))

    with pytest.raises(AssertionError, match="Anchor.*RotateAroundSolution"):
        placer.place([table, child])


def test_centers_in_target_frame_applies_both_yaws():
    """Net yaw = source - target; equal yaws cancel out."""

    from isaaclab_arena.relations.validation.pre_physics import NoOverlapValidator

    src = DummyObject(
        "src",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.1, -0.1, -0.1), max_point=(0.1, 0.1, 0.1)),
        collision_mesh=trimesh.creation.box(extents=(0.2, 0.2, 0.2)),
    )
    tgt = DummyObject(
        "tgt",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.1, -0.1, -0.1), max_point=(0.1, 0.1, 0.1)),
        collision_mesh=trimesh.creation.box(extents=(0.2, 0.2, 0.2)),
    )
    centers = torch.tensor([[0.10, 0.0, 0.0]])
    src_pos = torch.tensor([0.0, 0.0, 0.0])
    tgt_pos = torch.tensor([0.0, 0.0, 0.0])

    # No orientations: pass-through
    result = NoOverlapValidator._centers_in_target_frame(centers, src, tgt, src_pos, tgt_pos, None)
    assert torch.allclose(result, centers, atol=1e-6)

    # Source yaw=pi/2, target yaw=0: net rotation = pi/2
    result = NoOverlapValidator._centers_in_target_frame(centers, src, tgt, src_pos, tgt_pos, {src: math.pi / 2})
    assert abs(result[0, 0].item()) < 1e-5
    assert abs(result[0, 1].item() - 0.10) < 1e-5

    # Both at same yaw: net rotation = 0, centers unchanged (offset is zero here)
    result = NoOverlapValidator._centers_in_target_frame(
        centers, src, tgt, src_pos, tgt_pos, {src: math.pi / 2, tgt: math.pi / 2}
    )
    assert torch.allclose(result, centers, atol=1e-5)

    # A tilted target retains its heading in this yaw-only frame transform.
    half_roll, half_yaw = math.pi / 12, math.pi / 4
    tgt.set_initial_pose(
        Pose(
            position_xyz=(0.0, 0.0, 0.0),
            rotation_xyzw=(
                math.sin(half_roll) * math.cos(half_yaw),
                math.sin(half_roll) * math.sin(half_yaw),
                math.cos(half_roll) * math.sin(half_yaw),
                math.cos(half_roll) * math.cos(half_yaw),
            ),
        )
    )
    result = NoOverlapValidator._centers_in_target_frame(centers, src, tgt, src_pos, tgt_pos, None)
    assert torch.allclose(result, torch.tensor([[0.0, -0.1, 0.0]]), atol=1e-6)


@requires_warp
def test_object_placer_mesh_mode_end_to_end():
    from isaaclab_arena.relations.object_placer import ObjectPlacer
    from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams

    table = _make_table()
    a = _make_cylinder("cyl_a")
    b = _make_cylinder("cyl_b")
    a.add_relation(On(table))
    b.add_relation(On(table))

    params = ObjectPlacerParams(
        solver_params=RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=300, verbose=False),
        max_placement_attempts=5,
        verbose=False,
    )
    placer = ObjectPlacer(params=params)
    results = placer.place([table, a, b])
    assert results[0].success, f"Placement failed with loss={results[0].final_loss}"


@requires_warp
def test_validate_no_overlap_mesh_catches_overlap():
    from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena.relations.validation.pre_physics import NoOverlapValidator

    table = _make_table()
    a = _make_cylinder("cyl_a")
    b = _make_cylinder("cyl_b")
    a.add_relation(On(table))
    b.add_relation(On(table))

    params = ObjectPlacerParams(
        solver_params=RelationSolverParams(collision_mode=CollisionMode.MESH, verbose=False),
        verbose=False,
    )
    validator = NoOverlapValidator(params)

    # Overlapping positions
    positions = {table: (0.0, 0.0, 0.0), a: (0.0, 0.0, 0.05), b: (0.0, 0.0, 0.05)}
    assert not validator._validate_no_overlap_mesh(positions, _env_bboxes_for(positions), rejections=[])

    # Separated positions
    positions_sep = {table: (0.0, 0.0, 0.0), a: (0.2, 0.0, 0.05), b: (-0.2, 0.0, 0.05)}
    assert validator._validate_no_overlap_mesh(positions_sep, _env_bboxes_for(positions_sep), rejections=[])


@requires_warp
def test_validate_placement_mesh_mode_rejects_aabb_foreground_background_overlap():
    from isaaclab_arena.relations.object_placer import ObjectPlacer
    from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena.relations.validation.types import PlacementCheck

    table = _make_table()
    box = DummyObject(
        "aabb_only_box",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.05, -0.05, -0.05), max_point=(0.05, 0.05, 0.05)),
    )
    box.add_relation(On(table))
    background = _make_box_obj("mesh_background", 0.2, 0.2, 0.2)
    background.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.075), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))

    params = ObjectPlacerParams(
        solver_params=RelationSolverParams(collision_mode=CollisionMode.MESH, verbose=False),
        verbose=False,
    )
    placer = ObjectPlacer(params=params)
    env_bboxes = {table: table.get_bounding_box(), box: box.get_bounding_box()}

    overlapping = {table: (0.0, 0.0, 0.0), box: (0.0, 0.0, 0.075)}
    batch = make_candidate_batch([overlapping], [{}], [env_bboxes])
    placer._validation.validate_candidates(batch, [background])
    validation = batch.candidates[0].validation
    assert not validation.validation_results[PlacementCheck.NO_OVERLAP]

    clear = {table: (0.0, 0.0, 0.0), box: (0.3, 0.0, 0.075)}
    batch = make_candidate_batch([clear], [{}], [env_bboxes])
    placer._validation.validate_candidates(batch, [background])
    validation = batch.candidates[0].validation
    assert validation.validation_results[PlacementCheck.NO_OVERLAP]


@requires_warp
def test_validate_no_overlap_mesh_sentinel_fails(monkeypatch):
    """A sentinel SDF (no resolvable face) must fail validation, not certify collision-free."""
    from isaaclab_arena.relations.geometry import warp_sdf_kernels
    from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena.relations.validation.pre_physics import NoOverlapValidator

    table = _make_table()
    a = _make_cylinder("cyl_a")
    b = _make_cylinder("cyl_b")
    a.add_relation(On(table))
    b.add_relation(On(table))

    params = ObjectPlacerParams(
        solver_params=RelationSolverParams(collision_mode=CollisionMode.MESH, verbose=False),
        verbose=False,
    )
    validator = NoOverlapValidator(params)
    positions = {table: (0.0, 0.0, 0.0), a: (0.2, 0.0, 0.05), b: (-0.2, 0.0, 0.05)}
    env_bboxes = _env_bboxes_for(positions)
    assert validator._validate_no_overlap_mesh(positions, env_bboxes, rejections=[])

    # Force every query to hit the sentinel; the same separated layout must now fail.
    from isaaclab_arena.relations.validation import pre_physics as _pv_mod

    real_mesh_sdf = warp_sdf_kernels.mesh_sdf

    def fake_sdf(points, mesh):
        return torch.full_like(real_mesh_sdf(points, mesh), 1.0e6)

    monkeypatch.setattr(warp_sdf_kernels, "mesh_sdf", fake_sdf)
    monkeypatch.setattr(_pv_mod, "mesh_sdf", fake_sdf)
    assert not validator._validate_no_overlap_mesh(positions, env_bboxes, rejections=[])


@requires_warp
def test_validate_no_overlap_mesh_respects_anchor_yaw():
    """Validator must use anchor's initial_pose yaw (not identity) when checking overlap."""
    from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena.relations.validation.pre_physics import NoOverlapValidator

    table = _make_table()
    # Long thin anchor rotated 90° about Z
    anchor_mesh = trimesh.creation.box(extents=(0.2, 0.02, 0.05))
    anchor = DummyObject(
        "anchor",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.1, -0.01, -0.025), max_point=(0.1, 0.01, 0.025)),
        collision_mesh=anchor_mesh,
    )
    sz = math.sin(math.pi / 4)
    cz = math.cos(math.pi / 4)
    anchor.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.05), rotation_xyzw=(0.0, 0.0, sz, cz)))
    anchor.add_relation(IsAnchor())

    child = _make_cylinder("child", radius=0.012)
    child.add_relation(On(table))

    params = ObjectPlacerParams(
        solver_params=RelationSolverParams(collision_mode=CollisionMode.MESH, verbose=False),
        verbose=False,
    )
    validator = NoOverlapValidator(params)

    # Child at Y=0.02: outside unrotated anchor (half-width=0.01),
    # but inside rotated anchor (half-length=0.1 now spans Y).
    positions = {table: (0.0, 0.0, 0.0), anchor: (0.0, 0.0, 0.05), child: (0.0, 0.02, 0.05)}
    assert not validator._validate_no_overlap_mesh(
        positions, _env_bboxes_for(positions), rejections=[]
    ), "Validator should detect overlap with yawed anchor"


@requires_warp
def test_mesh_sdf_backward_gradient():
    """mesh_sdf backward gradient points toward the nearest face for an interior point."""
    from isaaclab_arena.relations.geometry.warp_sdf_kernels import mesh_sdf

    mesh = trimesh.creation.box(extents=(0.2, 0.2, 0.2))
    manager = WarpMeshAndSphereCache(num_spheres=10, device="cpu")
    warp_mesh = manager.get_warp_mesh(mesh)

    # Off-center point inside the box, closer to +X face
    points = torch.tensor([[0.08, 0.0, 0.0]], dtype=torch.float32, requires_grad=True)
    sdf = mesh_sdf(points, warp_mesh)
    assert sdf.item() < 0.0, "Point inside box should have negative SDF"

    sdf.backward()
    assert points.grad is not None
    grad = points.grad[0]
    assert grad[0].item() > 0.0, f"Gradient X should be positive (toward +X face), got {grad[0].item()}"
    assert abs(grad[0].item()) > abs(grad[1].item()), "X component should dominate (closest to +X face)"


@requires_warp
def test_solver_mesh_batch_size_two():
    table = _make_table()
    a = _make_cylinder("cyl_a")
    b = _make_cylinder("cyl_b")
    a.add_relation(On(table))
    b.add_relation(On(table))

    # Env 0: overlapping, Env 1: separated
    initial = [
        {table: (0.0, 0.0, 0.0), a: (0.0, 0.0, 0.05), b: (0.01, 0.0, 0.05)},
        {table: (0.0, 0.0, 0.0), a: (-0.2, 0.0, 0.05), b: (0.2, 0.0, 0.05)},
    ]

    solver = RelationSolver(
        params=RelationSolverParams(
            collision_mode=CollisionMode.MESH, max_iters=200, convergence_threshold=1e-4, verbose=False
        )
    )
    results = solver.solve([table, a, b], initial)
    assert len(results) == 2

    pos_a_0 = np.array(results[0][a])
    pos_b_0 = np.array(results[0][b])
    dist_0 = np.linalg.norm(pos_a_0[:2] - pos_b_0[:2])
    assert dist_0 > 0.06, f"Env 0: objects not separated, dist={dist_0:.4f}"

    pos_a_1 = np.array(results[1][a])
    pos_b_1 = np.array(results[1][b])
    dist_1 = np.linalg.norm(pos_a_1[:2] - pos_b_1[:2])
    assert dist_1 > 0.3, f"Env 1: separated objects moved too much, dist={dist_1:.4f}"


@requires_warp
def test_broadphase_skips_separated_pairs():
    table = _make_table()
    a = _make_cylinder("a", radius=0.03)
    b = _make_cylinder("b", radius=0.03)
    a.add_relation(On(table))
    b.add_relation(On(table))

    # Objects far apart — broadphase should filter them out
    initial = [{table: (0.0, 0.0, 0.0), a: (-0.4, 0.0, 0.05), b: (0.4, 0.0, 0.05)}]

    solver = RelationSolver(params=RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=0, verbose=False))
    solver.solve([table, a, b], initial)
    loss = solver.last_loss_per_env[0].item()

    # Compare with an overlapping case to confirm broadphase actually filters
    initial_overlap = [{table: (0.0, 0.0, 0.0), a: (0.0, 0.0, 0.05), b: (0.01, 0.0, 0.05)}]
    solver2 = RelationSolver(params=RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=0, verbose=False))
    solver2.solve([table, a, b], initial_overlap)
    loss_overlap = solver2.last_loss_per_env[0].item()

    assert loss_overlap > loss, "Overlapping case should have higher loss than separated"


@requires_warp
def test_broadphase_does_not_skip_overlapping_pairs():
    table = _make_table()
    a = _make_cylinder("a", radius=0.03)
    b = _make_cylinder("b", radius=0.03)
    a.add_relation(On(table))
    b.add_relation(On(table))

    # Overlapping: at same position
    initial = [{table: (0.0, 0.0, 0.0), a: (0.0, 0.0, 0.05), b: (0.0, 0.0, 0.05)}]

    solver = RelationSolver(params=RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=0, verbose=False))
    solver.solve([table, a, b], initial)
    loss = solver.last_loss_per_env[0].item()
    assert loss > 0.0, "Overlapping objects should produce nonzero loss"


@requires_warp
def test_object_collision_mode_can_force_bbox_in_mesh_solver():
    """Objects can opt out of mesh collision even when the solver default is MESH."""
    table = _make_table()
    a = _make_cylinder("a", radius=0.05)
    b = _make_cylinder("b", radius=0.05)
    a.collision_mode = CollisionMode.BBOX
    b.collision_mode = CollisionMode.BBOX
    a.add_relation(On(table))
    b.add_relation(On(table))

    initial = [{table: (0.0, 0.0, 0.0), a: (0.0, 0.0, 0.05), b: (0.02, 0.0, 0.05)}]

    solver = RelationSolver(params=RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=0, verbose=False))
    solver.solve([table, a, b], initial)

    assert solver._mesh_cache is None
    assert solver.last_loss_per_env[0].item() > 0.0


@requires_warp
def test_object_collision_mode_can_enable_mesh_in_bbox_solver():
    """An object can opt into mesh collision while the solver default remains BBOX."""
    table = _make_table()
    a = _make_cylinder("a", radius=0.05)
    b = _make_cylinder("b", radius=0.05)
    a.collision_mode = CollisionMode.MESH

    initial = [{table: (0.0, 0.0, 0.0), a: (0.0, 0.0, 0.2), b: (0.02, 0.0, 0.2)}]

    solver = RelationSolver(params=RelationSolverParams(collision_mode=CollisionMode.BBOX, max_iters=0, verbose=False))
    solver.solve([table, a, b], initial)

    assert solver._mesh_cache is not None
    assert solver._mesh_cache.num_pairs > 0
    assert solver.last_loss_per_env[0].item() > 0.0


@requires_warp
def test_mixed_mesh_aabb_uses_per_env_bbox_proxy():
    """AABB-only subjects paired with mesh targets use the candidate/env bbox, not the default bbox."""
    table = _make_table()
    source = DummyObject(
        "source",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.01, -0.01, -0.01), max_point=(0.01, 0.01, 0.01)),
    )
    target = _make_box_obj("target", sx=0.1, sy=0.1, sz=0.1)
    target.collision_mode = CollisionMode.MESH

    initial = [{table: (0.0, 0.0, 0.0), source: (0.0, 0.0, 0.2), target: (0.08, 0.0, 0.2)}]
    env_bboxes = {
        table: table.get_bounding_box(),
        source: AxisAlignedBoundingBox(min_point=(-0.06, -0.06, -0.01), max_point=(0.06, 0.06, 0.01)),
        target: target.get_bounding_box(),
    }

    solver = RelationSolver(params=RelationSolverParams(collision_mode=CollisionMode.BBOX, max_iters=0, verbose=False))
    solver.solve([table, source, target], initial, env_bboxes=env_bboxes)

    assert solver._mesh_cache is not None
    assert solver.last_loss_per_env[0].item() > 0.0


@requires_warp
def test_mixed_mesh_aabb_varying_proxy_uses_aabb_fallback():
    """Varying per-env AABB proxies stay on the AABB collision path."""
    table = _make_table()
    source = DummyObject(
        "source",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.01, -0.01, -0.01), max_point=(0.01, 0.01, 0.01)),
    )
    target = _make_box_obj("target", sx=0.05, sy=0.05, sz=0.05)
    target.collision_mode = CollisionMode.MESH

    initial = [
        {table: (0.0, 0.0, -1.0), source: (0.0, 0.0, 0.0), target: (0.25, 0.0, 0.0)},
        {table: (0.0, 0.0, -1.0), source: (0.0, 0.0, 0.0), target: (0.25, 0.0, 0.0)},
    ]
    env_bboxes = {
        table: table.get_bounding_box(),
        source: AxisAlignedBoundingBox(
            min_point=torch.tensor([[-0.01, -0.01, -0.01], [-0.3, -0.3, -0.01]]),
            max_point=torch.tensor([[0.01, 0.01, 0.01], [0.3, 0.3, 0.01]]),
        ),
        target: target.get_bounding_box(),
    }

    solver = RelationSolver(
        params=RelationSolverParams(collision_mode=CollisionMode.BBOX, clearance_m=0.0, max_iters=0, verbose=False)
    )
    solver.solve([table, source, target], initial, env_bboxes=env_bboxes)

    losses = solver.last_loss_per_env
    assert losses[1].item() > losses[0].item()
    assert solver._last_no_overlap_pair_count > 0


@requires_warp
def test_yawed_aabb_proxy_validation_is_not_double_rotated():
    """AABB proxy spheres built from yaw-expanded bboxes must not rotate by source yaw again."""
    from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena.relations.validation.pre_physics import NoOverlapValidator

    source = DummyObject(
        "source",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.2, -0.01, -0.025), max_point=(0.2, 0.01, 0.025)),
    )
    source.collision_mode = CollisionMode.BBOX
    target = _make_box_obj("target", sx=0.05, sy=0.05, sz=0.05)
    target.collision_mode = CollisionMode.MESH

    positions = {source: (0.0, 0.0, 0.0), target: (0.0, 0.15, 0.0)}
    env_bboxes = {
        source: source.get_bounding_box().rotated_around_z(torch.tensor([math.pi / 2])),
        target: target.get_bounding_box(),
    }
    validator = NoOverlapValidator(
        ObjectPlacerParams(solver_params=RelationSolverParams(collision_mode=CollisionMode.BBOX, verbose=False))
    )

    assert not validator._validate_no_overlap_mesh(
        positions, env_bboxes, orientations={source: math.pi / 2}, rejections=[]
    )


@requires_warp
def test_yawed_aabb_proxy_solver_loss_is_not_double_rotated():
    """Solver mixed mesh/AABB loss uses yaw-expanded proxy bboxes without rotating them again."""
    table = _make_table()
    source = DummyObject(
        "source",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.2, -0.01, -0.025), max_point=(0.2, 0.01, 0.025)),
    )
    source.collision_mode = CollisionMode.BBOX
    target = _make_box_obj("target", sx=0.05, sy=0.05, sz=0.05)
    target.collision_mode = CollisionMode.MESH
    initial = [{table: (0.0, 0.0, -1.0), source: (0.0, 0.0, 0.0), target: (0.0, 0.15, 0.0)}]
    env_bboxes = {
        table: table.get_bounding_box(),
        source: source.get_bounding_box().rotated_around_z(torch.tensor([math.pi / 2])),
        target: target.get_bounding_box(),
    }

    solver = RelationSolver(params=RelationSolverParams(collision_mode=CollisionMode.BBOX, max_iters=0, verbose=False))
    solver.solve(
        [table, source, target],
        initial,
        env_bboxes=env_bboxes,
        env_bboxes_include_yaw=True,
        orientations=[{source: math.pi / 2}],
    )

    assert solver.last_loss_per_env[0].item() > 0.0


@requires_warp
def test_yawed_aabb_proxy_solver_loss_rotates_unexpanded_bbox():
    """Direct solver calls rotate AABB proxy spheres when bboxes are not pre-expanded."""
    table = _make_table()
    source = DummyObject(
        "source",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.2, -0.01, -0.025), max_point=(0.2, 0.01, 0.025)),
    )
    source.collision_mode = CollisionMode.BBOX
    target = _make_box_obj("target", sx=0.05, sy=0.05, sz=0.05)
    target.collision_mode = CollisionMode.MESH
    initial = [{table: (0.0, 0.0, -1.0), source: (0.0, 0.0, 0.0), target: (0.0, 0.15, 0.0)}]
    env_bboxes = {table: table.get_bounding_box(), source: source.get_bounding_box(), target: target.get_bounding_box()}

    solver = RelationSolver(params=RelationSolverParams(collision_mode=CollisionMode.BBOX, max_iters=0, verbose=False))
    solver.solve([table, source, target], initial, env_bboxes=env_bboxes, orientations=[{source: math.pi / 2}])

    assert solver.last_loss_per_env[0].item() > 0.0


@requires_warp
def test_validate_no_overlap_mesh_respects_yawed_collision_object():
    """Passive mesh obstacles use their fixed initial_pose yaw during validation."""
    from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena.relations.validation.pre_physics import NoOverlapValidator

    source = DummyObject(
        "source",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.01, -0.01, -0.01), max_point=(0.01, 0.01, 0.01)),
    )
    source.collision_mode = CollisionMode.BBOX
    obstacle = _make_box_obj("obstacle", sx=0.2, sy=0.02, sz=0.05)
    obstacle.collision_mode = CollisionMode.MESH
    sz = math.sin(math.pi / 4)
    cz = math.cos(math.pi / 4)
    obstacle.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, sz, cz)))
    positions = {source: (0.0, 0.05, 0.0)}
    env_bboxes = {source: source.get_bounding_box()}
    validator = NoOverlapValidator(
        ObjectPlacerParams(solver_params=RelationSolverParams(collision_mode=CollisionMode.BBOX, verbose=False))
    )

    assert not validator._validate_no_overlap_mesh(positions, env_bboxes, collision_objects=[obstacle], rejections=[])


@requires_warp
def test_solver_mesh_loss_broadphase_respects_yawed_collision_object():
    """Fixed mesh obstacle bboxes still rotate when placed-object bboxes are yaw-expanded."""
    table = _make_table()
    source = DummyObject(
        "source",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.01, -0.01, -0.01), max_point=(0.01, 0.01, 0.01)),
    )
    source.collision_mode = CollisionMode.BBOX
    obstacle = _make_box_obj("obstacle", sx=0.2, sy=0.02, sz=0.05)
    obstacle.collision_mode = CollisionMode.MESH
    sz = math.sin(math.pi / 4)
    cz = math.cos(math.pi / 4)
    obstacle.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=(0.0, 0.0, sz, cz)))
    initial = [{table: (0.0, 0.0, -1.0), source: (0.0, 0.05, 0.0)}]
    env_bboxes = {table: table.get_bounding_box(), source: source.get_bounding_box()}

    solver = RelationSolver(params=RelationSolverParams(collision_mode=CollisionMode.BBOX, max_iters=0, verbose=False))
    solver.solve([table, source], initial, env_bboxes=env_bboxes, orientations=[{}], collision_objects=[obstacle])

    assert solver.last_loss_per_env[0].item() > 0.0


_YAW_0_XYZW = (0.0, 0.0, 0.0, 1.0)
_YAW_90_XYZW = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
_YAW_180_XYZW = (0.0, 0.0, 1.0, 0.0)
# A long thin bar's bounds: long along X, or along Y once turned a quarter.
_BAR_ALONG_X = AxisAlignedBoundingBox(min_point=(-0.2, -0.01, -0.025), max_point=(0.2, 0.01, 0.025))
_BAR_ALONG_Y = AxisAlignedBoundingBox(min_point=(-0.01, -0.2, -0.025), max_point=(0.01, 0.2, 0.025))


class _ReferenceLikeObject(DummyObject):
    """Dummy object whose bounds, like an ObjectReference's, already include its own yaw in its parent's axes."""

    parent_rotation_xyzw = _YAW_0_XYZW
    """Rotation of the parent's axes, which the bounds are expressed in."""

    def get_bounding_box_rotation(self) -> tuple[float, float, float, float]:
        """Return the parent rotation."""
        return self.parent_rotation_xyzw


@requires_warp
@pytest.mark.parametrize(
    "is_reference, parent_rotation_xyzw, bounding_box, rotation_xyzw, position_xyz, subject_offset_xyz",
    [
        # A prim long along its own X, yawed 90° in an unrotated parent: its bounds are long along the parent's Y.
        pytest.param(True, _YAW_0_XYZW, _BAR_ALONG_Y, _YAW_90_XYZW, (0.0, 0.0, 0.0), (0.0, 0.1, 0.0), id="reference"),
        pytest.param(
            True, _YAW_0_XYZW, _BAR_ALONG_Y, _YAW_90_XYZW, (1.0, 2.0, 0.0), (0.0, 0.1, 0.0), id="reference_off_origin"
        ),
        # The same prim in a parent yawed 90°: the pose yaw is 180°, so the bar lies along world X.
        pytest.param(
            True,
            _YAW_90_XYZW,
            _BAR_ALONG_Y,
            _YAW_180_XYZW,
            (0.0, 0.0, 0.0),
            (0.1, 0.0, 0.0),
            id="reference_yawed_parent",
        ),
        # A plain anchor's bounds are in its own frame, so the pose yaw turns them.
        pytest.param(False, None, _BAR_ALONG_X, _YAW_90_XYZW, (0.5, -0.3, 0.0), (0.0, 0.1, 0.0), id="plain_anchor"),
    ],
)
def test_mesh_broadphase_keeps_a_subject_inside_a_fixed_obstacle(
    is_reference, parent_rotation_xyzw, bounding_box, rotation_xyzw, position_xyz, subject_offset_xyz
):
    """A subject inside a yawed fixed obstacle's mesh, but outside a wrongly rotated or placed box, still gets loss."""
    obstacle_type = _ReferenceLikeObject if is_reference else DummyObject
    obstacle = obstacle_type(
        "obstacle", bounding_box=bounding_box, collision_mesh=trimesh.creation.box(extents=(0.4, 0.02, 0.05))
    )
    if is_reference:
        obstacle.parent_rotation_xyzw = parent_rotation_xyzw
    obstacle.set_initial_pose(Pose(position_xyz=position_xyz, rotation_xyzw=rotation_xyzw))
    obstacle.add_relation(IsAnchor())
    subject = _make_box_obj("subject", sx=0.02, sy=0.02, sz=0.02)
    subject_position_xyz = tuple(t + offset for t, offset in zip(position_xyz, subject_offset_xyz))
    initial = [{obstacle: position_xyz, subject: subject_position_xyz}]

    solver = RelationSolver(params=RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=0, verbose=False))
    solver.solve([obstacle, subject], initial)

    assert solver.last_loss_per_env[0].item() > 0.0, "Broad phase must keep a subject that penetrates the mesh"


@requires_warp
@pytest.mark.parametrize(
    "rotation_xyzw, orientation_yaw, child_xy",
    [
        # The bar turns from +X to +Y.
        pytest.param(_YAW_0_XYZW, math.pi / 2, (0.0, 0.1), id="from_zero_yaw"),
        # The bar turns from +Y to -X. Turning its bounds by the whole override, or the wrong way, misses the child.
        pytest.param(_YAW_90_XYZW, math.pi, (-0.1, 0.0), id="from_a_quarter_turn"),
    ],
)
def test_mesh_broadphase_follows_an_orientations_yaw_for_a_fixed_obstacle(rotation_xyzw, orientation_yaw, child_xy):
    """An orientations yaw for an anchor turns its broad-phase box along with its mesh."""
    table = _make_table()
    # A bar running from its origin along its own +X, so its bounds are off-centre.
    bar_mesh = trimesh.creation.box(extents=(0.2, 0.02, 0.05))
    bar_mesh.apply_translation((0.1, 0.0, 0.0))
    target = DummyObject(
        "target",
        bounding_box=AxisAlignedBoundingBox(min_point=(0.0, -0.01, -0.025), max_point=(0.2, 0.01, 0.025)),
        collision_mesh=bar_mesh,
    )
    target.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.05), rotation_xyzw=rotation_xyzw))
    target.add_relation(IsAnchor())
    child = _make_cylinder("child", radius=0.015)
    child.add_relation(On(table))
    # Beyond the culling margin of the unturned bar, but inside its mesh once it is turned.
    initial = [{table: (0.0, 0.0, 0.0), target: (0.0, 0.0, 0.05), child: (*child_xy, 0.05)}]

    losses = []
    for orientations in (None, [{target: orientation_yaw, child: 0.0}]):
        solver = RelationSolver(
            params=RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=0, verbose=False)
        )
        solver.solve([table, target, child], initial, orientations=orientations)
        losses.append(solver.last_loss_per_env[0].item())

    loss_unturned, loss_turned = losses
    assert loss_turned > loss_unturned, f"Turning the bar into the child must add loss, got {losses}"


@requires_warp
def test_multi_mesh_sdf_distinct_meshes():
    """Regression: mesh_indices routing could silently query only mesh 0."""
    from isaaclab_arena.relations.geometry.warp_sdf_kernels import multi_mesh_sdf

    # Tall cylinder vs flat box — maximally different SDF at the query point.
    cylinder = trimesh.creation.cylinder(radius=0.05, height=0.3, sections=32)
    box = trimesh.creation.box(extents=(0.4, 0.4, 0.02))
    mgr = WarpMeshAndSphereCache(num_spheres=10, device="cpu")

    warp_cyl = mgr.get_warp_mesh(cylinder)
    warp_box = mgr.get_warp_mesh(box)

    mesh_id_array = wp.array([warp_cyl.id, warp_box.id], dtype=wp.uint64, device="cpu")

    # Point at origin: inside cylinder (depth ~0.05), inside box (depth ~0.01)
    p = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)

    idx_cyl = wp.array([0], dtype=wp.int32, device="cpu")
    sdf_cyl = multi_mesh_sdf(p, mesh_id_array, idx_cyl)

    idx_box = wp.array([1], dtype=wp.int32, device="cpu")
    sdf_box = multi_mesh_sdf(p, mesh_id_array, idx_box)

    # Both inside (negative), but cylinder is much deeper
    assert sdf_cyl.item() < -0.03, f"Expected deep inside cylinder, got {sdf_cyl.item()}"
    assert sdf_box.item() < 0.0
    assert sdf_cyl.item() < sdf_box.item(), "Cylinder should be deeper than flat box at origin"


@requires_warp
def test_multi_mesh_sdf_backward():
    from isaaclab_arena.relations.geometry.warp_sdf_kernels import multi_mesh_sdf

    mesh = trimesh.creation.cylinder(radius=0.05, height=0.1, sections=32)
    mgr = WarpMeshAndSphereCache(num_spheres=10, device="cpu")
    warp_mesh = mgr.get_warp_mesh(mesh)

    mesh_id_array = wp.array([warp_mesh.id], dtype=wp.uint64, device="cpu")
    mesh_indices = wp.array([0], dtype=wp.int32, device="cpu")

    # Point at (0.02, 0, 0): inside cylinder (r=0.05), closest face in +X direction.
    points = torch.tensor([[0.02, 0.0, 0.0]], dtype=torch.float32, requires_grad=True)
    sdf = multi_mesh_sdf(points, mesh_id_array, mesh_indices)
    sdf.backward()

    assert points.grad is not None
    assert torch.isfinite(points.grad).all()
    assert points.grad[0, 0].item() > 0.1, f"Expected +x gradient, got {points.grad[0].tolist()}"


@requires_warp
def test_solver_target_only_yaw():
    """Target-only yaw must affect collision detection (catches missing parent rotation)."""
    table = _make_table()
    # Long thin box: if rotated 90° around Z, its collision footprint changes axis
    target = _make_box_obj("target", sx=0.2, sy=0.02, sz=0.05)
    target.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.05)))
    target.add_relation(IsAnchor())

    child = _make_cylinder("child", radius=0.015)
    child.add_relation(On(table))

    # Place child next to target's long axis (Y=0.03). Without target rotation,
    # this is well outside the 0.02/2 half-width in Y → no collision.
    # With target rotated 90°, the 0.2/2=0.1 half-extent now spans Y → collision.
    initial = [{table: (0.0, 0.0, 0.0), target: (0.0, 0.0, 0.05), child: (0.0, 0.03, 0.05)}]

    solver_no_rot = RelationSolver(
        params=RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=0, verbose=False)
    )
    solver_no_rot.solve([table, target, child], initial, orientations=None)
    loss_no_rot = solver_no_rot.last_loss_per_env[0].item()

    # Target rotated 90° around Z: child is now inside target's mesh
    orientations_rotated = [{target: math.pi / 2, child: 0.0}]
    solver_rot = RelationSolver(
        params=RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=0, verbose=False)
    )
    solver_rot.solve([table, target, child], initial, orientations=orientations_rotated)
    loss_rot = solver_rot.last_loss_per_env[0].item()

    assert (
        loss_rot > loss_no_rot + 1.0
    ), f"Target yaw=90° should dramatically increase collision loss (got {loss_rot:.2f} vs {loss_no_rot:.2f})"


@requires_warp
def test_anchor_initial_pose_yaw_affects_collision():
    """Anchor Z-yaw baked in initial_pose (no orientations dict) must affect SDF queries."""
    table = _make_table()
    # Long thin anchor: 0.2 x 0.02 — rotation changes which axis is long
    target_mesh = trimesh.creation.box(extents=(0.2, 0.02, 0.05))
    target = DummyObject(
        "target",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.1, -0.01, -0.025), max_point=(0.1, 0.01, 0.025)),
        collision_mesh=target_mesh,
    )
    # Bake 90° Z-yaw into initial_pose (not via orientations dict)
    sz = math.sin(math.pi / 4)
    cz = math.cos(math.pi / 4)
    target.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.05), rotation_xyzw=(0.0, 0.0, sz, cz)))
    target.add_relation(IsAnchor())

    child = _make_cylinder("child", radius=0.012)
    child.add_relation(On(table))

    # Child at Y=0.02: outside unrotated target (half-width=0.01), inside rotated (half-length=0.1)
    initial = [{table: (0.0, 0.0, 0.0), target: (0.0, 0.0, 0.05), child: (0.0, 0.02, 0.05)}]

    solver = RelationSolver(params=RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=0, verbose=False))
    solver.solve([table, target, child], initial, orientations=None)
    loss_yawed = solver.last_loss_per_env[0].item()

    # Same geometry with identity anchor — should have lower loss
    target_id = DummyObject(
        "target_id",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.1, -0.01, -0.025), max_point=(0.1, 0.01, 0.025)),
        collision_mesh=target_mesh,
    )
    target_id.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.05)))
    target_id.add_relation(IsAnchor())
    initial_id = [{table: (0.0, 0.0, 0.0), target_id: (0.0, 0.0, 0.05), child: (0.0, 0.02, 0.05)}]

    solver_id = RelationSolver(
        params=RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=0, verbose=False)
    )
    solver_id.solve([table, target_id, child], initial_id, orientations=None)
    loss_identity = solver_id.last_loss_per_env[0].item()

    assert loss_yawed > loss_identity + 1.0, (
        "Yawed anchor (from initial_pose) should produce higher collision "
        f"(got {loss_yawed:.2f} vs identity {loss_identity:.2f})"
    )


@requires_warp
def test_aabb_gate_does_not_reject_diagonal_cylinders():
    """Regression: MESH-mode validator accepts cylinders whose AABBs overlap but meshes don't."""
    from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena.relations.optimization.placement_candidate_batch import (
        PlacementCandidate,
        PlacementCandidateBatch,
    )
    from isaaclab_arena.relations.validation.pre_physics import NoOverlapValidator

    table = _make_table()
    # r=0.05, b at (0.09, 0.09): AABB overlap (0.09 < 2*0.05=0.10) but geometric
    # distance = 0.127 > sum-of-radii 0.10 + sphere_radius 0.01, plenty of margin.
    a = _make_cylinder("a", radius=0.05, height=0.1)
    b = _make_cylinder("b", radius=0.05, height=0.1)
    a.add_relation(On(table))
    b.add_relation(On(table))

    params = ObjectPlacerParams(
        solver_params=RelationSolverParams(collision_mode=CollisionMode.MESH, verbose=False),
        verbose=False,
    )
    validator = NoOverlapValidator(params)

    positions = {table: (0.0, 0.0, 0.0), a: (0.0, 0.0, 0.05), b: (0.09, 0.09, 0.05)}

    # Sanity: AABB check without skip_mesh_pairs REJECTS this layout
    env_bboxes = {obj: obj.get_bounding_box() for obj in positions}
    batch = PlacementCandidateBatch([PlacementCandidate(0, 0, positions, {}, env_bboxes)])
    assert validator._validate_no_overlap(batch, [], skip_mesh_pairs=False, rejections=[]) == [
        False
    ], "Sanity check failed: AABB should reject diagonal cylinders"

    # With skip_mesh_pairs=True (MESH mode), AABB validator skips this pair
    assert validator._validate_no_overlap(batch, [], skip_mesh_pairs=True, rejections=[]) == [
        True
    ], "AABB validator with skip_mesh_pairs should accept this pair"

    # Mesh validator accepts (cylinders don't actually overlap)
    assert validator._validate_no_overlap_mesh(
        positions, env_bboxes, rejections=[]
    ), "Mesh validator should accept diagonal cylinders that don't geometrically overlap"


def test_broadphase_does_not_falsely_cull_yawed_elongated_pair():
    """Elongated objects at ~90° yaw whose unrotated AABBs are separated must still produce loss.

    Regression for double-rotation in the broadphase: if bboxes were rotated twice,
    the second rotation could recover the unrotated shape and falsely mark the pair separated.
    """
    table = _make_table()
    # Elongated boxes: 0.4m long, 0.02m wide
    a_mesh = trimesh.creation.box(extents=(0.4, 0.02, 0.05))
    b_mesh = trimesh.creation.box(extents=(0.4, 0.02, 0.05))
    a = DummyObject(
        "a",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.2, -0.01, -0.025), max_point=(0.2, 0.01, 0.025)),
        collision_mesh=a_mesh,
    )
    b = DummyObject(
        "b",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.2, -0.01, -0.025), max_point=(0.2, 0.01, 0.025)),
        collision_mesh=b_mesh,
    )
    a.add_relation(On(table))
    b.add_relation(On(table))

    # Place b offset in X by 0.05: unrotated AABBs overlap (half-width 0.2+0.2 > 0.05),
    # but if we yaw both by pi/2 the unrotated AABB (width 0.02) would be separated.
    yaw = math.pi / 2
    initial = [{table: (0.0, 0.0, 0.0), a: (0.0, 0.0, 0.05), b: (0.05, 0.0, 0.05)}]
    orientations = [{a: yaw, b: yaw}]

    solver = RelationSolver(params=RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=0, verbose=False))
    solver.solve([table, a, b], initial, orientations=orientations)
    loss = solver.last_loss_per_env[0].item()
    assert loss > 0.0, "Broadphase must not falsely cull yawed elongated pairs that genuinely collide"


@requires_warp
def test_mesh_mode_queries_aabb_subject_against_mesh_background():
    """AABB-only placed objects should still collide against mesh background obstacles in MESH mode."""
    table = _make_table()
    box = DummyObject(
        "aabb_only_box",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.05, -0.05, -0.05), max_point=(0.05, 0.05, 0.05)),
    )
    box.add_relation(On(table))
    background = _make_box_obj("mesh_background", 0.2, 0.2, 0.2)
    background.set_initial_pose(Pose(position_xyz=(0.0, 0.0, 0.05), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)))

    initial = [{table: (0.0, 0.0, 0.0), box: (0.0, 0.0, 0.05)}]
    solver = RelationSolver(params=RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=0, verbose=False))
    solver.solve([table, box], initial, collision_objects=[background])

    assert solver._mesh_cache is not None
    assert any(
        subject is box and obstacle is background
        for subject, obstacle in zip(solver._mesh_cache.pair_subject_objs, solver._mesh_cache.pair_obstacle_objs)
    )
    assert solver.last_loss_per_env[0].item() > 0.0
    assert solver._last_no_overlap_pair_count == 0


@requires_warp
def test_mesh_mode_scores_background_collision_object():
    """Aggregated background meshes participate in MESH-mode solve and validation."""
    from isaaclab_arena.relations.geometry.background_collision_object import FixedCollisionObject
    from isaaclab_arena.relations.object_placer import ObjectPlacer
    from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams

    table = _make_table()
    box = DummyObject(
        "aabb_only_box",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.05, -0.05, -0.05), max_point=(0.05, 0.05, 0.05)),
    )
    box.add_relation(On(table))
    background = FixedCollisionObject(trimesh.creation.box(extents=(0.2, 0.2, 0.2)))

    initial = [{table: (0.0, 0.0, 0.0), box: (0.0, 0.0, 0.05)}]
    solver_params = RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=0, verbose=False)
    solver = RelationSolver(params=solver_params)
    solver.solve([table, box], initial, collision_objects=[background])

    params = ObjectPlacerParams(solver_params=solver_params)
    batch = make_candidate_batch(
        [{table: (0.0, 0.0, 0.0), box: (0.0, 0.0, 0.05)}],
        [{}],
        [{table: table.get_bounding_box(), box: box.get_bounding_box()}],
    )
    ObjectPlacer(params=params)._validation.validate_candidates(batch, [background])
    validation = batch.candidates[0].validation

    assert solver.last_loss_per_env[0].item() > 0.0
    assert not validation.do_all_required_validation_checks_pass()


@requires_warp
def test_mesh_mode_scores_mixed_mesh_aabb_placed_pair():
    """A mesh object and AABB-only placed object should not fall out of both collision paths."""
    table = _make_table()
    mesh_box = _make_box_obj("mesh_box", 0.1, 0.1, 0.1)
    aabb_box = DummyObject(
        "aabb_only_box",
        bounding_box=AxisAlignedBoundingBox(min_point=(-0.05, -0.05, -0.05), max_point=(0.05, 0.05, 0.05)),
    )
    mesh_box.add_relation(On(table))
    aabb_box.add_relation(On(table))

    initial = [{table: (0.0, 0.0, 0.0), mesh_box: (0.0, 0.0, 0.05), aabb_box: (0.0, 0.0, 0.05)}]
    solver = RelationSolver(params=RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=0, verbose=False))
    solver.solve([table, mesh_box, aabb_box], initial)

    assert solver.last_loss_per_env[0].item() > 0.0
    assert solver._mesh_cache is not None
    assert any(
        subject is aabb_box and obstacle is mesh_box
        for subject, obstacle in zip(solver._mesh_cache.pair_subject_objs, solver._mesh_cache.pair_obstacle_objs)
    )
    assert solver._last_no_overlap_pair_count == 0


@requires_warp
def test_batched_mesh_loss_matches_test_only_serial_oracle():
    """Batched mesh loss matches the former serial calculation for losses and position gradients."""
    from isaaclab_arena.relations.geometry.background_collision_object import FixedCollisionObject
    from isaaclab_arena.relations.optimization.losses.no_overlap_mesh import compute_no_overlap_loss_mesh
    from isaaclab_arena.relations.optimization.relation_solver_state import RelationSolverState

    table = _make_table()
    a = _make_box_obj("box_a", sx=0.16, sy=0.06, sz=0.08)
    b = _make_box_obj("box_b", sx=0.12, sy=0.04, sz=0.08)
    a.add_relation(On(table))
    b.add_relation(On(table))
    background = FixedCollisionObject(trimesh.creation.box(extents=(0.2, 0.2, 0.2)))

    initial = [
        {table: (0.0, 0.0, 0.0), a: (0.0, 0.0, 0.04), b: (0.03, 0.01, 0.04)},
        {table: (0.0, 0.0, 0.0), a: (-0.45, 0.0, 0.04), b: (0.45, 0.0, 0.04)},
        {table: (0.0, 0.0, 0.0), a: (0.02, -0.02, 0.04), b: (0.28, 0.0, 0.04)},
        {table: (0.0, 0.0, 0.0), a: (-0.04, 0.02, 0.04), b: (0.04, -0.01, 0.04)},
    ]
    orientations = [
        {a: 0.0, b: 0.0},
        {a: math.pi / 2, b: -math.pi / 4},
        {a: math.pi / 6, b: math.pi / 3},
        {a: -math.pi / 2, b: math.pi},
    ]

    solver = RelationSolver(params=RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=0, verbose=False))
    solver.solve([table, a, b], initial, orientations=orientations, collision_objects=[background])
    assert solver._mesh_cache is not None
    assert solver._mesh_manager is not None
    assert any(solver._mesh_cache.pair_obstacle_is_fixed)

    state = RelationSolverState(
        [table, a, b],
        initial,
        device=solver._mesh_cache.all_centers_local.device,
        collision_objects=[background],
    )
    assert state.optimizable_positions is not None
    clearance = solver.params.clearance_m
    slope = solver._no_collision_strategy.slope

    batched_loss = compute_no_overlap_loss_mesh(
        state,
        solver._mesh_cache,
        solver._mesh_manager,
        orientations,
        clearance,
        slope,
        False,
    )
    serial_loss = _compute_no_overlap_loss_mesh_serial_for_test(
        state,
        solver._mesh_cache,
        solver._mesh_manager,
        orientations,
        clearance,
        slope,
    )

    assert batched_loss[0] > 0.0
    assert batched_loss[1] == 0.0
    torch.testing.assert_close(batched_loss, serial_loss, rtol=1e-4, atol=1e-5)

    batched_loss.sum().backward(retain_graph=True)
    batched_grad = state.optimizable_positions.grad.detach().clone()
    state.optimizable_positions.grad = None
    serial_loss.sum().backward()
    serial_grad = state.optimizable_positions.grad.detach().clone()
    torch.testing.assert_close(batched_grad, serial_grad, rtol=1e-4, atol=1e-5)


def test_tilted_clutter_requires_bbox_collision():
    from isaaclab_arena.relations.object_placer import ObjectPlacer
    from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams
    from isaaclab_arena.relations.relations import ClutterOn, RotateAroundSolution
    from isaaclab_arena.relations.validation.types import PlacementCheck

    support = _make_table()
    rods = [_make_box_obj(f"rod_{i}", 0.8, 0.04, 0.04) for i in range(2)]
    # A 5 cm release region forces the tilted 4 cm footprints to overlap in XY,
    # so vertical separation is required regardless of the sampled positions.
    for rod in rods:
        rod.relations = [ClutterOn(support, spread=0.05, random_yaw=False), RotateAroundSolution(pitch_rad=math.pi / 2)]
    params = ObjectPlacerParams(
        solver_params=RelationSolverParams(collision_mode=CollisionMode.MESH, max_iters=0, verbose=False),
        enabled_checks={PlacementCheck.NO_OVERLAP, PlacementCheck.CLUTTER_ON_RELATION},
        max_placement_attempts=1,
        apply_positions_to_objects=False,
        placement_seed=42,
    )
    with pytest.raises(AssertionError, match="rod_0.*CollisionMode.BBOX"):
        ObjectPlacer(params).place([support, *rods])
    # An object-level mesh override must not bypass the restriction.
    params.solver_params.collision_mode = CollisionMode.BBOX
    rods[0].collision_mode = CollisionMode.MESH
    with pytest.raises(AssertionError, match="rod_0.*CollisionMode.BBOX"):
        ObjectPlacer(params).place([support, *rods])
    rods[0].collision_mode = CollisionMode.BBOX
    result = ObjectPlacer(params).place([support, *rods])[0]
    assert result.success
    bounds = [
        rod.get_bounding_box().rotated_by_quat((0, 2**-0.5, 0, 2**-0.5)).translated(result.positions[rod])
        for rod in rods
    ]
    assert all(float(box.min_point[0, 2]) >= 0.025 for box in bounds)
    # The seed decides whether the rods are released side by side or stacked, and in which order, so only
    # require that the rotated bounds do not intersect.
    assert not bool(bounds[0].overlaps(bounds[1]).item())
