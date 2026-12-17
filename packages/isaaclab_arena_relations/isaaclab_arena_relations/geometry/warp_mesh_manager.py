# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Warp mesh management and greedy sphere decomposition for mesh-based collision."""

from __future__ import annotations

import numpy as np
import torch
import trimesh
from collections import defaultdict
from collections.abc import Collection
from heapq import heappop, heappush
from typing import TYPE_CHECKING

import warp as wp

from isaaclab_arena_relations.geometry.warp_sdf_kernels import has_sdf_sentinel, sdf_sentinel_count

if TYPE_CHECKING:
    from isaaclab_arena_relations.geometry.collision_object import CollisionObject


def _mesh_content_hash(mesh: trimesh.Trimesh) -> int:
    """Content-based hash for a trimesh. Safe across GC cycles unlike id().

    Trimesh caches the hash and recomputes it only after the vertex or face arrays change.
    """
    return hash(mesh)


def greedy_sphere_decomposition(
    mesh: trimesh.Trimesh,
    num_spheres: int = 30,
    sphere_radius: float = 0.01,
    n_candidates: int = 200,
    n_surface: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Decompose a mesh into bounding spheres via greedy set-cover.

    Args:
        mesh: Input trimesh (must be watertight or convex-hull-repairable).
        num_spheres: Maximum number of output spheres.
        sphere_radius: Inflation added to tangent sphere radii (safety margin).
        n_candidates: Number of candidate sphere centers sampled.
        n_surface: Number of surface points for coverage tracking.
        seed: RNG seed for reproducible surface sampling.

    Returns:
        (K, 4) array of [cx, cy, cz, radius] in mesh-local frame. K <= num_spheres.
    """
    n_candidates = max(num_spheres, n_candidates)
    n_surface = max(n_candidates, n_surface)

    rng = np.random.default_rng(seed)
    points = trimesh.sample.sample_surface(mesh, n_surface, seed=rng)[0]
    cloud = trimesh.PointCloud(points)

    source_mesh = mesh if mesh.is_watertight else mesh.convex_hull
    # Embree can segfault during placement in Kit. The cause is unknown: it does not depend on the mesh or on the
    # number of calls. Ray-cast against a separate mesh that uses trimesh's triangle intersector instead.
    work_mesh = trimesh.Trimesh(source_mesh.vertices, source_mesh.faces, process=False, use_embree=False)
    candidates = points[:n_candidates]
    try:
        centers, radii = trimesh.proximity.max_tangent_sphere(work_mesh, candidates)
    except (IndexError, ValueError) as e:
        print(f"  [SphereDecomp] max_tangent_sphere failed ({e}), using uniform fallback — coverage may be poor")
        centers = candidates[:num_spheres]
        radii = np.full(len(centers), sphere_radius)
        return np.column_stack([centers, radii])

    radii = radii + sphere_radius

    max_radius = np.linalg.norm(mesh.extents) / 2
    valid = (radii <= max_radius) & np.isfinite(radii)
    centers, radii = centers[valid], radii[valid]

    if len(centers) == 0:
        print("  [SphereDecomp] All tangent spheres filtered (degenerate mesh?) — using uniform fallback")
        pts = points[:num_spheres]
        return np.column_stack([pts, np.full(len(pts), sphere_radius)])

    outgoing: dict[int, set[int]] = defaultdict(set)
    incoming: dict[int, set[int]] = defaultdict(set)
    for idx, (center, radius) in enumerate(zip(centers, radii)):
        covered = cloud.kdtree.query_ball_point(center, r=radius, eps=1e-6)
        for pt_idx in covered:
            outgoing[idx].add(pt_idx)
            incoming[pt_idx].add(idx)

    selected: list[int] = []
    queue: list[tuple[int, int]] = []
    for idx in outgoing:
        heappush(queue, (-len(outgoing[idx]), idx))

    while queue and len(selected) < num_spheres:
        neg_count, idx = heappop(queue)
        if len(outgoing[idx]) != -neg_count:
            heappush(queue, (-len(outgoing[idx]), idx))
            continue
        if neg_count == 0:
            break
        for pt_idx in list(outgoing[idx]):
            for other_idx in incoming[pt_idx]:
                outgoing[other_idx].discard(pt_idx)
        selected.append(idx)

    if not selected:
        print("  [SphereDecomp] Set-cover selected 0 spheres — using uniform fallback")
        pts = points[:num_spheres]
        return np.column_stack([pts, np.full(len(pts), sphere_radius)])

    return np.column_stack([centers[selected], radii[selected]])


class WarpMeshAndSphereCache:
    """Cache for Warp BVH meshes and sphere decompositions."""

    def __init__(
        self,
        num_spheres: int = 30,
        sphere_radius: float = 0.01,
        device: str = "cuda:0",
    ):
        self._num_spheres = num_spheres
        self._sphere_radius = sphere_radius
        self._device = device
        self._warp_mesh_cache: dict[tuple, wp.Mesh] = {}
        self._sphere_cache: dict[tuple, torch.Tensor] = {}
        self._trimesh_cache: dict[tuple, trimesh.Trimesh | ValueError | None] = {}
        self._sentinel_warned: bool = False
        self._raw_open_mesh_warned: set[tuple] = set()

    def reset_sentinel_warning(self) -> None:
        """Re-arm for a new solve/validation pass."""
        self._sentinel_warned = False

    def warn_sdf_sentinel(self, sdf_values: torch.Tensor) -> None:
        """Warn (once per pass) if any query hit the no-face sentinel."""
        if self._sentinel_warned:
            return
        if has_sdf_sentinel(sdf_values):
            self._sentinel_warned = True
            n_bad = sdf_sentinel_count(sdf_values)
            print(
                f"  [MeshSDF] WARNING: {n_bad}/{len(sdf_values)} sphere queries returned sentinel SDF "
                "(no mesh face found). Collision detection may be incomplete for these points."
            )

    def get_collision_mesh(
        self,
        obj: CollisionObject,
        excluded_prim_paths: Collection[str] = (),
    ) -> trimesh.Trimesh | None:
        """Return the collision mesh, or ``None`` when loading it from its source fails."""
        if obj.get_collision_mesh_source() is None:
            assert not excluded_prim_paths, "Prim exclusions require an object whose mesh loads from a source."
            return obj.get_collision_mesh()

        try:
            return self.get_collision_mesh_or_raise(obj, excluded_prim_paths)
        except (OSError, ValueError):
            return None

    def get_collision_mesh_or_raise(
        self,
        obj: CollisionObject,
        excluded_prim_paths: Collection[str] = (),
    ) -> trimesh.Trimesh | None:
        """Return the collision mesh while preserving the errors of loading it from its source."""
        source = obj.get_collision_mesh_source()
        if source is None:
            assert not excluded_prim_paths, "Prim exclusions require an object whose mesh loads from a source."
            return obj.get_collision_mesh()

        exclusions = tuple(sorted(excluded_prim_paths))
        key = (source, exclusions)
        if key not in self._trimesh_cache:
            try:
                self._trimesh_cache[key] = source.load_mesh(exclusions)
            except ValueError as e:
                print(f"  [WarpMeshAndSphereCache] Could not extract mesh for '{obj.name}': {e}")
                self._trimesh_cache[key] = e
            except OSError as e:
                # Transient: file I/O failure, don't cache so next call retries.
                print(f"  [WarpMeshAndSphereCache] Could not extract mesh for '{obj.name}': {e}")
                raise
        result = self._trimesh_cache[key]
        if isinstance(result, ValueError):
            raise result
        return result

    @property
    def device(self) -> str:
        """Target Warp device string (e.g. 'cuda:0', 'cpu')."""
        return self._device

    def _cache_key(self, mesh: trimesh.Trimesh, obj: CollisionObject | None = None) -> tuple:
        """Compute cache key. Uses the object's mesh source when it has one, content hash otherwise."""
        repair_non_watertight = obj.repair_collision_mesh_non_watertight if obj is not None else True
        source = obj.get_collision_mesh_source() if obj is not None else None
        if source is not None:
            return (source, repair_non_watertight, self._num_spheres, self._sphere_radius)
        return (_mesh_content_hash(mesh), repair_non_watertight, self._num_spheres, self._sphere_radius)

    def get_warp_mesh(self, mesh: trimesh.Trimesh, obj: CollisionObject | None = None) -> wp.Mesh:
        """Get or create a Warp BVH mesh for SDF queries.

        Non-watertight meshes are replaced by their convex hull for reliable
        inside/outside signs unless ``repair_collision_mesh_non_watertight`` is False,
        which preserves concavities but may yield unreliable SDF signs.
        """
        key = self._cache_key(mesh, obj)
        if key not in self._warp_mesh_cache:
            repair_non_watertight = obj.repair_collision_mesh_non_watertight if obj is not None else True
            if not mesh.is_watertight and repair_non_watertight:
                name = obj.name if obj is not None else repr(mesh)
                print(
                    f"  [WarpMeshAndSphereCache] '{name}' mesh is not watertight — using convex hull (concavities will"
                    " be filled)"
                )
            if not mesh.is_watertight and not repair_non_watertight and key not in self._raw_open_mesh_warned:
                self._raw_open_mesh_warned.add(key)
                name = obj.name if obj is not None else repr(mesh)
                print(f"  [WarpMeshAndSphereCache] '{name}' raw mesh is not watertight; SDF signs may be unreliable.")
            work_mesh = mesh if mesh.is_watertight or not repair_non_watertight else mesh.convex_hull
            vertices = wp.array(np.asarray(work_mesh.vertices, dtype=np.float32), dtype=wp.vec3, device=self._device)
            indices = wp.array(
                np.asarray(work_mesh.faces, dtype=np.int32).flatten(), dtype=wp.int32, device=self._device
            )
            # Default lbvh mode leads to corrupt rendering with Fabric for kitchen_bench envs. Use SAH avoids it.
            self._warp_mesh_cache[key] = wp.Mesh(points=vertices, indices=indices, bvh_constructor="sah")
        return self._warp_mesh_cache[key]

    def get_query_spheres(self, mesh: trimesh.Trimesh, obj: CollisionObject | None = None) -> torch.Tensor:
        """Get or compute sphere decomposition as (K, 4) tensor [cx, cy, cz, radius]."""
        key = self._cache_key(mesh, obj)
        if key not in self._sphere_cache:
            spheres_np = greedy_sphere_decomposition(
                mesh,
                num_spheres=self._num_spheres,
                sphere_radius=self._sphere_radius,
            )
            self._sphere_cache[key] = torch.from_numpy(spheres_np).float()
        return self._sphere_cache[key]
