# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared robot-on-stand USD compose helpers for Franka-based embodiments."""

from __future__ import annotations

import functools
import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from isaaclab.utils.assets import retrieve_file_path, unmirror_file_path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdUtils

from isaaclab_arena.assets.asset_cache import get_arena_asset_cache_dir

_ROBOT_ON_STAND_USD_CACHE_DIR = "robot_on_stand"

_HEIGHT_ATOL = 1e-3
_FOOTPRINT_ATOL = 1e-3
_ALIGN_ATOL = 5e-2


@dataclass(frozen=True)
class RobotPrimSpec:
    """Robot USD and prim layout for on-stand compose."""

    robot_usd_path: str
    root_prim_path: str
    robot_base_prim_name: str
    stand_prim_name: str

    @property
    def robot_base_prim_path(self) -> str:
        """PhysX articulation root link path under the composed default prim."""
        return f"{self.root_prim_path}/{self.robot_base_prim_name}"

    @property
    def stand_prim_path(self) -> str:
        """Stand mount prim path parented under the robot base link."""
        return f"{self.robot_base_prim_path}/{self.stand_prim_name}"


@dataclass(frozen=True)
class StandPrimSpec:
    """Stand USD reference, prim paths, and default dimensions."""

    stand_usd_path: str
    ref_prim_path: str
    payload_child_name: str
    footprint_translate_xyz: tuple[float, float, float]
    stand_default_footprint_xy_m: tuple[float, float]
    stand_default_height: float


def compose_on_stand_usd(
    robot: RobotPrimSpec,
    stand: StandPrimSpec,
    *,
    stand_height_m: float,
    output_basename: str,
    stand_footprint_xy_m: tuple[float, float] | None = None,
) -> str:
    """Build a robot+stand USD with stand under the robot base link.

    Writes the result to ``~/.cache/isaaclab_arena/usd/robot_on_stand/`` and never rewrites an existing file, so a run
    that has it open is not disturbed.

    Args:
        robot: Robot USD path and prim layout under the composed default prim.
        stand: Stand reference and footprint parameters.
        stand_height_m: Target absolute stand height after align.
        output_basename: Filename prefix for the composed USD (embodiment-specific).
        stand_footprint_xy_m: Target footprint ``(x, y)`` dimensions in meters. ``None`` uses the default.

    Returns:
        Local path to the composed on-stand USD.
    """
    assert stand_height_m > 0.0, f"stand_height_m must be positive, got {stand_height_m}"
    if stand_footprint_xy_m is None:
        stand_footprint_xy_m = stand.stand_default_footprint_xy_m
    assert len(stand_footprint_xy_m) == 2, f"stand_footprint_xy_m must have 2 values, got {stand_footprint_xy_m!r}"
    assert all(
        value > 0.0 for value in stand_footprint_xy_m
    ), f"stand_footprint_xy_m must be positive, got {stand_footprint_xy_m}"
    return _compose_on_stand_usd_cached(
        robot,
        stand,
        stand_height_m,
        output_basename,
        stand_footprint_xy_m,
    )


@functools.cache
def _compose_on_stand_usd_cached(
    robot: RobotPrimSpec,
    stand: StandPrimSpec,
    stand_height_m: float,
    output_basename: str,
    stand_footprint_xy_m: tuple[float, float],
) -> str:
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim(robot.root_prim_path, "Xform")
    robot_resolved = retrieve_file_path(robot.robot_usd_path)
    root.GetReferences().AddReference(robot_resolved, robot.root_prim_path)
    stage.SetDefaultPrim(root)
    _add_stand(stage, robot, stand, stand_height_m, stand_footprint_xy_m)

    # The stage references this process's temporary copies of the robot and stand USDs. Referencing their sources
    # instead makes every process compose the same text, so a later process finds the file by its hash and never
    # replaces it: Kit reports a replaced layer as changed in every window that has it open.
    composed_layer = Sdf.Layer.CreateAnonymous(".usda")
    composed_layer.TransferContent(stage.GetRootLayer())
    UsdUtils.ModifyAssetPaths(composed_layer, lambda asset_path: unmirror_file_path(asset_path) or asset_path)
    composed_usda = composed_layer.ExportToString().encode()

    cache_root = get_arena_asset_cache_dir().parent / "usd" / _ROBOT_ON_STAND_USD_CACHE_DIR
    cache_root.mkdir(parents=True, exist_ok=True)
    content_digest = hashlib.sha256(composed_usda).hexdigest()[:16]
    out_path = cache_root / f"{output_basename}_{content_digest}.usda"
    if not out_path.exists():
        # Write a temporary file and link it into place. out_path never names a half-written file, and the link
        # fails rather than replacing a file that another process wrote first.
        with tempfile.NamedTemporaryFile(suffix=".usda", dir=cache_root, delete=False) as tmp_file:
            tmp_path = Path(tmp_file.name)
        try:
            tmp_path.write_bytes(composed_usda)
            os.link(tmp_path, out_path)
        except FileExistsError:
            pass
        finally:
            tmp_path.unlink(missing_ok=True)
    return str(out_path)


def _add_stand(
    stage: Usd.Stage,
    robot: RobotPrimSpec,
    stand: StandPrimSpec,
    stand_height_m: float,
    stand_footprint_xy_m: tuple[float, float],
) -> None:
    """Add a stand under the robot base link with the requested size and alignment.

    Composed USD hierarchy::

        /panda/panda_link0/stand_instanceable     # outer mount
          translate: (footprint_xy, align_z)
          scale:    (stand_footprint_xy_m / native_footprint_xy_m, stand_height_m / native_height)
          /<payload_child_name>/                   # inner payload
            reference: stand USD @ ref_prim_path

    Args:
        stage: Composed robot-on-stand stage (robot reference already mounted).
        robot: Robot prim layout under the composed default prim.
        stand: Stand reference and footprint parameters.
        stand_height_m: Target stand height after align.
        stand_footprint_xy_m: Target footprint ``(x, y)`` dimensions in meters.
    """
    # Robot-only stage: bottom of the base link is the align target (before stand exists).
    robot_base = stage.GetPrimAtPath(robot.robot_base_prim_path)
    assert robot_base.IsValid(), f"On-stand USD missing robot base prim at {robot.robot_base_prim_path!r}"
    pre_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    robot_range = pre_cache.ComputeWorldBound(robot_base).ComputeAlignedRange()
    assert not robot_range.IsEmpty(), f"empty robot base bounds at {robot_base.GetPath()}"
    robot_min_z = float(robot_range.GetMin()[2])

    stand_resolved = retrieve_file_path(stand.stand_usd_path)
    tx, ty, tz = stand.footprint_translate_xyz
    footprint_x_m, footprint_y_m = stand_footprint_xy_m
    stand_prim_path = robot.stand_prim_path

    # Outer mount under link0 stays at unit scale until the source stand dimensions are measured.
    stand_xf = UsdGeom.Xform.Define(stage, stand_prim_path)
    translate_op = stand_xf.AddTranslateOp()
    translate_op.Set(Gf.Vec3d(tx, ty, tz))
    scale_op = stand_xf.AddScaleOp()
    scale_op.Set(Gf.Vec3d(1.0, 1.0, 1.0))

    payload_prim = stage.DefinePrim(f"{stand_prim_path}/{stand.payload_child_name}")
    payload_prim.GetReferences().AddReference(stand_resolved, stand.ref_prim_path)

    stand_prim = stand_xf.GetPrim()
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])

    # Scale the source stand to the requested physical dimensions.
    stand_range = bbox_cache.ComputeWorldBound(stand_prim).ComputeAlignedRange()
    assert not stand_range.IsEmpty(), f"empty stand bounds at {stand_prim.GetPath()}"
    native_size = stand_range.GetSize()
    native_x_m, native_y_m, native_height = (float(value) for value in native_size)
    assert native_x_m > 0.0 and native_y_m > 0.0, f"non-positive stand footprint at {stand_prim.GetPath()}"
    assert native_height > 0.0, f"non-positive stand height at {stand_prim.GetPath()}"
    scale_op.Set(Gf.Vec3d(footprint_x_m / native_x_m, footprint_y_m / native_y_m, stand_height_m / native_height))

    # Raise/lower outer translate so stand top meets robot_min_z.
    translate_op.Set(Gf.Vec3d(tx, ty, robot_min_z))

    # Verify stand/robot alignment and stand height on a fresh BBoxCache.
    verify_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    stand_range = verify_cache.ComputeWorldBound(stand_prim).ComputeAlignedRange()
    stand_size = stand_range.GetSize()
    stand_x_m, stand_y_m, stand_height = (float(value) for value in stand_size)
    stand_max_z = float(stand_range.GetMax()[2])
    assert abs(stand_x_m - footprint_x_m) < _FOOTPRINT_ATOL, stand_x_m
    assert abs(stand_y_m - footprint_y_m) < _FOOTPRINT_ATOL, stand_y_m
    assert abs(stand_height - stand_height_m) < _HEIGHT_ATOL, stand_height
    assert abs(stand_max_z - robot_min_z) < _ALIGN_ATOL, (stand_max_z, robot_min_z)
