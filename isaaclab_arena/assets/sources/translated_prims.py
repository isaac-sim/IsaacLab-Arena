# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Translate complete fixtures in a referenced USD without changing its source."""

from __future__ import annotations

import tempfile
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


def create_usd_with_prim_translations(usd_path: str, translations: dict[str, tuple[float, float, float]]) -> str:
    """Return a temporary USD layer with fixture offsets in each fixture's parent frame.

    The same layer supplies placement geometry, references, and simulation spawning.
    World joint anchors move with the fixture. Joints to other fixtures are unsupported.

    Args:
        usd_path: Source USD file with a default prim.
        translations: Paths relative to the default prim, mapped to parent-frame offsets in source units.

    Returns:
        Path to a derived layer that references the unchanged source file.
    """
    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/Asset")
    root.GetReferences().AddReference(usd_path)
    stage.SetDefaultPrim(root)
    for relative_path, offset in translations.items():
        path = Sdf.Path(relative_path)
        assert (
            path.IsPrimPath() and not path.IsAbsolutePath() and ".." not in relative_path.split("/")
        ), "Fixture paths must stay inside the asset."
        prim = stage.GetPrimAtPath(root.GetPath().AppendPath(path))
        assert prim.IsValid(), f"Missing fixture: {relative_path}"
        assert len(offset) == 3, "Fixture offsets need three components."
        ancestor = prim
        while ancestor != root:
            if ancestor.IsInstance():
                ancestor.SetInstanceable(False)
            ancestor = ancestor.GetParent()
        T_W_P = UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        offset_W = T_W_P.TransformDir(Gf.Vec3d(*offset))
        for candidate in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            if candidate.IsA(UsdPhysics.Joint):
                joint = UsdPhysics.Joint(candidate)
                for relation, anchor in (
                    (joint.GetBody0Rel(), joint.GetLocalPos0Attr()),
                    (joint.GetBody1Rel(), joint.GetLocalPos1Attr()),
                ):
                    targets = relation.GetTargets()
                    assert all(
                        target.HasPrefix(prim.GetPath()) for target in targets
                    ), f"Cannot translate fixture with a joint to another fixture: {candidate.GetPath()}"
                    if not targets:
                        anchor.Set(Gf.Vec3f(Gf.Vec3d(anchor.Get()) + offset_W))
        xform = UsdGeom.Xformable(prim)
        matrix = xform.GetLocalTransformation()
        matrix.SetTranslateOnly(matrix.ExtractTranslation() + Gf.Vec3d(*offset))
        xform.MakeMatrixXform().Set(matrix)
    output = Path(tempfile.mkdtemp(prefix="arena_fixture_offsets_")) / "scene.usda"
    stage.GetRootLayer().Export(str(output))
    return str(output)
