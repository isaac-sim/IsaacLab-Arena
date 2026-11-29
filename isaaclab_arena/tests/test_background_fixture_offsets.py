# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check that fixture offsets agree across source inspection and spawning."""

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_fixture_offsets(simulation_app):
    import tempfile
    from pathlib import Path

    import pytest
    from isaaclab.sim import use_stage
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from isaaclab_arena.assets.background import Background
    from isaaclab_arena.assets.object_reference import ObjectReference
    from isaaclab_arena.assets.object_type import ObjectType

    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "kitchen.usda")
        source = Usd.Stage.CreateNew(path)
        source.SetDefaultPrim(UsdGeom.Xform.Define(source, "/Kitchen").GetPrim())
        fixture = UsdGeom.Xform.Define(source, "/Kitchen/fixture")
        fixture.AddTranslateOp().Set(Gf.Vec3d(2, 0, 1))
        fixture.AddRotateZOp().Set(90)
        UsdGeom.Cube.Define(source, "/Kitchen/fixture/body")
        UsdGeom.Cube.Define(source, "/Kitchen/unchanged")
        source.GetRootLayer().Save()
        background = Background(
            "kitchen",
            -1,
            usd_path=path,
            fixture_translation_offsets={"fixture": [0.25, 0, 0]},
        )
        reference = ObjectReference(
            parent_asset=background,
            name="fixture",
            prim_path=f"{background.prim_path}/fixture",
            object_type=ObjectType.BASE,
        )
        assert reference.get_initial_pose().position_xyz == pytest.approx((2.25, 0, 1))
        inspected = background.open_spawned_usd_stage()
        stage = Usd.Stage.CreateInMemory()
        with use_stage(stage):
            cfg = background.object_cfg.spawn
            cfg.func("/kitchen", cfg)
        for current, root in ((inspected, "/Asset"), (stage, "/kitchen")):
            pose = UsdGeom.Xformable(current.GetPrimAtPath(f"{root}/fixture")).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
            assert tuple(pose.ExtractTranslation()) == pytest.approx((2.25, 0, 1))
            assert current.GetPrimAtPath(f"{root}/unchanged").IsValid()
        assert tuple(fixture.GetLocalTransformation().ExtractTranslation()) == (2, 0, 1)
        joint = UsdPhysics.FixedJoint.Define(source, "/Kitchen/fixture/anchor")
        joint.CreateBody1Rel().SetTargets(["/Kitchen/fixture/body"])
        joint.CreateLocalPos0Attr(Gf.Vec3f(2, 0, 1))
        source.GetRootLayer().Save()
        anchored = Background(
            "anchored",
            -1,
            usd_path=path,
            fixture_translation_offsets={"fixture": [0.25, 0, 0]},
        )
        anchored_stage = anchored.open_spawned_usd_stage()
        moved_joint = UsdPhysics.FixedJoint(anchored_stage.GetPrimAtPath("/Asset/fixture/anchor"))
        assert tuple(moved_joint.GetLocalPos0Attr().Get()) == pytest.approx((2.25, 0, 1))
        joint.CreateBody0Rel().SetTargets(["/Kitchen/unchanged"])
        source.GetRootLayer().Save()
        with pytest.raises(AssertionError, match="joint to another fixture"):
            Background(
                "anchored",
                -1,
                usd_path=path,
                fixture_translation_offsets={"fixture": [0.25, 0, 0]},
            )
    return True


def test_fixture_offsets():
    assert run_function_with_persistent_simulation_app(_test_fixture_offsets)


def _test_joint_drive_union_override(simulation_app):
    from isaaclab.sim import UsdFileCfg, UsdPhysicsDriveCfg

    from isaaclab_arena.hydra.config_override import apply_config_override

    cfg = UsdFileCfg(usd_path="unused.usd")
    apply_config_override(
        cfg,
        {
            "joint_drive_props": {
                "/.*/knob_.*_joint": [{
                    "_target_": "isaaclab.sim.UsdPhysicsDriveCfg",
                    "stiffness": 0.0,
                    "damping": 2.0,
                    "max_force": 10.0,
                }]
            }
        },
        override_name="drives",
        path="spawn",
    )
    drive = cfg.joint_drive_props["/.*/knob_.*_joint"][0]
    assert isinstance(drive, UsdPhysicsDriveCfg)
    assert drive.damping == 2.0
    assert drive.stiffness == 0.0
    return True


def test_joint_drive_union_override():
    assert run_function_with_persistent_simulation_app(_test_joint_drive_union_override)
