# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the ArenaPhysicsCfg preset system and ArenaEnvBuilder integration."""

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

HEADLESS = True


def _test_env_cfg_override_combined_camera_offset(simulation_app) -> bool:
    from isaaclab_arena.embodiments.droid.droid import DroidCameraCfg
    from isaaclab_arena.hydra.config_override import apply_config_override
    from isaaclab_arena.utils.configclass import combine_configclass_instances

    original = DroidCameraCfg()
    scene = combine_configclass_instances("CameraSceneCfg", original.copy())
    scene = combine_configclass_instances("CombinedSceneCfg", scene)
    apply_config_override(
        scene,
        {"external_camera": {"offset": {"pos": [-0.35, 0.57, 0.66]}}},
        override_name="camera",
        path="camera",
    )
    assert scene.external_camera.offset.pos == (-0.35, 0.57, 0.66)
    assert original.external_camera.offset.pos == (0.05, 0.57, 0.66)
    assert scene.external_camera.offset.rot == original.external_camera.offset.rot
    return True


def test_env_cfg_override_combined_camera_offset():
    assert run_function_with_persistent_simulation_app(_test_env_cfg_override_combined_camera_offset)


def _test_env_cfg_override_adds_actuator_and_event_parameter(simulation_app) -> bool:
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    from isaaclab.utils.configclass import configclass

    from isaaclab_arena.hydra.config_override import apply_config_override

    @configclass
    class FixtureCfg:
        articulation: ArticulationCfg = ArticulationCfg(prim_path="/World/oven", actuators={})
        params: dict[str, bool] = {"existing": False}

    cfg = FixtureCfg()
    override = {
        "articulation": {
            "actuators": {
                "door_hold": {
                    "_target_": "isaaclab.actuators.ImplicitActuatorCfg",
                    "joint_names_expr": ["door_joint"],
                    "stiffness": 300.0,
                    "damping": 30.0,
                }
            }
        },
        "params": {"reset_joint_targets": True},
    }
    apply_config_override(cfg, override, override_name="fixture", path="fixture")
    actuator = cfg.articulation.actuators["door_hold"]
    assert isinstance(actuator, ImplicitActuatorCfg)
    assert actuator.joint_names_expr == ["door_joint"]
    assert actuator.stiffness == 300.0
    assert cfg.params == {"existing": False, "reset_joint_targets": True}
    assert "_target_" in override["articulation"]["actuators"]["door_hold"]
    apply_config_override(
        cfg,
        {"articulation": {"actuators": {"door_hold": {"damping": 40.0}}}},
        override_name="fixture",
        path="fixture",
    )
    assert cfg.articulation.actuators["door_hold"] is actuator
    assert actuator.damping == 40.0
    with pytest.raises(AssertionError, match="incompatible"):
        apply_config_override(
            cfg,
            {"articulation": {"actuators": {"invalid": {"_target_": "isaaclab.assets.ArticulationCfg"}}}},
            override_name="fixture",
            path="fixture",
        )
    assert "invalid" not in cfg.articulation.actuators
    return True


def test_env_cfg_override_adds_actuator_and_event_parameter():
    assert run_function_with_persistent_simulation_app(_test_env_cfg_override_adds_actuator_and_event_parameter)


def _test_arena_physics_cfg_presets(simulation_app) -> bool:
    from types import SimpleNamespace
    from unittest.mock import patch

    from isaaclab_newton.physics.newton_manager_cfg import NewtonCfg
    from isaaclab_physx.physics import PhysxCfg

    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import (
        ArenaPhysicsCfg,
        NewtonArenaMJWarpManager,
    )

    cfg = ArenaPhysicsCfg()
    assert isinstance(cfg.default, PhysxCfg)
    assert isinstance(cfg.physx, PhysxCfg)
    assert isinstance(cfg.newton, NewtonCfg)
    assert cfg.physx == cfg.default
    with pytest.raises(AttributeError):
        getattr(cfg, "unknown_backend")
    assert cfg.newton.solver_cfg.solver == "newton"
    assert cfg.newton.solver_cfg.class_type is NewtonArenaMJWarpManager
    assert cfg.newton.class_type is NewtonArenaMJWarpManager
    assert NewtonArenaMJWarpManager.__name__.lower().startswith("newton")
    model_without_mujoco_actuators = SimpleNamespace(mujoco=SimpleNamespace())
    with patch.object(NewtonArenaMJWarpManager, "get_model", return_value=model_without_mujoco_actuators):
        assert NewtonArenaMJWarpManager.create_fixed_tendon_control(object()) is None
    return True


def _build_env_cfg(
    presets: str | None,
    embodiment=None,
    env_cfg_callback=None,
    env_cfg_override=None,
    default_physics_backend=None,
    builder_env_cfg_override=None,
):
    """Build a real env cfg through ArenaEnvBuilder.build_env_cfg with the given preset."""
    from functools import partial

    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.embodiments.franka.franka import FrankaIKEmbodiment
    from isaaclab_arena.environment_spec.env_cfg_override import apply_env_cfg_override
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.utils.physics_backend import PhysicsBackend

    asset_registry = AssetRegistry()
    table = asset_registry.get_asset_by_name("packing_table")()
    scene = Scene(assets=[table])

    if embodiment is None:
        embodiment = FrankaIKEmbodiment()

    combined_callback = env_cfg_callback
    if env_cfg_override is not None:
        apply_override = partial(apply_env_cfg_override, override=env_cfg_override)
        if combined_callback is None:
            combined_callback = apply_override
        else:
            user_callback = combined_callback

            def combined_callback(env_cfg):
                env_cfg = apply_override(env_cfg)
                return user_callback(env_cfg)

    env_init_kwargs = {}
    if default_physics_backend is not None:
        env_init_kwargs["default_physics_backend"] = PhysicsBackend(default_physics_backend)

    arena_env = IsaacLabArenaEnvironment(
        name="test_physics_preset",
        embodiment=embodiment,
        scene=scene,
        env_cfg_callback=combined_callback,
        **env_init_kwargs,
    )

    builder = ArenaEnvBuilder(
        arena_env,
        ArenaEnvBuilderCfg(num_envs=1, presets=presets, env_cfg_override=builder_env_cfg_override or {}),
    )
    env_cfg, _ = builder.build_env_cfg()
    return env_cfg


def _test_builder_preset(simulation_app, presets: str | None, expected_backend: str, replicate_physics: bool):
    from isaaclab_newton.physics.newton_manager_cfg import NewtonCfg
    from isaaclab_physx.physics import PhysxCfg

    env_cfg = _build_env_cfg(presets=presets)
    expected_type = {"physx": PhysxCfg, "newton": NewtonCfg}[expected_backend]
    assert isinstance(env_cfg.sim.physics, expected_type)
    assert env_cfg.scene.replicate_physics is replicate_physics
    return True


def _test_assembly_callback_rejects_newton_preset(simulation_app) -> bool:
    from isaaclab_arena_environments.mdp.env_callbacks import assembly_env_cfg_callback

    with pytest.raises(AssertionError, match="Assembly environments require PhysX"):
        _build_env_cfg(presets="newton", env_cfg_callback=assembly_env_cfg_callback)
    return True


def _test_env_cfg_callback_cannot_swap_physx_for_newton(simulation_app) -> bool:
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import ArenaPhysicsCfg

    def _swap_to_newton(env_cfg):
        env_cfg.sim.physics = ArenaPhysicsCfg().newton
        return env_cfg

    with pytest.raises(AssertionError, match="Environment configuration changed the physics backend away from PhysX"):
        _build_env_cfg(presets="physx", env_cfg_callback=_swap_to_newton)
    return True


def _test_env_cfg_callback_cannot_swap_newton_for_physx(simulation_app) -> bool:
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import ArenaPhysicsCfg

    def _swap_to_physx(env_cfg):
        env_cfg.sim.physics = ArenaPhysicsCfg().physx
        return env_cfg

    with pytest.raises(AssertionError, match="Environment configuration changed the physics backend away from Newton"):
        _build_env_cfg(presets="newton", env_cfg_callback=_swap_to_physx)
    return True


def _test_env_default_physics_backend_applies_without_cli_preset(simulation_app) -> bool:
    from isaaclab_newton.physics.newton_manager_cfg import NewtonCfg

    env_cfg = _build_env_cfg(presets=None, default_physics_backend="newton")
    assert isinstance(env_cfg.sim.physics, NewtonCfg)
    assert env_cfg.scene.replicate_physics is True
    return True


def _test_cli_preset_physx_wins_over_newton_env_default(simulation_app) -> bool:
    from isaaclab_physx.physics import PhysxCfg

    env_cfg = _build_env_cfg(presets="physx", default_physics_backend="newton")
    assert isinstance(env_cfg.sim.physics, PhysxCfg)
    assert env_cfg.scene.replicate_physics is False
    return True


def _test_droid_diff_ik_physx_preset_keeps_default_spawn(simulation_app) -> bool:
    from isaaclab_physx.physics import PhysxCfg

    from isaaclab_arena.embodiments.droid.droid import DroidDifferentialIKEmbodiment, spawn_newton_droid

    env_cfg = _build_env_cfg(presets="physx", embodiment=DroidDifferentialIKEmbodiment())
    assert isinstance(env_cfg.sim.physics, PhysxCfg)
    assert env_cfg.scene.robot.spawn.func is not spawn_newton_droid
    return True


def _test_droid_diff_ik_newton_preset_applies_newton_spawn(simulation_app) -> bool:
    from isaaclab_newton.physics.newton_manager_cfg import NewtonCfg

    from isaaclab_arena.embodiments.droid.droid import DroidDifferentialIKEmbodiment, spawn_newton_droid

    env_cfg = _build_env_cfg(presets="newton", embodiment=DroidDifferentialIKEmbodiment())
    assert isinstance(env_cfg.sim.physics, NewtonCfg)
    assert env_cfg.scene.robot.spawn.func is spawn_newton_droid
    return True


def _test_droid_abs_joint_pos_newton_preset_applies_newton_spawn(simulation_app) -> bool:
    from isaaclab_newton.physics.newton_manager_cfg import NewtonCfg

    from isaaclab_arena.embodiments.droid.droid import (
        _DROID_NEWTON_GRIPPER_MIMIC_SIGNS,
        DroidAbsoluteJointPositionEmbodiment,
        spawn_newton_droid,
    )
    from isaaclab_arena.embodiments.droid.observations import newton_gripper_pos

    env_cfg = _build_env_cfg(presets="newton", embodiment=DroidAbsoluteJointPositionEmbodiment())
    assert isinstance(env_cfg.sim.physics, NewtonCfg)
    assert env_cfg.scene.robot.spawn.func is spawn_newton_droid
    assert env_cfg.scene.robot.actuators["gripper"].joint_names_expr == ["finger_joint"]
    assert env_cfg.actions.gripper_action.joint_names == ["finger_joint"]
    followers = env_cfg.scene.robot.actuators["gripper_followers"]
    assert set(followers.joint_names_expr) == set(_DROID_NEWTON_GRIPPER_MIMIC_SIGNS) - {"finger_joint"}
    assert followers.stiffness == followers.damping == 0.0
    assert env_cfg.observations.policy.gripper_pos.func is newton_gripper_pos
    return True


def _test_droid_rel_joint_pos_newton_preset_applies_newton_gripper(simulation_app) -> bool:
    from isaaclab_arena.embodiments.droid.droid import (
        _DROID_NEWTON_GRIPPER_MIMIC_SIGNS,
        DroidRelativeJointPositionEmbodiment,
    )

    env_cfg = _build_env_cfg(presets="newton", embodiment=DroidRelativeJointPositionEmbodiment())
    assert env_cfg.scene.robot.actuators["gripper"].joint_names_expr == ["finger_joint"]
    assert env_cfg.actions.gripper_action.joint_names == ["finger_joint"]
    followers = env_cfg.scene.robot.actuators["gripper_followers"]
    assert set(followers.joint_names_expr) == set(_DROID_NEWTON_GRIPPER_MIMIC_SIGNS) - {"finger_joint"}
    assert followers.stiffness == followers.damping == 0.0
    return True


def _test_builder_applies_gear_solver_env_cfg_override(simulation_app) -> bool:
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg

    env_cfg = _build_env_cfg(
        presets=None,
        default_physics_backend="newton",
        env_cfg_override={
            "sim": {
                "physics": {
                    "num_substeps": 4,
                    "collision_decimation": 1,
                    "default_shape_cfg": {"ke": 60000.0, "kd": 500.0},
                    "solver_cfg": {
                        "njmax": 8192,
                        "nconmax": 4096,
                        "update_data_interval": 1,
                    },
                    "collision_cfg": {
                        "_target_": "isaaclab_newton.physics.NewtonCollisionPipelineCfg",
                        "reduce_contacts": True,
                        "rigid_contact_max": 4096,
                        "max_triangle_pairs": 1000000,
                    },
                },
            },
        },
    )

    assert isinstance(env_cfg.sim.physics, NewtonCfg)
    assert isinstance(env_cfg.sim.physics.solver_cfg, MJWarpSolverCfg)
    assert env_cfg.sim.physics.solver_cfg.solver == "newton"
    assert env_cfg.sim.physics.solver_cfg.njmax == 8192
    assert env_cfg.sim.physics.solver_cfg.nconmax == 4096
    assert env_cfg.sim.physics.solver_cfg.update_data_interval == 1
    assert isinstance(env_cfg.sim.physics.collision_cfg, NewtonCollisionPipelineCfg)
    assert env_cfg.sim.physics.collision_cfg.reduce_contacts
    return True


def _test_env_cfg_override_nested_hydra_target_in_payload(simulation_app) -> bool:
    from isaaclab.sim import SimulationCfg
    from isaaclab.utils.configclass import configclass
    from isaaclab_contrib.coupling.coupler_cfg import CouplerProxyCfg
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    from isaaclab_arena.environment_spec.env_cfg_override import apply_env_cfg_override

    @configclass
    class MinimalEnvCfg:
        sim: SimulationCfg = SimulationCfg(physics=NewtonCfg())

    env_cfg = apply_env_cfg_override(
        MinimalEnvCfg(),
        {
            "sim": {
                "physics": {
                    "solver_cfg": {
                        "_target_": "isaaclab_contrib.coupling.coupler_cfg.CouplerProxyCfg",
                        "iterations": 1,
                        "entries": [
                            {
                                "name": "rigid",
                                "solver_cfg": {
                                    "_target_": "isaaclab_newton.physics.MJWarpSolverCfg",
                                    "iterations": 23,
                                },
                                "bodies": [r"/World/envs/env_.*/Robot"],
                            },
                        ],
                    },
                },
            },
        },
    )

    assert isinstance(env_cfg.sim.physics.solver_cfg, CouplerProxyCfg)
    assert isinstance(env_cfg.sim.physics.solver_cfg.entries[0].solver_cfg, MJWarpSolverCfg)
    assert env_cfg.sim.physics.solver_cfg.entries[0].solver_cfg.iterations == 23
    assert env_cfg.sim.physics.class_type == env_cfg.sim.physics.solver_cfg.class_type
    return True


def _test_builder_applies_nested_env_cfg_override(simulation_app) -> bool:
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    env_cfg = _build_env_cfg(
        presets=None,
        default_physics_backend="newton",
        env_cfg_override={
            "sim": {
                "dt": 0.02,
                "physics": {
                    "num_substeps": 7,
                    "solver_cfg": {
                        "_target_": "isaaclab_newton.physics.MJWarpSolverCfg",
                        "iterations": 23,
                    },
                },
            },
            "decimation": 3,
            "scene": {"replicate_physics": False},
        },
    )

    assert env_cfg.sim.dt == 0.02
    assert env_cfg.decimation == 3
    assert env_cfg.scene.replicate_physics is False
    assert isinstance(env_cfg.sim.physics, NewtonCfg)
    assert env_cfg.sim.physics.num_substeps == 7
    assert isinstance(env_cfg.sim.physics.solver_cfg, MJWarpSolverCfg)
    assert env_cfg.sim.physics.solver_cfg.iterations == 23
    return True


def _test_env_cfg_override_does_not_partially_mutate_on_failure(simulation_app) -> bool:
    from isaaclab_arena.environment_spec.env_cfg_override import apply_env_cfg_override

    env_cfg = _build_env_cfg(presets=None)
    original_dt = env_cfg.sim.dt
    with pytest.raises(ValueError, match="Invalid env_cfg_override"):
        apply_env_cfg_override(env_cfg, {"sim": {"unknown_field": 1}})
    assert env_cfg.sim.dt == original_dt
    return True


def _test_builder_rejects_unsafe_or_incompatible_targets(simulation_app) -> bool:
    unsafe = {"sim": {"physics": {"_target_": "builtins.dict"}}}
    with pytest.raises(AssertionError, match="outside the approved"):
        _build_env_cfg(presets=None, env_cfg_override=unsafe)

    incompatible = {"sim": {"physics": {"_target_": "isaaclab_newton.physics.MJWarpSolverCfg"}}}
    with pytest.raises(AssertionError, match="incompatible"):
        _build_env_cfg(presets=None, env_cfg_override=incompatible)

    with pytest.raises(AssertionError, match="cannot be overridden"):
        _build_env_cfg(presets=None, env_cfg_override={"sim": {"physics": {"class_type": "malicious"}}})

    with pytest.raises(AssertionError, match="interpolation is not allowed"):
        _build_env_cfg(presets=None, env_cfg_override={"sim": {"dt": "${oc.env:SIM_DT}"}})

    with pytest.raises(ValueError, match="Invalid env_cfg_override"):
        _build_env_cfg(presets=None, env_cfg_override={"sim": {"unknown_field": 1}})
    return True


def _test_cli_preset_rejects_conflicting_override_backend(simulation_app, override_source) -> bool:
    override = {"sim": {"physics": {"_target_": "isaaclab_newton.physics.NewtonCfg"}}}
    override_key = "env_cfg_override" if override_source == "environment" else "builder_env_cfg_override"
    with pytest.raises(AssertionError, match="Environment configuration changed the physics backend away from PhysX"):
        _build_env_cfg(presets="physx", **{override_key: override})
    return True


def test_arena_physics_cfg_presets():
    assert run_function_with_persistent_simulation_app(_test_arena_physics_cfg_presets, headless=HEADLESS)


@pytest.mark.parametrize(
    ("presets", "expected_backend", "replicate_physics"),
    [
        (None, "physx", False),
        ("physx", "physx", False),
        ("newton", "newton", True),
    ],
)
def test_builder_preset(presets, expected_backend, replicate_physics):
    assert run_function_with_persistent_simulation_app(
        _test_builder_preset,
        headless=HEADLESS,
        presets=presets,
        expected_backend=expected_backend,
        replicate_physics=replicate_physics,
    )


def test_assembly_callback_rejects_newton_preset():
    assert run_function_with_persistent_simulation_app(_test_assembly_callback_rejects_newton_preset, headless=HEADLESS)


def test_env_cfg_callback_cannot_swap_physx_for_newton():
    assert run_function_with_persistent_simulation_app(
        _test_env_cfg_callback_cannot_swap_physx_for_newton, headless=HEADLESS
    )


def test_env_cfg_callback_cannot_swap_newton_for_physx():
    assert run_function_with_persistent_simulation_app(
        _test_env_cfg_callback_cannot_swap_newton_for_physx, headless=HEADLESS
    )


def test_env_default_physics_backend_applies_without_cli_preset():
    assert run_function_with_persistent_simulation_app(
        _test_env_default_physics_backend_applies_without_cli_preset, headless=HEADLESS
    )


def test_cli_preset_physx_wins_over_newton_env_default():
    assert run_function_with_persistent_simulation_app(
        _test_cli_preset_physx_wins_over_newton_env_default, headless=HEADLESS
    )


def test_droid_diff_ik_physx_preset_keeps_default_spawn():
    assert run_function_with_persistent_simulation_app(
        _test_droid_diff_ik_physx_preset_keeps_default_spawn, headless=HEADLESS
    )


def test_droid_diff_ik_newton_preset_applies_newton_spawn():
    assert run_function_with_persistent_simulation_app(
        _test_droid_diff_ik_newton_preset_applies_newton_spawn, headless=HEADLESS
    )


def test_droid_abs_joint_pos_newton_preset_applies_newton_spawn():
    assert run_function_with_persistent_simulation_app(
        _test_droid_abs_joint_pos_newton_preset_applies_newton_spawn, headless=HEADLESS
    )


def test_droid_rel_joint_pos_newton_preset_applies_newton_gripper():
    assert run_function_with_persistent_simulation_app(
        _test_droid_rel_joint_pos_newton_preset_applies_newton_gripper, headless=HEADLESS
    )


def test_builder_applies_gear_solver_env_cfg_override():
    assert run_function_with_persistent_simulation_app(
        _test_builder_applies_gear_solver_env_cfg_override, headless=HEADLESS
    )


def test_env_cfg_override_nested_hydra_target_in_payload():
    assert run_function_with_persistent_simulation_app(
        _test_env_cfg_override_nested_hydra_target_in_payload, headless=HEADLESS
    )


def test_builder_applies_nested_env_cfg_override():
    assert run_function_with_persistent_simulation_app(_test_builder_applies_nested_env_cfg_override, headless=HEADLESS)


def test_env_cfg_override_does_not_partially_mutate_on_failure():
    assert run_function_with_persistent_simulation_app(
        _test_env_cfg_override_does_not_partially_mutate_on_failure, headless=HEADLESS
    )


def test_builder_rejects_unsafe_or_incompatible_targets():
    assert run_function_with_persistent_simulation_app(
        _test_builder_rejects_unsafe_or_incompatible_targets, headless=HEADLESS
    )


@pytest.mark.parametrize("override_source", ["environment", "builder"])
def test_cli_preset_rejects_conflicting_override_backend(override_source):
    assert run_function_with_persistent_simulation_app(
        _test_cli_preset_rejects_conflicting_override_backend, headless=HEADLESS, override_source=override_source
    )


def _test_droid_newton_prim_physics(simulation_app) -> bool:
    from unittest.mock import patch

    from isaaclab.sim.schemas import schemas
    from isaaclab.sim.utils import create_new_stage
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    from isaaclab_arena.embodiments.droid.droid import DroidDifferentialIKEmbodiment, spawn_newton_droid
    from isaaclab_arena.tests.utils.prim_physics_configs import FrictionCfg, MassCfg

    stage = create_new_stage()
    robot = DroidDifferentialIKEmbodiment()
    baseline = _build_env_cfg(presets="newton", embodiment=robot).scene.robot.spawn
    root = baseline.func("/World/Original", baseline)
    # These pad properties must apply outside the gear environment as well.
    pads = []
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdGeom.Mesh) and "fingertipsstep" in prim.GetName():
            pads.append(prim)
            assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "convexHull"
            assert prim.GetAttribute("mjc:condim").Get() == 4
            assert prim.GetAttribute("mjc:priority").Get() == 2
    assert len(pads) == 2
    # Newton builds no shape for a collider that is not geometry, so the robot USD must author collision on meshes.
    colliders = [prim for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.CollisionAPI)]
    non_geometry_colliders = [str(prim.GetPath()) for prim in colliders if not prim.IsA(UsdGeom.Gprim)]
    assert colliders, "DROID has no colliders"
    assert not non_geometry_colliders, f"Colliders that are not geometry: {non_geometry_colliders}"
    collider = colliders[0]
    collider_path = str(collider.GetPath().MakeRelativePath(root.GetPath()))
    robot.spawn_cfg_addon = {
        "robot": {
            "activate_contact_sensors": True,
            "prim_physics": {"panda_link0": MassCfg(mass=0.5), collider_path: FrictionCfg(friction=1.2)},
        },
    }
    spawn = _build_env_cfg(presets="newton", embodiment=robot).scene.robot.spawn
    assert spawn.usd_spawn_func is spawn_newton_droid
    # Config recording/restoration must retain the custom spawner without nesting decorators.
    restored = spawn.copy()
    restored.from_dict(spawn.to_dict())
    for index in range(2):
        UsdGeom.Xform.Define(stage, f"/World/env_{index}")
    with patch.object(schemas, "activate_contact_sensors", wraps=schemas.activate_contact_sensors) as activate:
        restored.func("/World/env_.*/Robot", restored)
        assert activate.call_count == 1
    for index in range(2):
        root_path = f"/World/env_{index}/Robot"
        body = stage.GetPrimAtPath(f"{root_path}/panda_link0")
        assert UsdPhysics.MassAPI(body).GetMassAttr().Get() == 0.5
        target = stage.GetPrimAtPath(f"{root_path}/{collider_path}")
        material, _ = UsdShade.MaterialBindingAPI(target).ComputeBoundMaterial("physics")
        assert UsdPhysics.MaterialAPI(material).GetDynamicFrictionAttr().Get() == pytest.approx(1.2)
        assert str(material.GetPath()).startswith(root_path + "/")
    assert not collider.GetChild("TestPhysicsMaterial")
    return True


@pytest.mark.with_newton
def test_droid_newton_prim_physics():
    assert run_function_with_persistent_simulation_app(_test_droid_newton_prim_physics, headless=HEADLESS)


def _test_gear_assets_reject_incompatible_physics(simulation_app):
    from isaaclab.sim import SimulationCfg
    from isaaclab_newton.physics import NewtonCfg
    from isaaclab_physx.physics import PhysxCfg

    from isaaclab_arena.assets.object_library import GearInsertionBase, GearInsertionMediumGear
    from isaaclab_arena.scene.scene import Scene

    for asset_type in (GearInsertionBase, GearInsertionMediumGear):
        scene = Scene(assets=[asset_type()])
        scene.validate_simulation_cfg(SimulationCfg(physics=NewtonCfg()))
        for physics in (None, PhysxCfg()):
            with pytest.raises(AssertionError, match="requires the Newton physics backend"):
                scene.validate_simulation_cfg(SimulationCfg(physics=physics))
    return True


def test_gear_assets_reject_incompatible_physics():
    assert run_function_with_persistent_simulation_app(_test_gear_assets_reject_incompatible_physics, headless=HEADLESS)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
