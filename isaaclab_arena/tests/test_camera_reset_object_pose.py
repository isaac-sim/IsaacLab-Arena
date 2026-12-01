# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Compare reset camera pixels with rigid and deformable simulation positions."""

import json
import torch
from itertools import product

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

CAMERA_POSITION_W = (0.0, 0.0, 2.0)
SPAWN_POSITION_E = (-0.4, -0.2, 0.4)
RESET_POSITIONS_E = ((0.35, 0.15, 0.4), (0.05, -0.15, 0.4))
END_POSITION_E = (-0.35, 0.25, 0.4)
PIXEL_TOLERANCE = 3.0

RESET_CASES = []
for backend, deformable, hard_reset in product(("newton", "physx"), (False, True), (False, True)):
    RESET_CASES.append(
        pytest.param(
            (backend, deformable, hard_reset),
            id=f"{backend}-{'deformable' if deformable else 'rigid'}-{'hard' if hard_reset else 'ordinary'}",
            marks=pytest.mark.with_newton if backend == "newton" else (),
        )
    )


def _write_target_pose(env, env_ids, t_E, deformable):
    from isaaclab.managers import SceneEntityCfg

    from isaaclab_arena.terms.events import set_deformable_object_pose, set_object_pose
    from isaaclab_arena.utils.pose import Pose

    write_pose = set_deformable_object_pose if deformable else set_object_pose
    write_pose(env, env_ids, SceneEntityCfg("target"), Pose(position_xyz=t_E))


def _reset_target_pose(env, env_ids, deformable):
    _write_target_pose(env, env_ids, RESET_POSITIONS_E[env.get_episode_index(0)], deformable)


def _build_pose_environment(backend, deformable):
    import isaaclab.sim as sim_utils
    from isaaclab.managers import EventTermCfg
    from isaaclab.sensors import CameraCfg
    from isaaclab_newton.physics import NewtonCfg, VBDSolverCfg
    from isaaclab_physx.renderers import IsaacRtxRendererCfg

    from isaaclab_arena.assets.deformable_object import DeformableObject
    from isaaclab_arena.assets.deformable_object_library import DeformableCubeNewton, DeformableCubePhysx
    from isaaclab_arena.assets.object import Object
    from isaaclab_arena.assets.object_type import ObjectType
    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.utils.cameras import make_camera_observation_cfg
    from isaaclab_arena.utils.configclass import make_configclass
    from isaaclab_arena.utils.pose import Pose

    red = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0), emissive_color=(0.5, 0.0, 0.0))
    if deformable:
        cube_type = DeformableCubeNewton if backend == "newton" else DeformableCubePhysx
        spawn = cube_type.spawner_cfg.copy()
        spawn.visual_material = red
        target = DeformableObject("target", spawn, initial_pose=Pose(position_xyz=SPAWN_POSITION_E))
    else:
        target = Object(
            name="target",
            object_type=ObjectType.RIGID,
            spawner_cfg=sim_utils.CuboidCfg(
                size=(0.15, 0.04, 0.04),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=red,
            ),
            initial_pose=Pose(position_xyz=SPAWN_POSITION_E),
        )

    def configure(env_cfg):
        camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/PoseCamera",
            height=128,
            width=128,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=24.0, vertical_aperture=24.0),
            offset=CameraCfg.OffsetCfg(pos=CAMERA_POSITION_W, convention="opengl"),
            renderer_cfg=IsaacRtxRendererCfg(),
        )
        env_cfg.scene.pose_camera = camera
        rig = make_configclass("PoseCameraRig", [("pose_camera", CameraCfg, camera)])()
        env_cfg.observations = make_camera_observation_cfg(rig)
        env_cfg.events.target = EventTermCfg(func=_reset_target_pose, mode="reset", params={"deformable": deformable})
        env_cfg.sim.gravity = (0.0, 0.0, 0.0)
        if backend == "newton" and deformable:
            env_cfg.sim.physics = NewtonCfg(solver_cfg=VBDSolverCfg(), num_substeps=4)
        return env_cfg

    scene = Scene(assets=[target, AssetRegistry().get_asset_by_name("light")()])
    arena = IsaacLabArenaEnvironment(name="camera_reset_object_pose", scene=scene, env_cfg_callback=configure)
    return ArenaEnvBuilder(arena, ArenaEnvBuilderCfg(presets=backend)).make_registered()


def _capture_pose_frame(env, observations, t_E, deformable, label, output_dir):
    from PIL import Image

    base = env.unwrapped
    rgb = observations["camera_obs"]["pose_camera_rgb"][0].detach().cpu().clone()
    asset = base.scene["target"]
    t_W = asset.data.nodal_pos_w.torch[0].mean(dim=0) if deformable else asset.data.root_pos_w.torch[0]
    expected_t_W = torch.tensor(t_E, device=base.device) + base.scene.env_origins[0]
    # Verify the reset event wrote the intended physics state independently of rendering.
    torch.testing.assert_close(t_W, expected_t_W, atol=1e-3, rtol=0)
    intrinsics = base.scene["pose_camera"].data.intrinsic_matrices.torch[0].cpu()
    depth = CAMERA_POSITION_W[2] - t_E[2]
    expected_uv = torch.tensor(
        [intrinsics[0, 2] + intrinsics[0, 0] * t_E[0] / depth, intrinsics[1, 2] - intrinsics[1, 1] * t_E[1] / depth]
    )
    pixels = rgb.float()
    red_mask = (pixels[..., 0] > 50) & (pixels[..., 0] > 1.5 * pixels[..., 1]) & (pixels[..., 0] > 1.5 * pixels[..., 2])
    indices_vu = red_mask.nonzero().float()
    actual_uv = indices_vu.mean(dim=0).flip(0) if len(indices_vu) else torch.full((2,), float("nan"))
    error = torch.linalg.vector_norm(actual_uv - expected_uv).item() if len(indices_vu) else None
    Image.fromarray(rgb.numpy()).save(output_dir / f"{label}.png")
    return {
        "label": label,
        "expected_uv": expected_uv.tolist(),
        "actual_uv": actual_uv.tolist() if len(indices_vu) else None,
        "pixel_error": error,
        "red_pixels": len(indices_vu),
        "physics_position_w": t_W.detach().cpu().tolist(),
        "expected_position_w": expected_t_W.cpu().tolist(),
    }


def _collect_reset_frames(simulation_app, backend, deformable, hard_reset, output_dir, frames):
    env = _build_pose_environment(backend, deformable)
    base = env.unwrapped
    try:
        with torch.inference_mode():
            actions = torch.zeros(env.action_space.shape, device=base.device)
            for episode, t_E in enumerate(RESET_POSITIONS_E):
                if hard_reset:
                    base.sim.reset()
                observations, _ = env.reset()
                # Preserve frame 0 before any test-driven render or physics step.
                frames.append(
                    _capture_pose_frame(env, observations, t_E, deformable, f"episode{episode}_frame0", output_dir)
                )
                observations, *_ = env.step(actions)
                frames.append(
                    _capture_pose_frame(env, observations, t_E, deformable, f"episode{episode}_frame1", output_dir)
                )
                if episode == 0:
                    _write_target_pose(base, torch.tensor([0], device=base.device), END_POSITION_E, deformable)
                    observations, *_ = env.step(actions)
                    end = _capture_pose_frame(
                        env, observations, END_POSITION_E, deformable, "episode0_last", output_dir
                    )
                    (output_dir / "episode0_last.json").write_text(json.dumps(end, indent=2))
                    assert (
                        end["pixel_error"] is not None and end["pixel_error"] <= PIXEL_TOLERANCE
                    ), f"End-of-episode positive control failed: {end}"
    finally:
        (output_dir / "frames.json").write_text(json.dumps(frames, indent=2))
        env.close()
    return True


@pytest.fixture(scope="module", params=RESET_CASES)
def reset_pose_frames(request, tmp_path_factory):
    backend, deformable, hard_reset = request.param
    output_dir = tmp_path_factory.mktemp(f"{backend}_{'deformable' if deformable else 'rigid'}_{hard_reset}")
    frames = []
    assert run_function_with_persistent_simulation_app(
        _collect_reset_frames,
        headless=True,
        enable_cameras=True,
        backend=backend,
        deformable=deformable,
        hard_reset=hard_reset,
        output_dir=output_dir,
        frames=frames,
    )
    return backend, deformable, hard_reset, frames


@pytest.mark.with_cameras
@pytest.mark.parametrize(
    "frame_index", range(4), ids=["initial-frame0", "initial-frame1", "second-frame0", "second-frame1"]
)
def test_camera_frames_show_reset_object_pose(reset_pose_frames, frame_index, request):
    """Locate the object in the first two observations of the initial and subsequent episodes."""
    backend, deformable, hard_reset, frames = reset_pose_frames
    frame = frames[frame_index]
    assert frame["red_pixels"] > 0, f"No visible target in {backend} {frame['label']}: {frame}"
    if backend == "physx" and frame_index % 2 == 0 and (deformable or hard_reset or frame_index == 0):
        # Keep checking the pixels: XPASS must fail once Lab publishes these reset states before physics advances.
        request.node.add_marker(
            pytest.mark.xfail(
                strict=True,
                reason="Lab PhysX frame 0 retains pre-reset geometry/initial transforms; NVBug 7141102",
            )
        )
    assert (
        frame["pixel_error"] is not None and frame["pixel_error"] <= PIXEL_TOLERANCE
    ), f"{backend}, deformable={deformable}, hard_reset={hard_reset}: {frame}"


def _test_newton_camera_observation_after_hard_reset(simulation_app) -> bool:
    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.embodiments.franka.franka import FrankaIKEmbodiment
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.utils.camera_renderer import CameraRenderer
    from isaaclab_arena.utils.physics_backend import PhysicsBackend

    assets = AssetRegistry()
    # Geometry and explicit lights make a black image invalid for this scene.
    scene = Scene(
        assets=[assets.get_asset_by_name(name)() for name in ("maple_table_robolab", "light", "directional_light")]
    )
    arena = IsaacLabArenaEnvironment(
        name="newton_camera_observation_after_hard_reset",
        embodiment=FrankaIKEmbodiment(enable_cameras=True),
        scene=scene,
    )
    builder = ArenaEnvBuilder(
        arena,
        ArenaEnvBuilderCfg(presets=PhysicsBackend.NEWTON, camera_renderer=CameraRenderer.ISAAC_RTX),
    )
    env = builder.make_registered()
    try:
        with torch.inference_mode():
            for episode in range(2):
                # Match record_demos.py: rebuilding the renderer can clear its annotator buffers.
                env.unwrapped.sim.reset()
                observations, _ = env.reset()
                # Inspect frame 0 before a step or an extra render can hide the regression.
                rgb = observations["camera_obs"]["wrist_cam_rgb"]
                assert rgb.any(), f"Newton returned a black first camera frame after hard reset {episode}"
                env.step(torch.zeros(env.action_space.shape, device=env.unwrapped.device))
    finally:
        env.close()
    return True


@pytest.mark.with_newton
@pytest.mark.with_cameras
def test_newton_camera_observation_after_hard_reset():
    """Keep the first Newton camera observation nonblack after hard resets."""
    assert run_function_with_persistent_simulation_app(
        _test_newton_camera_observation_after_hard_reset,
        headless=True,
        enable_cameras=True,
    )
