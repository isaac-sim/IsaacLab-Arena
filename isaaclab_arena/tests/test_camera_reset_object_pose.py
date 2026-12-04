# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Compare reset camera pixels with rigid and deformable simulation positions."""

import torch
from functools import cache
from itertools import product

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

CAMERA_POSITION_E = (0.0, 0.0, 2.0)
SPAWN_POSITION_E = (0.0, 0.0, 0.4)
RESET_POSITIONS_E = ((-0.4, -0.4, 0.4), (0.4, 0.4, 0.4))
PIXEL_TOLERANCE = 3.0

RESET_CASES = []
for backend, deformable, hard_reset in product(("newton", "physx"), (False, True), (False, True)):
    if backend == "physx" and deformable and hard_reset:
        # Ordinary resets already cover the unresolved nodal-rendering issue below.
        continue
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
            offset=CameraCfg.OffsetCfg(pos=CAMERA_POSITION_E, convention="opengl"),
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


def _capture_pose_frame(env, observations, t_E, deformable, label):
    base = env.unwrapped
    rgb = observations["camera_obs"]["pose_camera_rgb"][0]
    asset = base.scene["target"]
    t_W = asset.data.nodal_pos_w.torch[0].mean(dim=0) if deformable else asset.data.root_pos_w.torch[0]
    expected_t_W = torch.tensor(t_E, device=base.device) + base.scene.env_origins[0]
    # Verify the reset event wrote the intended physics state independently of rendering.
    torch.testing.assert_close(t_W, expected_t_W, atol=1e-3, rtol=0)
    intrinsics = base.scene["pose_camera"].data.intrinsic_matrices.torch[0]
    depth = CAMERA_POSITION_E[2] - t_E[2]
    expected_uv = torch.stack(
        (intrinsics[0, 2] + intrinsics[0, 0] * t_E[0] / depth, intrinsics[1, 2] - intrinsics[1, 1] * t_E[1] / depth)
    )
    pixels = rgb.float()
    red_mask = (pixels[..., 0] > 50) & (pixels[..., 0] > 1.5 * pixels[..., 1]) & (pixels[..., 0] > 1.5 * pixels[..., 2])
    indices_vu = red_mask.nonzero().float()
    red_pixels = len(indices_vu)
    actual_uv = indices_vu.mean(dim=0).flip(0) if red_pixels else None
    error = torch.linalg.vector_norm(actual_uv - expected_uv).item() if actual_uv is not None else None
    return {
        "label": label,
        "expected_uv": expected_uv.cpu().tolist(),
        "actual_uv": actual_uv.cpu().tolist() if actual_uv is not None else None,
        "pixel_error": error,
        "red_pixels": red_pixels,
        "physics_position_w": t_W.detach().cpu().tolist(),
        "expected_position_w": expected_t_W.cpu().tolist(),
    }


def _collect_reset_frames(simulation_app, backend, deformable, hard_reset, frames):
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
                frames.append(_capture_pose_frame(env, observations, t_E, deformable, f"episode{episode}_frame0"))
                observations, *_ = env.step(actions)
                frames.append(_capture_pose_frame(env, observations, t_E, deformable, f"episode{episode}_frame1"))
                observations, *_ = env.step(actions)
                end = _capture_pose_frame(env, observations, t_E, deformable, f"episode{episode}_last")
                assert end["red_pixels"] > 0, f"End-of-episode target is not visible: {end}"
                assert end["pixel_error"] <= PIXEL_TOLERANCE, f"End-of-episode positive control failed: {end}"
    finally:
        env.close()
    return True


@pytest.fixture(scope="module", params=RESET_CASES)
def reset_pose_frames(request):
    backend, deformable, hard_reset = request.param

    # Run simulation work during the test call: the existing shutdown hook
    # tracks call failures, not fixture setup or teardown failures.
    @cache
    def collect_frames():
        frames = []
        result = run_function_with_persistent_simulation_app(
            _collect_reset_frames,
            headless=True,
            enable_cameras=True,
            backend=backend,
            deformable=deformable,
            hard_reset=hard_reset,
            frames=frames,
        )
        return result, frames

    return backend, deformable, hard_reset, collect_frames


@pytest.mark.with_cameras
@pytest.mark.parametrize(
    "frame_index", range(4), ids=["initial-frame0", "initial-frame1", "second-frame0", "second-frame1"]
)
def test_camera_frames_show_reset_object_pose(reset_pose_frames, frame_index):
    """Locate the object in the first two observations of the initial and subsequent episodes."""
    backend, deformable, hard_reset, collect_frames = reset_pose_frames
    result, frames = collect_frames()
    assert result, f"Camera frame collection failed: {backend}, deformable={deformable}, hard_reset={hard_reset}"
    if backend == "physx" and deformable and frame_index % 2 == 0:
        # TODO(qianl, 2026-12-02): Enable when PhysX reset nodal geometry renders before physics advances.
        # https://nvbugs.nvidia.com/7183639
        pytest.skip("PhysX deformable frame 0 retains pre-reset nodal geometry; NVBug 7183639")
    frame = frames[frame_index]
    assert frame["red_pixels"] > 0, f"No visible target in {backend} {frame['label']}: {frame}"
    assert (
        frame["pixel_error"] <= PIXEL_TOLERANCE
    ), f"{backend}, deformable={deformable}, hard_reset={hard_reset}: {frame}"
