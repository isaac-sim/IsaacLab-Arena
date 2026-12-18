# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_ovrtx_renderer_produces_images_and_cleans_up(simulation_app):
    import torch
    from unittest.mock import patch

    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg
    from isaaclab.utils import configclass
    from isaaclab_ov.renderers import OVRTXRendererCfg

    from isaaclab_arena.assets.object import Object
    from isaaclab_arena.assets.object_type import ObjectType
    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.utils.cameras import ArenaCameraCfg, make_camera_observation_cfg

    def camera_cfg(name, x, **kwargs):
        return CameraCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}",
            height=64,
            width=64,
            data_types=["rgb", "rgba"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=24.0),
            offset=CameraCfg.OffsetCfg(pos=(x, 0.0, 2.0), convention="opengl"),
            **kwargs,
        )

    @configclass
    class CameraRig(ArenaCameraCfg):
        left: CameraCfg = camera_cfg("Left", -0.1)
        right: CameraCfg = camera_cfg("Right", 0.1)

    rig = CameraRig()
    rig.set_use_tiled_camera(False)

    def configure(env_cfg):
        cameras = rig.get_cfg()
        for name in cameras.camera_names():
            setattr(env_cfg.scene, name, getattr(cameras, name))
        # Scene cameras outside the observation terms must keep their lazy readout.
        env_cfg.scene.unobserved_camera = camera_cfg(
            "cube/Unobserved",
            0.0,
            renderer_cfg=OVRTXRendererCfg(),
            update_latest_camera_pose=True,
            max_envs_per_render_product="all",
        )
        env_cfg.observations = make_camera_observation_cfg(cameras)
        return env_cfg

    cube = Object(
        name="cube",
        object_type=ObjectType.RIGID,
        spawner_cfg=sim_utils.CuboidCfg(
            size=(0.3, 0.3, 0.3),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.5, 0.8)),
        ),
    )
    scene = Scene(assets=[cube, AssetRegistry().get_asset_by_name("light")()])
    arena_env = IsaacLabArenaEnvironment(name="test_ovrtx_renderer", scene=scene, env_cfg_callback=configure)
    env = ArenaEnvBuilder(arena_env, ArenaEnvBuilderCfg(num_envs=2)).make_registered()
    try:
        env.reset()
        actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        cameras = [env.unwrapped.scene[name] for name in rig.camera_names()]
        mounted = env.unwrapped.scene["unobserved_camera"]
        assert mounted.cfg.renderer_cfg.renderer_type == "ovrtx"
        t_W_camera_start = mounted.data.pos_w.torch.clone()
        cube_asset = env.unwrapped.scene["cube"]
        t_W_cube_start = cube_asset.data.root_pos_w.torch.clone()
        root_velocity_W = torch.zeros((2, 6), device=env.unwrapped.device)
        root_velocity_W[:, 2] = 1.0
        cube_asset.write_root_velocity_to_sim_index(root_velocity=root_velocity_W)
        renderer = cameras[0]._renderer
        assert all(camera._renderer is renderer for camera in cameras)
        assert all(camera._render_data.num_envs_per_render_product == 1 for camera in cameras)
        assert mounted._renderer is renderer
        assert mounted._render_data.num_envs_per_render_product == 2
        with patch.object(renderer, "render_batch", wraps=renderer.render_batch) as render_batch:
            for _ in range(2):
                render_batch.reset_mock()
                observations, _, _, _, _ = env.step(actions)
                render_batch.assert_called_once()
                assert [id(data) for data in render_batch.call_args.args[0]] == [
                    id(cam._render_data) for cam in cameras
                ]
                with patch.object(cameras[0], "update", wraps=cameras[0].update) as update:
                    env.unwrapped.observation_manager.compute()
                    update.assert_not_called()
                render_batch.assert_called_once()
            render_batch.reset_mock()
            delta_t_W_camera = mounted.data.pos_w.torch - t_W_camera_start
            render_batch.assert_called_once()
            assert [id(data) for data in render_batch.call_args.args[0]] == [id(mounted._render_data)]
        delta_t_W_cube = cube_asset.data.root_pos_w.torch - t_W_cube_start
        assert torch.all(delta_t_W_cube[:, 2] > 0.01)
        torch.testing.assert_close(delta_t_W_camera, delta_t_W_cube, atol=1e-4, rtol=0)
        for name in rig.camera_names():
            image = observations["camera_obs"][f"{name}_rgb"]
            camera_cfg = getattr(rig, name)
            assert image.shape == (2, camera_cfg.height, camera_cfg.width, 3)
            assert image.any(), "The renderer must produce a nonblank image"
            assert image.float().std() > 1.0, "The image must contain scene detail"

        products = renderer.backend.render_products.copy()
        assert len(products) >= len(cameras)
        for camera in cameras:
            output = camera.data.output
            assert output["rgba"].torch.shape == (*output["rgb"].torch.shape[:-1], 4)
            torch.testing.assert_close(output["rgb"].torch, output["rgba"].torch[..., :3])
        env.reset()
        assert renderer.backend.render_products == products
    finally:
        env.close()
    assert not renderer.backend.render_products.intersection(products)
    return True


@pytest.mark.with_cameras
def test_ovrtx_renderer_produces_images_and_cleans_up():
    assert run_function_with_persistent_simulation_app(
        _test_ovrtx_renderer_produces_images_and_cleans_up, enable_cameras=True
    )
