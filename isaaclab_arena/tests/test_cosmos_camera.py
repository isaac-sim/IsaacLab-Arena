# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Test the optional Cosmos camera in an Arena environment configuration."""

import sys
from types import SimpleNamespace

import pytest

from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg, CosmosCameraCfg, EmbodimentCamerasCfg
from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def test_cosmos_camera_rejects_prompt_patterns():
    with pytest.raises(AssertionError, match="one file"):
        CosmosCameraCfg(camera="external_camera", prompt_file="prompts/*.txt")


def test_cosmos_camera_requires_manager_based_env():
    cameras = EmbodimentCamerasCfg(cosmos=CosmosCameraCfg(camera="external_camera"))
    with pytest.raises(AssertionError, match="manager-based"):
        ArenaEnvBuilderCfg(env_type="mdp2", cameras=cameras)


def test_cosmos_camera_requires_one_environment():
    cameras = EmbodimentCamerasCfg(cosmos=CosmosCameraCfg(camera="external_camera"))
    with pytest.raises(AssertionError, match="num_envs=1"):
        ArenaEnvBuilderCfg(num_envs=2, cameras=cameras)
    assert ArenaEnvBuilderCfg(num_envs=2).num_envs == 2


def _make_builder(cosmos: CosmosCameraCfg | None = None):
    from isaaclab_arena.embodiments.droid.droid import DroidAbsoluteJointPositionEmbodiment
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene

    def set_capture_period(env_cfg):
        env_cfg.scene.external_camera.update_period = 0.125
        return env_cfg

    environment = IsaacLabArenaEnvironment(
        name="cosmos_camera",
        scene=Scene(),
        embodiment=DroidAbsoluteJointPositionEmbodiment(enable_cameras=True),
        env_cfg_callback=set_capture_period,
    )
    cfg = ArenaEnvBuilderCfg(
        solve_relations=False,
        device="cpu",
        cameras=EmbodimentCamerasCfg(cosmos=cosmos),
        env_cfg_override={"episode_length_s": 3.0},
    )
    return ArenaEnvBuilder(environment, cfg)


def _test_cosmos_camera(simulation_app, monkeypatch, tmp_path):
    generated = SimpleNamespace(render_on_demand=False)
    prompt_file = tmp_path / "studio.txt"
    prompt_file.write_text("Diffuse daylight.")

    def make_client_cfg(prompt_files):
        return SimpleNamespace(prompt=None, prompt_files=prompt_files)

    def episode_frame_budget(env_cfg, update_period):
        assert env_cfg.episode_length_s == 3.0
        assert update_period == 0.125
        return 1, 24, 25

    def cosmos_camera(camera, client, *, near, far):
        assert camera.prim_path.endswith("/external_camera")
        assert client.max_episode_frames == 25
        assert client is client_before_build
        assert client.prompt_files == str(prompt_file)
        assert client.endpoint == "unix:///tmp/cosmos.sock"
        assert (near, far) == (0.1, 2.0)
        return generated

    transfer = SimpleNamespace(
        CosmosTransferClientCfg=make_client_cfg, episode_frame_budget=episode_frame_budget, cosmos_camera=cosmos_camera
    )
    monkeypatch.setitem(sys.modules, "isaaclab_cosmos_transfer", transfer)
    builder = _make_builder(
        CosmosCameraCfg(
            camera="external_camera",
            prompt_file=str(prompt_file),
            endpoint="unix:///tmp/cosmos.sock",
            near=0.1,
            far=2.0,
        )
    )
    builder.cfg.env_cfg_override["scene"] = {"lazy_sensor_update": False}
    client_before_build = builder.cosmos_client_cfg
    assert client_before_build.prompt_files == str(prompt_file)
    env_cfg, _ = builder.build_env_cfg()
    scene = env_cfg.scene
    assert not scene.lazy_sensor_update
    assert scene.external_camera is generated
    assert scene.external_camera.render_on_demand
    assert not scene.wrist_camera.render_on_demand
    assert scene.external_camera_2.data_types == ["rgb"]
    assert scene.wrist_camera.data_types == ["rgb"]
    builder.cfg.env_cfg_override["scene"] = {"num_envs": 2}
    with pytest.raises(AssertionError, match="num_envs=1"):
        builder.build_env_cfg()
    with pytest.raises(AssertionError, match="missing_camera"):
        _make_builder(CosmosCameraCfg(camera="missing_camera")).build_env_cfg()
    return True


def test_cosmos_camera(monkeypatch, tmp_path):
    result = run_function_with_persistent_simulation_app(
        _test_cosmos_camera, monkeypatch=monkeypatch, tmp_path=tmp_path
    )
    assert result


def _test_cosmos_camera_rebuild(simulation_app, monkeypatch):
    def cosmos_camera(camera, client, *, near, far):
        assert client.prompt_files is None
        return camera

    transfer = SimpleNamespace(
        CosmosTransferClientCfg=lambda prompt_files: SimpleNamespace(prompt=None, prompt_files=prompt_files),
        episode_frame_budget=lambda env_cfg, update_period: (1, 24, 25),
        cosmos_camera=cosmos_camera,
    )
    monkeypatch.setitem(sys.modules, "isaaclab_cosmos_transfer", transfer)
    builder = _make_builder(CosmosCameraCfg(camera="external_camera"))
    builder.build_env_cfg()
    # Simulate a prompt selected by a build-time variation, then rebuild with the variation disabled.
    builder.cosmos_client_cfg.prompt_files = ["studio.txt"]
    builder.build_env_cfg()
    return True


def test_cosmos_camera_rebuild_clears_sampled_prompt(monkeypatch):
    result = run_function_with_persistent_simulation_app(_test_cosmos_camera_rebuild, monkeypatch=monkeypatch)
    assert result


def _test_without_cosmos_transfer(simulation_app, monkeypatch):
    monkeypatch.setitem(sys.modules, "isaaclab_cosmos_transfer", None)
    env_cfg, _ = _make_builder().build_env_cfg()
    assert env_cfg.scene.external_camera.data_types == ["rgb"]
    with pytest.raises(AssertionError, match="missing.txt"):
        _make_builder(CosmosCameraCfg(camera="external_camera", prompt_file="missing.txt"))
    with pytest.raises(ImportError, match="--only-group cosmos-transfer"):
        _make_builder(CosmosCameraCfg(camera="external_camera"))
    return True


def test_without_cosmos_transfer(monkeypatch):
    result = run_function_with_persistent_simulation_app(_test_without_cosmos_transfer, monkeypatch=monkeypatch)
    assert result
