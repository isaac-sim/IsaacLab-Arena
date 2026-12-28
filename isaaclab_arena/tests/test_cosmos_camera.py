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


def _build_scene(cosmos: CosmosCameraCfg | None = None):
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
    env_cfg, _ = ArenaEnvBuilder(environment, cfg).build_env_cfg()
    return env_cfg.scene


def _test_cosmos_camera(simulation_app, monkeypatch):
    generated = object()

    def episode_frame_budget(env_cfg, update_period):
        assert env_cfg.episode_length_s == 3.0
        assert update_period == 0.125
        return 1, 24, 25

    def cosmos_camera(camera, client, *, near, far):
        assert camera.prim_path.endswith("/external_camera")
        assert client.max_episode_frames == 25
        assert client.prompt_files == "studio.txt"
        assert client.endpoint == "unix:///tmp/cosmos.sock"
        assert (near, far) == (0.1, 2.0)
        return generated

    transfer = SimpleNamespace(
        CosmosTransferClientCfg=SimpleNamespace, episode_frame_budget=episode_frame_budget, cosmos_camera=cosmos_camera
    )
    monkeypatch.setitem(sys.modules, "isaaclab_cosmos_transfer", transfer)
    scene = _build_scene(
        CosmosCameraCfg(
            camera="external_camera", prompt_file="studio.txt", endpoint="unix:///tmp/cosmos.sock", near=0.1, far=2.0
        )
    )
    assert scene.external_camera is generated
    assert scene.external_camera_2.data_types == ["rgb"]
    assert scene.wrist_camera.data_types == ["rgb"]
    return True


def test_cosmos_camera(monkeypatch):
    result = run_function_with_persistent_simulation_app(_test_cosmos_camera, monkeypatch=monkeypatch)
    assert result


def _test_without_cosmos_transfer(simulation_app, monkeypatch):
    monkeypatch.setitem(sys.modules, "isaaclab_cosmos_transfer", None)
    scene = _build_scene()
    assert scene.external_camera.data_types == ["rgb"]
    with pytest.raises(AssertionError, match="missing_camera"):
        _build_scene(CosmosCameraCfg(camera="missing_camera"))
    with pytest.raises(ImportError, match="isaaclab_demos"):
        _build_scene(CosmosCameraCfg(camera="external_camera"))
    return True


def test_without_cosmos_transfer(monkeypatch):
    result = run_function_with_persistent_simulation_app(_test_without_cosmos_transfer, monkeypatch=monkeypatch)
    assert result
