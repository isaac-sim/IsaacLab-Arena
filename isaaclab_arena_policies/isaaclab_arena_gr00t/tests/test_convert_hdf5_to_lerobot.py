# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import h5py
import multiprocessing as mp
import shutil

import pandas as pd
import pytest

from isaaclab_arena_gr00t.lerobot import convert_hdf5_to_lerobot as converter
from isaaclab_arena_gr00t.lerobot.config.dataset_config import Gr00tDatasetConfig
from isaaclab_arena_gr00t.lerobot.convert_hdf5_to_lerobot import convert_hdf5_to_lerobot
from isaaclab_arena_gr00t.tests.utils.constants import TestConstants
from isaaclab_arena_gr00t.tests.utils.lerobot import create_g1_export_config
from isaaclab_arena_gr00t.utils.io_utils import create_config_from_yaml

pytestmark = pytest.mark.gr00t_policy


def test_export_queues_camera_paths(tmp_path, monkeypatch):
    config = create_g1_export_config(tmp_path, 2)
    # The second camera is linked under a different name in a separate file.
    with h5py.File(config.hdf5_file_path, "r+") as source, h5py.File(tmp_path / "camera.h5", "w") as target:
        cameras = source["data/demo_1/camera_obs"]
        name = config.pov_cam_name_sim
        target["pixels"] = cameras[name][:]
        del cameras[name]
        cameras[name] = h5py.ExternalLink("camera.h5", "/pixels")

    jobs = []
    with h5py.File(config.hdf5_file_path, "r") as source:
        data = source["data"]
        converter._write_episodes(config, data, list(data.keys()), jobs.append, {config.task_index: "test"})

    assert len(jobs) == 2
    for index, (output, camera_path) in enumerate(jobs):
        assert camera_path == f"/data/demo_{index}/camera_obs/{config.pov_cam_name_sim}"
        with h5py.File(config.hdf5_file_path, "r") as source:
            expected = source[camera_path][:-1]
        calls = []
        monkeypatch.setattr(converter.imageio, "mimwrite", lambda *args, **kwargs: calls.append((args, kwargs)))
        converter._write_camera_video(config, camera_path, output)
        (((path, frames), options),) = calls
        assert path == output
        assert options == {"fps": config.fps, "codec": "libx264"}
        assert (frames == expected).all()


def test_export_rejects_camera_read_error(tmp_path):
    config = create_g1_export_config(tmp_path, 2)
    # External storage exposes the shape in the parent, but reading pixels fails in the worker.
    with h5py.File(config.hdf5_file_path, "r+") as source:
        camera = source["data/demo_1/camera_obs"]
        name = config.pov_cam_name_sim
        shape = camera[name].shape
        del camera[name]
        camera.create_dataset(
            name, shape=shape, dtype="u1", external=[(str(tmp_path / "missing.raw"), 0, h5py.h5f.UNLIMITED)]
        )

    children = set(mp.active_children())
    with pytest.raises(RuntimeError, match="video"):
        convert_hdf5_to_lerobot(config)
    assert set(mp.active_children()) <= children
    assert not (config.lerobot_data_dir / "meta/info.json").exists()


def test_g1_convert_hdf5_to_lerobot():
    # Load expected data for comparison
    expected_g1_parquet = pd.read_parquet(
        TestConstants.test_data_dir + "/test_g1_locomanip_lerobot/data/chunk-000/episode_000000.parquet"
    )
    g1_ds_config = create_config_from_yaml(
        TestConstants.test_data_dir + "/test_g1_locomanip_lerobot/test_g1_locomanip_config.yaml", Gr00tDatasetConfig
    )

    # Clean up any existing output directory
    if g1_ds_config.lerobot_data_dir.exists():

        shutil.rmtree(g1_ds_config.lerobot_data_dir)

    # Run conversion
    convert_hdf5_to_lerobot(g1_ds_config)

    # assert it has episodes.jsonl file
    assert (g1_ds_config.lerobot_data_dir / "meta" / "episodes.jsonl").exists()

    # assert it has tasks.jsonl file
    assert (g1_ds_config.lerobot_data_dir / "meta" / "tasks.jsonl").exists()

    # assert it has info.json file
    assert (g1_ds_config.lerobot_data_dir / "meta" / "info.json").exists()

    # assert it has modality.json file
    assert (g1_ds_config.lerobot_data_dir / "meta" / "modality.json").exists()

    # assert it has data/ folder has parquet files
    parquet_files = list((g1_ds_config.lerobot_data_dir / "data").glob("**/*.parquet"))
    assert len(parquet_files) == 1

    # assert it has videos/ folder has mp4 files
    mp4_files = list((g1_ds_config.lerobot_data_dir / "videos").glob("**/*.mp4"))
    assert len(mp4_files) == 1
    # check parquet file contains expected columns
    actual_df = pd.read_parquet(parquet_files[0])
    expected_columns = set(expected_g1_parquet.columns)
    actual_columns = set(actual_df.columns)
    assert expected_columns.issubset(actual_columns), f"Missing columns: {expected_columns - actual_columns}"
    # check parquet file data is the same as expected
    assert actual_df.equals(expected_g1_parquet)

    # remove lerobot_data_dir
    shutil.rmtree(g1_ds_config.lerobot_data_dir.parent)


if __name__ == "__main__":
    test_g1_convert_hdf5_to_lerobot()
