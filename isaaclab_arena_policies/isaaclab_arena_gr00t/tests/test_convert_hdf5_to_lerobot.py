# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import h5py
import multiprocessing as mp
import shutil
import subprocess

import pandas as pd
import pytest

from isaaclab_arena_gr00t.lerobot import convert_hdf5_to_lerobot as converter
from isaaclab_arena_gr00t.lerobot.config.dataset_config import Gr00tDatasetConfig
from isaaclab_arena_gr00t.lerobot.convert_hdf5_to_lerobot import convert_hdf5_to_lerobot
from isaaclab_arena_gr00t.tests.utils.constants import TestConstants
from isaaclab_arena_gr00t.tests.utils.lerobot import create_g1_export_config
from isaaclab_arena_gr00t.utils.io_utils import create_config_from_yaml

pytestmark = pytest.mark.gr00t_policy


def test_export_reports_second_video_failure(tmp_path):
    config = create_g1_export_config(tmp_path, 2)
    root = config.lerobot_data_dir
    # Make only the second video path unwritable. The first video can still supply feature metadata.
    second_video = config.video_path.format(episode_chunk=0, episode_index=1, video_key=config.video_name_lerobot)
    (root / second_video).mkdir(parents=True)

    with pytest.raises(RuntimeError, match="video"):
        convert_hdf5_to_lerobot(config)

    first_video = config.video_path.format(episode_chunk=0, episode_index=0, video_key=config.video_name_lerobot)
    assert (root / first_video).is_file()
    assert not (root / "meta/info.json").exists()


@pytest.mark.parametrize("failure", ["corrupt", "short", "worker_exit"])
def test_export_rejects_incomplete_second_video(tmp_path, monkeypatch, failure):
    config = create_g1_export_config(tmp_path, 2)
    write = converter.imageio.mimwrite

    def write_video(path, frames, **kwargs):
        if path.name == "episode_000001.mp4":
            if failure == "corrupt":
                path.write_bytes(bytes(4096))
                return
            if failure == "worker_exit":
                # Bypass the worker's Exception handler and its failure event.
                raise SystemExit(1)
            frames = frames[:-1]
        write(path, frames, **kwargs)

    # The worker must inherit the patched writer.
    monkeypatch.setattr(converter, "mp", mp.get_context("fork"))
    monkeypatch.setattr(converter.imageio, "mimwrite", write_video)
    with pytest.raises(RuntimeError, match="video"):
        convert_hdf5_to_lerobot(config)
    assert not (config.lerobot_data_dir / "meta/info.json").exists()


@pytest.mark.parametrize("failure", ["camera", "parquet", "interrupt"])
def test_export_stops_workers_on_early_error(tmp_path, monkeypatch, failure):
    config = create_g1_export_config(tmp_path, 2)
    if failure == "camera":
        with h5py.File(config.hdf5_file_path, "r+") as data:
            del data["data/demo_1/camera_obs"]
        error = KeyError
    elif failure == "parquet":
        path = config.data_path.format(episode_chunk=0, episode_index=1)
        (config.lerobot_data_dir / path).mkdir(parents=True)
        error = OSError
    else:

        def interrupt(*args, **kwargs):
            raise KeyboardInterrupt

        monkeypatch.setattr(pd.DataFrame, "to_parquet", interrupt)
        error = KeyboardInterrupt

    children = set(mp.active_children())
    with pytest.raises(error):
        convert_hdf5_to_lerobot(config)
    assert set(mp.active_children()) <= children
    assert not (config.lerobot_data_dir / "meta/info.json").exists()


def test_export_propagates_failed_video_probe(tmp_path, monkeypatch):
    config = create_g1_export_config(tmp_path, 1)

    check_output = subprocess.check_output

    def fail_probe(cmd, **kwargs):
        if cmd[0] != "ffprobe":
            return check_output(cmd, **kwargs)
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(converter.subprocess, "check_output", fail_probe)
    with pytest.raises(subprocess.CalledProcessError):
        convert_hdf5_to_lerobot(config)
    assert not (config.lerobot_data_dir / "meta/info.json").exists()


def test_video_metadata_timeout(monkeypatch):
    monkeypatch.setattr(converter, "wait_for_video_completion", lambda *args, **kwargs: False)
    with pytest.raises(TimeoutError, match="missing.mp4"):
        converter.get_video_metadata("missing.mp4")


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
