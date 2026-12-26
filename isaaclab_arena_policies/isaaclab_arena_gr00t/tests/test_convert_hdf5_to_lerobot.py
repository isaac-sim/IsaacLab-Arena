# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import h5py
import shutil
from json import dumps, loads

import pandas as pd
import pytest

from isaaclab_arena_gr00t.lerobot.config.dataset_config import Gr00tDatasetConfig
from isaaclab_arena_gr00t.lerobot.convert_hdf5_to_lerobot import convert_hdf5_to_lerobot
from isaaclab_arena_gr00t.tests.utils.constants import TestConstants
from isaaclab_arena_gr00t.tests.utils.lerobot import create_g1_export_config
from isaaclab_arena_gr00t.utils.io_utils import create_config_from_yaml

pytestmark = pytest.mark.gr00t_policy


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

    info = loads((g1_ds_config.lerobot_data_dir / "meta" / "info.json").read_text())
    assert info["total_chunks"] == 1
    assert info["splits"] == {"train": "0:1"}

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


@pytest.mark.parametrize(("num_episodes", "expected_chunks"), [(2, 1), (3, 2)])
def test_export_skips_invalid_trajectory(tmp_path, num_episodes, expected_chunks):
    config = create_g1_export_config(tmp_path, num_episodes + 1)
    config.chunks_size = 2
    with h5py.File(config.hdf5_file_path, "r+") as data:
        del data["data/demo_1/obs"]

    convert_hdf5_to_lerobot(config)

    root = config.lerobot_data_dir
    info = loads((root / "meta/info.json").read_text())
    assert info["total_episodes"] == info["total_videos"] == num_episodes
    assert info["total_chunks"] == expected_chunks
    assert info["splits"] == {"train": f"0:{num_episodes}"}
    episodes = [loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines()]
    assert [episode["episode_index"] for episode in episodes] == list(range(num_episodes))
    assert info["total_frames"] == sum(episode["length"] for episode in episodes)
    for index in range(num_episodes):
        chunk = index // config.chunks_size
        parquet = root / config.data_path.format(episode_chunk=chunk, episode_index=index)
        assert pd.read_parquet(parquet)["episode_index"].unique().tolist() == [index]
        video = config.video_path.format(episode_chunk=chunk, episode_index=index, video_key=config.video_name_lerobot)
        assert (root / video).is_file()


@pytest.mark.parametrize("splits", [{"train": "1:2"}, {"train": "0:1", "val": "1:2"}])
def test_export_preserves_explicit_splits(tmp_path, splits):
    config = create_g1_export_config(tmp_path, 2)
    template = loads(config.info_template_path.read_text())
    template["splits"] = splits
    config.info_template_path = tmp_path / "template.json"
    config.info_template_path.write_text(dumps(template))

    convert_hdf5_to_lerobot(config)

    info = loads((config.lerobot_data_dir / "meta/info.json").read_text())
    assert info["splits"] == template["splits"]


def test_export_rejects_no_valid_episodes(tmp_path):
    config = create_g1_export_config(tmp_path, 1)
    with h5py.File(config.hdf5_file_path, "r+") as data:
        del data["data/demo_0/obs"]

    with pytest.raises(ValueError, match="No episodes"):
        convert_hdf5_to_lerobot(config)
    assert not (config.lerobot_data_dir / "meta/info.json").exists()


if __name__ == "__main__":
    test_g1_convert_hdf5_to_lerobot()
