# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import h5py
from pathlib import Path

from isaaclab_arena_gr00t.lerobot.config.dataset_config import Gr00tDatasetConfig
from isaaclab_arena_gr00t.tests.utils.constants import TestConstants
from isaaclab_arena_gr00t.utils.io_utils import load_config_from_yaml


def create_g1_export_config(tmp_path: Path, num_episodes: int) -> Gr00tDatasetConfig:
    """Build short episodes from the G1 fixture for multi-episode conversion tests."""
    data_dir = Path(TestConstants.test_data_dir)
    config = load_config_from_yaml(
        data_dir / "test_g1_locomanip_lerobot/test_g1_locomanip_config.yaml", Gr00tDatasetConfig
    )
    config["data_root"] = tmp_path
    with (
        h5py.File(data_dir / config["hdf5_name"], "r") as source,
        h5py.File(tmp_path / config["hdf5_name"], "w") as out,
    ):
        sample = source["data/demo_0"]
        for index in range(num_episodes):
            demo = out.create_group(f"data/demo_{index}")
            demo["processed_actions"] = sample["processed_actions"][:5]
            for group in ("obs", "action", "camera_obs"):
                for key, dataset in sample[group].items():
                    demo[f"{group}/{key}"] = dataset[:5]
    return Gr00tDatasetConfig(**config)
