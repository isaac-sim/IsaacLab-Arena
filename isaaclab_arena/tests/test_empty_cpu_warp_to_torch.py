# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import warp as wp
from isaaclab.utils.warp import ProxyArray


@pytest.mark.parametrize(
    ("dtype", "expected_shape"),
    [
        (wp.float32, (1, 0)),
        (wp.vec2f, (1, 0, 2)),
    ],
)
def test_empty_cpu_warp_array_to_torch(dtype, expected_shape):
    array = wp.empty((1, 0), dtype=dtype, device="cpu")

    assert wp.to_torch(array).shape == expected_shape
    assert ProxyArray(array).torch.shape == expected_shape
