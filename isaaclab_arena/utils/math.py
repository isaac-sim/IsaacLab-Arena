# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import torch


def normalize_value(value: torch.Tensor, min_value: float, max_value: float):
    return (value - min_value) / (max_value - min_value)


def unnormalize_value(value: float, min_value: float, max_value: float):
    return min_value + (max_value - min_value) * value


def constant_rows_like(values: tuple[float, ...], reference: torch.Tensor) -> torch.Tensor:
    """Return ``values`` as one row per row of ``reference``, with the dtype and device of ``reference``."""
    # Filling each column, rather than copying torch.tensor(values) from the host, lets CUDA graphs capture this on GPU.
    rows = reference.new_zeros((reference.shape[0], len(values)))
    for column, value in enumerate(values):
        rows[:, column] = value
    return rows
