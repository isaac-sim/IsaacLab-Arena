# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Default physics step and control rate of Arena environments."""

ARENA_SIM_DT = 1 / 120
"""Physics step of an Arena environment, in seconds."""

ARENA_DECIMATION = 8
"""Physics steps per control step of an Arena environment, for 15 Hz control at ``ARENA_SIM_DT``."""
