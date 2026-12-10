# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import os
import warnings

ISAAC_SIM_6_2_ASSET_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2"
"""Asset root of the Isaac Sim 6.2 asset release, which Arena loads Isaac Sim assets from."""

# Isaac Lab release/3.1.0 takes Isaac Sim assets from the 6.3 asset release (isaac-sim/IsaacLab#9519), which lacks
# assets that Arena uses, such as the SimReady assets of the replicator kitchen scenes. Arena runs Isaac Sim 6.2, so it
# keeps the 6.2 asset release unless an asset root or an asset region profile is set. Isaac Lab and Isaac Sim read
# ISAACSIM_ASSET_ROOT before their default asset root; it is set on import so that it applies before they read it.
# TODO(xyao, 2026-12-09): Remove this once Arena moves to Isaac Sim 6.3 and the 6.3 asset release has Arena's assets.
if "ISAACSIM_ASSET_ROOT" not in os.environ and "ISAACSIM_ASSET_REGION_PROFILE" not in os.environ:
    os.environ["ISAACSIM_ASSET_ROOT"] = ISAAC_SIM_6_2_ASSET_ROOT

if not __debug__:
    warnings.warn(
        "Python is running with optimizations enabled (-O, -OO or PYTHONOPTIMIZE), which strips assert statements. "
        "Isaac Lab Arena relies on asserts to check user input, consider running without optimizations.",
        RuntimeWarning,
        stacklevel=2,
    )
