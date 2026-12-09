# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Camera renderer identifiers shared across Arena layers."""

from enum import Enum


class CameraRenderer(str, Enum):
    """Renderers that draw the embodiment cameras in Arena.

    Isaac Lab removed the Isaac RTX camera renderer (isaac-sim/IsaacLab#9428), and its OVRTX renderer cannot run with
    Kit, which Arena runs on, so Newton Warp is the only one.
    """

    NEWTON_WARP = "newton_warp"
    """Newton's Warp ray tracer, which renders Newton's model of the scene on the GPU, with either physics backend.
    Renders tiled cameras only."""

    def __str__(self) -> str:
        return self.value
