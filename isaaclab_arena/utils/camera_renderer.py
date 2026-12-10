# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Camera renderer identifiers shared across Arena layers."""

from enum import Enum


class CameraRenderer(str, Enum):
    """Renderers that draw the embodiment cameras in Arena."""

    OVRTX = "ovrtx"
    """Standalone RTX renderer. Supports per-environment camera calibration."""

    ISAAC_RTX = OVRTX
    """Compatibility name for Arena configurations authored before the OVRTX migration."""

    NEWTON_WARP = "newton_warp"
    """Newton's Warp ray tracer, which renders Newton's model of the scene on the GPU. Renders tiled cameras with either physics backend."""

    @classmethod
    def _missing_(cls, value: object):
        if value in ("isaac_rtx", "isaacsim_rtx", "rtx"):
            return cls.OVRTX
        return None

    def __str__(self) -> str:
        return self.value
