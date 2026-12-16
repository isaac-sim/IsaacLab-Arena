# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from isaaclab_ov.renderers.ovrtx_renderer import OVRTXRenderer


class UntiledOVRTXRenderer(OVRTXRenderer):
    """Give each environment its own render product so its lens calibration reaches the image."""

    def __init__(self, cfg, *, sim):
        super().__init__(cfg, sim=sim)
        # TODO(qianl, 2026-12-15): Use a per-camera limit once Lab exposes it so tiled and untiled
        # cameras can share one OVRTX engine.
        self._max_envs_per_render_product = 1
