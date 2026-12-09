# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Newton Warp camera renderer that converts Arena's light intensities to the radiance Newton Warp takes."""

from __future__ import annotations

from typing import Any

import warp as wp
from isaaclab_newton.renderers import NewtonWarpRenderer

RTX_INTENSITY_PER_NEWTON_RADIANCE = 1000.0
"""Ratio of Arena's light intensities, set for Isaac RTX, to the radiance that Newton Warp cameras take.

Isaac Lab's Newton Warp renderer takes a dome or distant light's intensity as linear radiance, which saturates every
surface to white above about one. Arena's lights have intensities of about a thousand."""


class ArenaNewtonWarpRenderer(NewtonWarpRenderer):
    """Newton Warp renderer that lights the scene with its lights divided by
    :data:`RTX_INTENSITY_PER_NEWTON_RADIANCE`.

    The USD lights keep their intensities, so the Kit viewport and its recordings, which Isaac RTX renders, stay lit
    as before.
    """

    def initialize(self) -> None:
        super().initialize()
        lighting = getattr(self.backend.model, "isaaclab_lighting", None)
        if lighting is None or not lighting.authored.numpy()[0]:
            # Without authored lights, Newton Warp lights the scene with its own defaults, which are radiance already.
            return
        # Replace the lights that NewtonWarpRenderer.initialize set from the scene's lights.
        self.newton_sensor.set_ambient_light(lighting.ambient.numpy()[0] / RTX_INTENSITY_PER_NEWTON_RADIANCE)
        direction = lighting.distant_direction.numpy()[0]
        if any(direction):
            self.newton_sensor.create_default_light(
                direction=wp.vec3(*direction),
                color=lighting.distant_color.numpy()[0] / RTX_INTENSITY_PER_NEWTON_RADIANCE,
                enable_shadows=self.cfg.enable_shadows and bool(lighting.shadows.numpy()[0]),
            )


def render_newton_warp_cameras_with_arena_lighting(scene_cfg: Any) -> None:
    """Render every Newton Warp camera of ``scene_cfg`` with :class:`ArenaNewtonWarpRenderer`, in place.

    Args:
        scene_cfg: Scene config of an environment. Its cameras include any that an environment callback added as
            attributes.
    """
    from isaaclab.sensors import CameraCfg
    from isaaclab_newton.renderers import NewtonWarpRendererCfg

    for name, camera_cfg in list(vars(scene_cfg).items()):
        if isinstance(camera_cfg, CameraCfg) and isinstance(camera_cfg.renderer_cfg, NewtonWarpRendererCfg):
            renderer_cfg = camera_cfg.renderer_cfg.replace(class_type=ArenaNewtonWarpRenderer)
            setattr(scene_cfg, name, camera_cfg.replace(renderer_cfg=renderer_cfg))
