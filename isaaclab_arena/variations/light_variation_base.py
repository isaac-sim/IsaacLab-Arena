# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build-time variations of a light's properties."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab_arena.utils.camera_renderer import CameraRenderer
from isaaclab_arena.variations.variation_base import BuildTimeVariationBase, VariationBaseCfg

if TYPE_CHECKING:
    from isaaclab_arena.assets.object_library import LightBase


class LightVariationBase(BuildTimeVariationBase):
    """Vary a property of a light that the renderer must support."""

    def __init__(self, light: LightBase, cfg: VariationBaseCfg, name: str):
        super().__init__(cfg=cfg, name=name)
        self._light = light

    def assert_supported_in_mdp2(self, *, renderer: CameraRenderer = CameraRenderer.NEWTON_WARP) -> None:
        """OVRTX renders the USD lights directly. Newton Warp supports a subset of them."""
        import isaaclab.sim as sim_utils

        super().assert_supported_in_mdp2(renderer=renderer)
        if renderer is CameraRenderer.OVRTX:
            return
        spawner = self._light.spawner_cfg
        path = self._light.prim_path or ""
        reason = None
        if "{ENV_REGEX_NS}" in path or path.startswith("/World/envs/"):
            reason = "Newton Warp cameras ignore the lights of each world"
        elif isinstance(spawner, sim_utils.DomeLightCfg):
            if spawner.texture_file:
                reason = "Newton Warp cameras ignore dome lights with an HDR texture"
        elif not isinstance(spawner, sim_utils.DistantLightCfg):
            reason = f"Newton Warp cameras cannot render {type(spawner).__name__}"
        assert (
            reason is None
        ), f"{type(self).__name__} '{self.name}' cannot vary the light '{self._light.name}' in MDP2 because {reason}."
