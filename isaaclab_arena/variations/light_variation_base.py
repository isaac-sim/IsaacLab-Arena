# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build-time variations of a light's properties."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

from isaaclab_arena.variations.variation_base import BuildTimeVariationBase, VariationBaseCfg

if TYPE_CHECKING:
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import LightCfg

    from isaaclab_arena.assets.object_library import LightBase


class LightVariationBase(BuildTimeVariationBase):
    """Vary a property of a light that the renderer must support."""

    def __init__(self, light: LightBase, cfg: VariationBaseCfg, name: str):
        super().__init__(cfg=cfg, name=name)
        self._light = light

    def assert_supported_in_mdp2(self) -> None:
        """Check that Newton Warp cameras render the target light."""
        super().assert_supported_in_mdp2()
        self._assert_rendered(self._light.spawner_cfg, self._light.prim_path or "")

    def validate_mdp2_scene(self, scene_cfg: InteractiveSceneCfg, sample: list[float]) -> None:
        """Check that the final scene still renders the sampled light property."""
        light = getattr(scene_cfg, self._light.name, None)
        assert light is not None and light.spawn is not None, f"Missing MDP2 light '{self._light.name}'"
        self._assert_rendered(light.spawn, light.prim_path)
        assert self._matches_sample(light, sample), (
            f"MDP2 variation '{self._light.name}.{self.name}' sampled {sample} but the final light settings differ. "
            "Remove the conflicting override or disable the variation."
        )

    @abstractmethod
    def _matches_sample(self, light: AssetBaseCfg, sample: list[float]) -> bool:
        """Return whether the light uses this variation's recorded value."""

    def _assert_rendered(self, spawner: LightCfg, path: str) -> None:
        import isaaclab.sim as sim_utils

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
