# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build-time variation that picks an HDR environment map for a dome light.

The HDR is sampled once before env-cfg composition and applied via
:meth:`~isaaclab_arena.assets.object_library.DomeLight.add_hdr`.
"""

from __future__ import annotations

from dataclasses import field
from typing import TYPE_CHECKING, Any

from isaaclab.utils.configclass import configclass

from isaaclab_arena.utils.camera_renderer import CameraRenderer
from isaaclab_arena.variations.choice_sampler import ChoiceSamplerCfg
from isaaclab_arena.variations.variation_base import BuildTimeVariationBase, VariationBaseCfg

if TYPE_CHECKING:
    from isaaclab_arena.assets.object_library import DomeLight


@configclass
class HDRImageVariationCfg(VariationBaseCfg):
    """Configuration for :class:`HDRImageVariation`."""

    sampler_cfg: ChoiceSamplerCfg = field(default_factory=ChoiceSamplerCfg)
    """Uniform sampler over registered HDR names; empty choices use every registered HDR."""


class HDRImageVariation(BuildTimeVariationBase):
    """Sample a single HDR and attach it to a :class:`DomeLight` at build time.

    Args:
        light: The dome light to mutate. A reference is captured; ``apply``
            mutates this instance.
        cfg: Tunable parameters. Defaults to sampling over every registered HDR.
            Override the choice sampler via ``cfg.sampler_cfg``.
        name: Identifier under which this variation is registered on the asset.
            Defaults to ``"hdr_image"``.
    """

    cfg: HDRImageVariationCfg

    def __init__(
        self,
        light: DomeLight,
        cfg: HDRImageVariationCfg | None = None,
        name: str = "hdr_image",
    ):
        super().__init__(cfg=cfg if cfg is not None else HDRImageVariationCfg(), name=name)
        self._light = light

    def assert_supported_in_mdp2(self, *, renderer: CameraRenderer = CameraRenderer.NEWTON_WARP) -> None:
        assert renderer is CameraRenderer.OVRTX, "Newton Warp cameras ignore dome lights with an HDR texture."

    def validate_replay_samples(self, samples: list[Any]) -> None:
        """Expand empty sampler choices to all registered HDRs, then validate recorded names."""
        self._set_registered_hdr_choices()
        super().validate_replay_samples(samples)

    def _set_registered_hdr_choices(self) -> None:
        """Expand the default pool and check sampler choices against the HDR registry."""
        from isaaclab_arena.assets.registries import HDRImageRegistry  # noqa: PLC0415

        registry = HDRImageRegistry()
        if not self.sampler.choices:
            hdr_names = registry.get_all_keys()
            assert hdr_names, "HDRImageVariation: no HDRs are registered; cannot sample."
            self.sampler.set_choices(hdr_names)
        for name in self.sampler.choices:
            assert registry.is_registered(name), (
                f"HDRImageVariation: HDR name '{name}' is not registered. "
                f"Registered HDRs: {sorted(registry.get_all_keys())}."
            )

    def _realize_at_build_time(self) -> None:
        from isaaclab_arena.assets.hdr_image import HDRImage  # noqa: PLC0415
        from isaaclab_arena.assets.registries import HDRImageRegistry  # noqa: PLC0415

        assert self.sampler is not None, "HDRImageVariation: sampler not set."
        self._set_registered_hdr_choices()
        hdr_name = self.sampler.sample(num_samples=1)[0]
        hdr_cls: type[HDRImage] = HDRImageRegistry().get_hdr_by_name(hdr_name)
        self._light.add_hdr(hdr_cls())
