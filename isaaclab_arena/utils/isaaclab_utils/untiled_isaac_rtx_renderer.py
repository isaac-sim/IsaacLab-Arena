# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Independent RGB render products for Isaac RTX cameras."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from uuid import uuid4

import warp as wp
from isaaclab.app.settings_manager import get_settings_manager
from isaaclab.renderers import RenderBufferKind
from isaaclab.renderers.camera_render_spec import CameraRenderSpec
from isaaclab.sensors import CameraCfg
from isaaclab.utils.warp import ProxyArray
from isaaclab_physx.renderers.isaac_rtx_renderer import IsaacRtxRenderData, IsaacRtxRenderer
from isaaclab_physx.renderers.isaac_rtx_renderer_cfg import IsaacRtxRendererCfg

if TYPE_CHECKING:
    from isaaclab.sensors.camera.camera_data import CameraData


class UnTiledIsaacRtxRenderer(IsaacRtxRenderer):
    """Render RGB cameras independently and write into the usual batched buffers."""

    def supported_output_types(self):
        """Publish only the RGB/RGBA outputs written by the independent products."""
        supported = super().supported_output_types()
        return {kind: supported[kind] for kind in (RenderBufferKind.RGB, RenderBufferKind.RGBA)}

    def create_render_data(self, spec: CameraRenderSpec) -> list[IsaacRtxRenderData]:
        """Create one RGB annotator and render product per environment."""
        import omni.replicator.core as rep

        # Isaac Lab removed the prepare_cameras hook (isaac-sim/IsaacLab#8279), so check the camera here, where its
        # config first reaches the renderer.
        assert_camera_cfg_compatible_with_independent_rendering(spec.cfg)

        children = []
        for path in spec.camera_prim_paths:
            # Give each environment its own camera projection and render product.
            child_spec = replace(spec, camera_prim_paths=(path,), num_instances=1, view_count=1)
            product = rep.create.render_product(
                camera=path,
                resolution=(spec.cfg.width, spec.cfg.height),
                name=f"independent_camera_{uuid4().hex}",
            )
            # Replicator's RGB annotator returns RGBA pixels on the simulation device.
            annotator = rep.AnnotatorRegistry.get_annotator("rgb", device=spec.device, do_array_copy=False)
            annotator.attach([product.path])
            # Reuse the RTX buffer-writing and cleanup code for each product.
            child = IsaacRtxRenderData(annotators={"rgba": annotator}, render_product=product, spec=child_spec)
            _register_color_render_product(child)
            children.append(child)
        return children

    def set_outputs(self, render_data: list[IsaacRtxRenderData], output_data: dict[str, ProxyArray]) -> None:
        """Bind each product to its slice of the shared camera output buffers."""
        for i, child in enumerate(render_data):
            outputs = {name: ProxyArray(value.warp[i : i + 1]) for name, value in output_data.items()}
            super().set_outputs(child, outputs)

    def update_camera_intrinsics(
        self, render_data: list[IsaacRtxRenderData], intrinsics: wp.array, parameters: wp.array
    ) -> None:
        """Apply each environment's calibration to its independent render product."""
        # Intrinsic matrices are batched on axis 0; calibration parameters store one environment per column.
        for i, child in enumerate(render_data):
            super().update_camera_intrinsics(child, intrinsics[i : i + 1], parameters[:, i : i + 1])

    def render(self, render_data: list[IsaacRtxRenderData]) -> None:
        """Write each environment's pixels into its camera output slice."""
        self.render_batch([render_data])

    def render_batch(self, render_data: list[list[IsaacRtxRenderData]]) -> None:
        """Render all camera products together using one shared RTX update."""
        products = []
        for camera_data in render_data:
            products.extend(camera_data)
        super().render_batch(products)

    def read_output(self, render_data: list[IsaacRtxRenderData], camera_data: CameraData) -> None:
        """Clear metadata for RGB/RGBA outputs, which carry no annotator metadata."""
        for name in camera_data.info:
            camera_data.info[name] = None

    def cleanup(self, render_data: list[IsaacRtxRenderData] | None) -> None:
        """Detach annotators and release every owned render product."""
        if render_data is not None:
            for child in render_data:
                if child.render_product is not None:
                    super().cleanup(child)


def _register_color_render_product(render_data: IsaacRtxRenderData) -> None:
    """Count render_data as a color product and keep RTX color rendering on, as IsaacRtxRenderer does for its own.

    In headless runs, IsaacRtxRenderer.cleanup turns color rendering off once no color product remains, which would
    leave an uncounted product rendering black frames. Its cleanup also removes this count.
    """
    # IsaacRtxRenderer has no public hook for this count, so this mirrors its create_render_data.
    render_data.color_render_registered = True
    IsaacRtxRenderer._active_color_products += 1
    get_settings_manager().set("/rtx/sdg/force/disableColorRender", False)


def assert_camera_cfg_compatible_with_independent_rendering(camera_cfg: CameraCfg) -> None:
    """Require an RTX RGB camera without ISP or a custom background."""
    assert isinstance(
        camera_cfg.renderer_cfg, IsaacRtxRendererCfg
    ), "Untiled Arena cameras require the Isaac RTX renderer"
    assert camera_cfg.renderer_cfg.class_type in (
        IsaacRtxRendererCfg().class_type,
        IsaacRtxRenderer,
        UnTiledIsaacRtxRenderer,
    ), "Untiled Arena cameras cannot replace a custom renderer"
    assert camera_cfg.data_types and set(camera_cfg.data_types) <= {
        "rgb",
        "rgba",
    }, "Untiled Arena cameras currently support only RGB/RGBA outputs"
    assert camera_cfg.isp_cfg is None, "Untiled Arena cameras do not support ISP"
    assert camera_cfg.background_color is None, "Untiled Arena cameras do not support custom background colors"
