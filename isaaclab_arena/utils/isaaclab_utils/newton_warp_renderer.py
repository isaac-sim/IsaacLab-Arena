# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Newton Warp rendering for Arena's scene lighting and remote USD textures."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import warp as wp
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sensors.camera.camera_cfg import render_data_types
from isaaclab_newton.renderers import NewtonWarpRenderer, NewtonWarpRendererCfg
from newton import Mesh
from newton.utils import ColorSpace

RTX_INTENSITY_PER_NEWTON_RADIANCE = 1000.0
"""Ratio of Arena's light intensities, set for Isaac RTX, to the radiance that Newton Warp cameras take.

Isaac Lab's Newton Warp renderer takes a dome or distant light's intensity as linear radiance, which saturates every
surface to white above about one. Arena's lights have intensities of about a thousand."""


def _load_encoded_udim_textures(model) -> None:
    """Load UDIM albedo atlases when Kit percent-encodes their token in a remote URL."""
    # Newton already packs the sampled tiles and remaps mesh UVs for literal <UDIM>
    # paths. Kit's remote resolver can return %3CUDIM%3E, bypassing that import path.
    meshes_by_pattern = defaultdict(dict)
    for mesh in model.shape_source:
        if isinstance(mesh, Mesh) and isinstance(mesh.texture, str):
            pattern = re.sub("%3[cC]UDIM%3[eE]", "<UDIM>", mesh.texture)
            if pattern != mesh.texture:
                meshes_by_pattern[pattern][id(mesh)] = mesh
    if not meshes_by_pattern:
        return

    # TODO(qianl, 2026-12-10): Remove once Newton's USD importer reads %3CUDIM%3E paths.
    # Deferred so a Newton update that moves this private class only affects scenes that need it.
    from newton._src.usd._mesh_loading import _UdimTexture

    for pattern, meshes_by_id in meshes_by_pattern.items():
        # Each shared mesh must receive its UV transform only once. As in Newton's
        # importer, meshes without sampled tiles use their untextured material.
        meshes = list(meshes_by_id.values())
        for mesh in meshes:
            mesh.texture = None
        _UdimTexture(pattern, ColorSpace.SRGB).apply_to(meshes)


class ArenaNewtonWarpRenderer(NewtonWarpRenderer):
    """Newton Warp renderer that lights the scene with its lights divided by
    ``RTX_INTENSITY_PER_NEWTON_RADIANCE``.

    The USD lights keep their intensities, so Isaac RTX cameras, the Kit viewport, and its recordings stay lit as
    before.
    """

    def initialize(self) -> None:
        backend = self._sim.get_or_create_backend(self.newton_cfg)
        _load_encoded_udim_textures(backend.model)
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


def configure_arena_newton_warp_renderer(scene_cfg: InteractiveSceneCfg) -> None:
    """Check the outputs of every Newton Warp camera of ``scene_cfg`` and render it with ``ArenaNewtonWarpRenderer``.

    Changes ``scene_cfg`` in place; calling it again leaves the config unchanged.

    Args:
        scene_cfg: Scene config of an environment. Its cameras include any that an environment callback added as
            attributes.
    """
    for name, entity_cfg in list(vars(scene_cfg).items()):
        setattr(scene_cfg, name, with_arena_lighting(name, entity_cfg))


def with_arena_lighting(name: str, entity_cfg: Any) -> Any:
    """Return a scene entity config, with :class:`ArenaNewtonWarpRenderer` as the renderer if it is a Newton Warp
    camera, and unchanged otherwise.

    Args:
        name: The entity's name in the scene.
        entity_cfg: The entity's config.
    """
    if not (isinstance(entity_cfg, CameraCfg) and isinstance(entity_cfg.renderer_cfg, NewtonWarpRendererCfg)):
        return entity_cfg
    unsupported = set(render_data_types(entity_cfg)).difference(entity_cfg.renderer_cfg.supported_output_types())
    assert not unsupported, (
        f"Newton Warp cannot render {sorted(unsupported)} for camera '{name}'. "
        "Select the Isaac RTX camera renderer for these outputs."
    )
    if entity_cfg.renderer_cfg.class_type is ArenaNewtonWarpRenderer:
        return entity_cfg
    renderer_cfg = entity_cfg.renderer_cfg.replace(class_type=ArenaNewtonWarpRenderer)
    return entity_cfg.replace(renderer_cfg=renderer_cfg)
