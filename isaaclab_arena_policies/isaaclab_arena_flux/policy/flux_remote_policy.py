# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab_arena.assets.register import register_policy
from isaaclab_arena.policy.policy_base import PolicyBase
from isaaclab_arena.policy.remote_policy_base import RemoteChunkReplayPolicy
from isaaclab_arena_flux.policy.flux_remote_config import FluxRemotePolicyCfg

if TYPE_CHECKING:
    from isaaclab_arena_flux.policy.droid_adapter import FluxDroidAdapter

# FLUX Action serves over openpi's WebsocketPolicyServer (flux-action serve-robolab), so this
# reuses the shared openpi-protocol machinery (RemoteChunkReplayPolicy). Like Cosmos, the server
# returns the chunk under the singular "action" key and takes the Cosmos DROID wire format
# (see FluxDroidAdapter).


@register_policy
class FluxRemotePolicy(RemoteChunkReplayPolicy, PolicyBase[FluxRemotePolicyCfg]):
    """FLUX 3 Action remote closed-loop policy, parameterized by an embodiment adapter."""

    name = "flux_remote"
    server_response_actions_key = "action"

    def __init__(self, config: FluxRemotePolicyCfg) -> None:
        adapter = _resolve_flux_embodiment_adapter(config.flux_embodiment_adapter)
        super().__init__(config, adapter, config.open_loop_horizon)

    @classmethod
    def default_image_size(cls, config: FluxRemotePolicyCfg) -> tuple[int, int]:
        """Return the (height, width) the selected FLUX adapter resizes camera images to."""
        adapter = _resolve_flux_embodiment_adapter(config.flux_embodiment_adapter)
        return adapter.IMAGE_H, adapter.IMAGE_W


def _resolve_flux_embodiment_adapter(key: str) -> FluxDroidAdapter:
    """Instantiate the adapter registered under ``key``.

    Imports are deferred to call time so adapter modules can import the shared
    ``EmbodimentAdapter`` at module top without creating a circular import.
    """
    if key == "droid":
        from isaaclab_arena_flux.policy.droid_adapter import FluxDroidAdapter

        return FluxDroidAdapter()
    raise ValueError(f"Unknown flux_embodiment_adapter {key!r}; expected 'droid'")
