# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass

from isaaclab_arena.policy.policy_base import PolicyCfg


@dataclass
class FluxRemotePolicyCfg(PolicyCfg):
    """Connection + runtime config for ``FluxRemotePolicy``."""

    flux_embodiment_adapter: str = "droid"
    """Adapter used to translate Arena observations into the FLUX Action server wire format."""

    policy_device: str = "cuda"
    """Torch device for the returned action tensor."""

    remote_host: str = "localhost"
    """Hostname of the FLUX Action policy server."""

    remote_port: int = 8000
    """Port the FLUX Action policy server listens on."""

    open_loop_horizon: int = 32
    """Number of action steps to replay per server inference call before refetching.
    The released DROID policy predicts 32-step chunks and its reference settings execute all 32."""

    ping_interval: float | None = 20.0
    """Seconds between websocket keepalive pings, or None to disable pings."""

    ping_timeout: float | None = 300.0
    """Seconds to wait for a keepalive pong before dropping, or None to wait indefinitely."""

    def __post_init__(self) -> None:
        assert self.open_loop_horizon > 0, "open_loop_horizon must be positive"
