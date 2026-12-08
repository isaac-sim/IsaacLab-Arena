# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass

from isaaclab_arena.policy.remote_policy_config import RemoteChunkReplayPolicyCfg


@dataclass
class FluxRemotePolicyCfg(RemoteChunkReplayPolicyCfg):
    """Connection + runtime config for ``FluxRemotePolicy``."""

    flux_embodiment_adapter: str = "droid"
    """Adapter used to translate Arena observations into the FLUX Action server wire format."""

    open_loop_horizon: int = 32
    """Number of action steps to replay per server inference call before refetching.
    The released DROID policy predicts 32-step chunks and its reference settings execute all 32."""

    def __post_init__(self) -> None:
        assert self.open_loop_horizon > 0, "open_loop_horizon must be positive"
