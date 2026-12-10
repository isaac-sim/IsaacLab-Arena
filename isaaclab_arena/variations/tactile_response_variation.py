# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Per-env tactile sensor response variation.

Samples per-environment tactile sensor response parameters at reset — sensitivity
gain, taxel dropout probability, additive Gaussian noise standard deviation, and
baseline offset — and stores them on the environment for tactile observation terms.
"""

from __future__ import annotations

import torch
from dataclasses import field
from typing import TYPE_CHECKING

from isaaclab.managers import EventTermCfg, ManagerTermBase
from isaaclab.utils.configclass import configclass

from isaaclab_arena.variations.continuous_sampler import ContinuousSampler
from isaaclab_arena.variations.uniform_sampler import UniformSamplerCfg
from isaaclab_arena.variations.variation_base import RunTimeVariationBase, VariationBaseCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

TACTILE_RESPONSE_DIM = 4
"""Number of per-environment tactile response parameters: (gain, dropout_prob, noise_std, offset)."""

DEFAULT_TACTILE_RESPONSE_ATTR = "_tactile_response_params"
"""Default attribute name on the environment holding the per-env parameter tensor of shape (num_envs, 4)."""


@configclass
class TactileResponseVariationCfg(VariationBaseCfg):
    """Configuration for TactileResponseVariation."""

    sampler_cfg: UniformSamplerCfg = field(
        default_factory=lambda: UniformSamplerCfg(
            low=[0.7, 0.0, 0.0, -4.0],
            high=[1.3, 0.15, 3.0, 4.0],
        )
    )
    """Uniform distribution over (gain_scale, dropout_prob, noise_std, baseline_offset)."""

    state_attr: str = DEFAULT_TACTILE_RESPONSE_ATTR
    """Environment attribute name where the sampled (num_envs, 4) parameter tensor is stored."""


class TactileResponseVariation(RunTimeVariationBase):
    """Vary per-environment tactile sensor response parameters at reset.

    Each reset samples a 4-vector ``(gain_scale, dropout_prob, noise_std, baseline_offset)``
    per resetting environment and writes it into ``getattr(env, cfg.state_attr)``.

    Args:
        asset_name: Scene-entity name of the asset or embodiment that owns the tactile sensors.
        cfg: Tunable parameters. Override the parameter bounds via ``cfg.sampler_cfg``.
        name: Identifier under which this variation is registered on the asset.
    """

    cfg: TactileResponseVariationCfg

    def __init__(
        self,
        asset_name: str = "robot",
        cfg: TactileResponseVariationCfg | None = None,
        name: str = "tactile_response",
    ):
        super().__init__(cfg=cfg if cfg is not None else TactileResponseVariationCfg(), name=name)
        self.asset_name = asset_name

    def build_event_cfg(self) -> tuple[str, EventTermCfg]:
        """Build the reset event term that writes sampled tactile response parameters onto the env."""
        assert self._sampler is not None, (
            f"TactileResponseVariation on '{self.asset_name}' is enabled but no sampler is set; "
            "call apply_cfg with a cfg that sets sampler_cfg before building the env."
        )
        event_name = f"{self.asset_name}_{self.name}_variation"
        event_cfg = EventTermCfg(
            func=ApplyTactileResponseFromSampler,
            mode="reset",
            params={
                "sampler": self._sampler,
                "state_attr": self.cfg.state_attr,
            },
        )
        return event_name, event_cfg


class ApplyTactileResponseFromSampler(ManagerTermBase):
    """Event term: sample and store per-env tactile response parameters at reset."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        sampler: ContinuousSampler = cfg.params["sampler"]
        assert tuple(sampler.shape_per_sample) == (TACTILE_RESPONSE_DIM,), (
            f"ApplyTactileResponseFromSampler expects shape_per_sample ({TACTILE_RESPONSE_DIM},); "
            f"got {tuple(sampler.shape_per_sample)}."
        )
        self._state_attr: str = str(cfg.params["state_attr"])
        self._ensure_state_buffer(env)

    def _ensure_state_buffer(self, env: ManagerBasedEnv) -> torch.Tensor:
        """Allocate the default identity parameter buffer on the environment if absent."""
        buf = getattr(env, self._state_attr, None)
        if buf is None or tuple(buf.shape) != (env.num_envs, TACTILE_RESPONSE_DIM):
            buf = torch.zeros((env.num_envs, TACTILE_RESPONSE_DIM), device=env.device, dtype=torch.float32)
            buf[:, 0] = 1.0
            setattr(env, self._state_attr, buf)
        return buf

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        sampler: ContinuousSampler,
        state_attr: str,  # noqa: ARG002
    ) -> None:
        buf = self._ensure_state_buffer(env)
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=buf.device, dtype=torch.long)
        else:
            env_ids = torch.as_tensor(env_ids, device=buf.device, dtype=torch.long).reshape(-1)
        if env_ids.numel() == 0:
            return

        samples = sampler.sample(num_samples=len(env_ids), env_ids=env_ids)
        samples = samples.to(device=buf.device, dtype=buf.dtype)
        assert samples.shape == (len(env_ids), TACTILE_RESPONSE_DIM), (
            f"Expected tactile response samples of shape ({len(env_ids)}, {TACTILE_RESPONSE_DIM}); "
            f"got {tuple(samples.shape)}."
        )
        assert torch.all(samples[:, 0] >= 0.0), (
            f"TactileResponseVariation gain_scale must be non-negative; min={float(samples[:, 0].min())}."
        )
        assert torch.all((samples[:, 1] >= 0.0) & (samples[:, 1] <= 1.0)), (
            "TactileResponseVariation dropout_prob must lie in [0, 1]; "
            f"range=[{float(samples[:, 1].min())}, {float(samples[:, 1].max())}]."
        )
        assert torch.all(samples[:, 2] >= 0.0), (
            f"TactileResponseVariation noise_std must be non-negative; min={float(samples[:, 2].min())}."
        )
        buf[env_ids] = samples


def apply_tactile_response(
    raw_tactile: torch.Tensor,
    params: torch.Tensor,
    *,
    max_value: float = 255.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply per-environment tactile response parameters to a batch of raw taxel readings.

    Args:
        raw_tactile: Raw tactile tensor of shape ``(num_envs, ...)`` with non-negative readings.
        params: Per-environment response parameters of shape ``(num_envs, 4)`` ordered as
            ``(gain_scale, dropout_prob, noise_std, baseline_offset)``.
        max_value: Upper clamp bound of the output tactile range.
        generator: Optional PyTorch random generator for deterministic dropout and noise draws.

    Returns:
        Perturbed tactile tensor with the same shape and floating dtype as ``raw_tactile.float()``.
    """
    assert raw_tactile.ndim >= 2, f"raw_tactile must have batch dimension plus taxel dims; got {raw_tactile.shape}."
    assert params.shape == (raw_tactile.shape[0], TACTILE_RESPONSE_DIM), (
        f"params must have shape ({raw_tactile.shape[0]}, {TACTILE_RESPONSE_DIM}); got {tuple(params.shape)}."
    )
    assert max_value > 0.0, f"max_value must be positive; got {max_value}."

    x = raw_tactile.to(dtype=torch.float32)
    p = params.to(device=x.device, dtype=torch.float32)
    view_shape = (x.shape[0],) + (1,) * (x.ndim - 1)

    gain = p[:, 0].view(view_shape)
    dropout_prob = p[:, 1].view(view_shape)
    noise_std = p[:, 2].view(view_shape)
    offset = p[:, 3].view(view_shape)

    perturbed = x * gain + offset
    # Apply noise and dropout unconditionally (no torch.any host-device sync) so this helper stays CUDA-graph safe.
    # For noise_std == 0 or dropout_prob == 0, noise * 0 and keep_draw >= 0 (rand in [0, 1)) are exact no-ops.
    noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    perturbed = perturbed + noise * noise_std
    keep_draw = torch.rand(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    perturbed = torch.where(keep_draw >= dropout_prob, perturbed, torch.zeros_like(perturbed))

    return torch.clamp(perturbed, min=0.0, max=max_value)
