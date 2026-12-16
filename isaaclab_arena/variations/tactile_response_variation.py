# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Per-env tactile sensor response variation backed by an Isaac Lab ``NoiseModel``.

Samples per-environment tactile sensor response parameters at reset — sensitivity
gain, taxel dropout probability, additive Gaussian noise standard deviation, and
baseline offset — and applies them directly inside an ``ObservationTermCfg.noise``
:class:`TactileResponseNoiseModel` managed by Isaac Lab's :class:`ObservationManager`.
"""

from __future__ import annotations

import math
import torch
from dataclasses import field
from typing import TYPE_CHECKING, Any

from isaaclab.managers import EventTermCfg, ManagerTermBase, ObservationGroupCfg, ObservationTermCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import NoiseCfg, NoiseModel, NoiseModelCfg

from isaaclab_arena.variations.continuous_sampler import ContinuousSampler
from isaaclab_arena.variations.uniform_sampler import UniformSamplerCfg
from isaaclab_arena.variations.variation_base import RunTimeVariationBase, VariationBaseCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

TACTILE_RESPONSE_DIM = 4
"""Number of per-environment tactile response parameters: (gain, dropout_prob, noise_std, offset)."""


def _validate_tactile_param_tensor(samples: torch.Tensor, *, context: str) -> None:
    """Validate a ``(N, 4)`` tactile response parameter tensor."""
    assert samples.ndim == 2 and samples.shape[1] == TACTILE_RESPONSE_DIM, (
        f"{context} expected shape (N, {TACTILE_RESPONSE_DIM}); got {tuple(samples.shape)}."
    )
    if samples.numel() == 0:
        return
    assert torch.all(torch.isfinite(samples)), f"{context} contains non-finite values."
    assert torch.all(samples[:, 0] >= 0.0), (
        f"{context} gain_scale must be non-negative; min={float(samples[:, 0].min())}."
    )
    assert torch.all((samples[:, 1] >= 0.0) & (samples[:, 1] <= 1.0)), (
        f"{context} dropout_prob must lie in [0, 1]; "
        f"range=[{float(samples[:, 1].min())}, {float(samples[:, 1].max())}]."
    )
    assert torch.all(samples[:, 2] >= 0.0), (
        f"{context} noise_std must be non-negative; min={float(samples[:, 2].min())}."
    )


def _validate_sampler_bounds_cfg(sampler_cfg: Any) -> None:
    """Eagerly validate configured sampler bounds when ``low`` and ``high`` are declared."""
    low = getattr(sampler_cfg, "low", None)
    high = getattr(sampler_cfg, "high", None)
    if low is None or high is None:
        return
    assert len(low) == TACTILE_RESPONSE_DIM and len(high) == TACTILE_RESPONSE_DIM, (
        f"TactileResponseVariation sampler bounds must have length {TACTILE_RESPONSE_DIM}; "
        f"got len(low)={len(low)}, len(high)={len(high)}."
    )
    for idx, (lo, hi) in enumerate(zip(low, high)):
        assert math.isfinite(lo) and math.isfinite(hi), (
            f"TactileResponseVariation bound[{idx}] must be finite; got [{lo}, {hi}]."
        )
        assert lo <= hi, f"TactileResponseVariation bound[{idx}] has low > high: [{lo}, {hi}]."
    assert low[0] >= 0.0, f"TactileResponseVariation gain_scale low must be >= 0; got {low[0]}."
    assert 0.0 <= low[1] and high[1] <= 1.0, (
        f"TactileResponseVariation dropout_prob bounds must lie in [0, 1]; got [{low[1]}, {high[1]}]."
    )
    assert low[2] >= 0.0, f"TactileResponseVariation noise_std low must be >= 0; got {low[2]}."


def _get_obs_group_and_term(
    observations_cfg: Any,
    group_name: str,
    term_name: str,
) -> tuple[ObservationGroupCfg, ObservationTermCfg]:
    """Resolve ``(group_cfg, term_cfg)`` from an observations configclass or mapping."""
    if isinstance(observations_cfg, dict):
        assert group_name in observations_cfg, f"Observation group '{group_name}' not found in observations_cfg."
        group_cfg = observations_cfg[group_name]
    else:
        assert hasattr(observations_cfg, group_name), (
            f"Observation group '{group_name}' not found on {type(observations_cfg).__name__}."
        )
        group_cfg = getattr(observations_cfg, group_name)
    assert isinstance(group_cfg, ObservationGroupCfg), (
        f"Observation group '{group_name}' must be an ObservationGroupCfg; got {type(group_cfg).__name__}."
    )

    if isinstance(group_cfg, dict):
        assert term_name in group_cfg, f"Observation term '{term_name}' not found in group '{group_name}'."
        term_cfg = group_cfg[term_name]
    else:
        assert hasattr(group_cfg, term_name), (
            f"Observation term '{term_name}' not found in group '{group_name}' ({type(group_cfg).__name__})."
        )
        term_cfg = getattr(group_cfg, term_name)
    assert isinstance(term_cfg, ObservationTermCfg), (
        f"Observation term '{group_name}.{term_name}' must be an ObservationTermCfg; "
        f"got {type(term_cfg).__name__}."
    )
    return group_cfg, term_cfg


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


class TactileResponseNoiseModel(NoiseModel):
    """Isaac Lab ``NoiseModel`` holding per-environment tactile response parameters.

    Owned directly by an ``ObservationTermCfg.noise`` instance so each observation term
    has an isolated parameter buffer without mutating undeclared attributes on ``env``.
    """

    def __init__(self, noise_model_cfg: TactileResponseNoiseModelCfg, num_envs: int, device: str):
        super().__init__(noise_model_cfg, num_envs, device)
        assert noise_model_cfg.max_value > 0.0, (
            f"TactileResponseNoiseModelCfg.max_value must be positive; got {noise_model_cfg.max_value}."
        )
        self._max_value: float = float(noise_model_cfg.max_value)
        self._params = torch.zeros((num_envs, TACTILE_RESPONSE_DIM), device=self._device, dtype=torch.float32)
        self._params[:, 0] = 1.0
        self._generator: torch.Generator | None = None
        if noise_model_cfg.seed is not None:
            self._generator = torch.Generator(device=self._device).manual_seed(int(noise_model_cfg.seed))

    @property
    def params(self) -> torch.Tensor:
        """Current per-environment parameter tensor of shape ``(num_envs, 4)``."""
        return self._params

    def set_params(self, env_ids: torch.Tensor, samples: torch.Tensor) -> None:
        """Update per-environment tactile response parameters for ``env_ids``."""
        idx = torch.as_tensor(env_ids, device=self._device, dtype=torch.long).reshape(-1)
        if idx.numel() == 0:
            return
        values = samples.to(device=self._device, dtype=self._params.dtype)
        assert values.shape == (len(idx), TACTILE_RESPONSE_DIM), (
            f"Expected tactile response samples of shape ({len(idx)}, {TACTILE_RESPONSE_DIM}); "
            f"got {tuple(values.shape)}."
        )
        _validate_tactile_param_tensor(values, context="TactileResponseNoiseModel")
        self._params[idx] = values

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        """Apply the stored per-environment response parameters to ``data`` out-of-place."""
        return apply_tactile_response(
            data,
            self._params,
            max_value=self._max_value,
            generator=self._generator,
        )


@configclass
class TactileResponseNoiseModelCfg(NoiseModelCfg):
    """Configuration for :class:`TactileResponseNoiseModel`."""

    class_type: type[NoiseModel] = TactileResponseNoiseModel
    """NoiseModel subclass instantiated by Isaac Lab's ``ObservationManager``."""

    noise_cfg: NoiseCfg = field(default_factory=NoiseCfg)
    """Base noise config required by :class:`NoiseModelCfg`."""

    max_value: float = 255.0
    """Upper clamp bound applied to perturbed tactile readings."""

    seed: int | None = None
    """Optional seed for deterministic per-step noise and taxel dropout draws."""


@configclass
class TactileResponseVariationCfg(VariationBaseCfg):
    """Configuration for :class:`TactileResponseVariation`."""

    sampler_cfg: UniformSamplerCfg = field(
        default_factory=lambda: UniformSamplerCfg(
            low=[0.7, 0.0, 0.0, -4.0],
            high=[1.3, 0.15, 3.0, 4.0],
        )
    )
    """Uniform distribution over (gain_scale, dropout_prob, noise_std, baseline_offset)."""

    max_value: float = 255.0
    """Upper clamp bound applied by the attached :class:`TactileResponseNoiseModel`."""


class TactileResponseVariation(RunTimeVariationBase):
    """Vary per-environment tactile sensor response parameters on an observation term at reset.

    At build time, attaches a dedicated :class:`TactileResponseNoiseModelCfg` to the target
    ``ObservationTermCfg.noise`` and enables corruption on its ``ObservationGroupCfg``.
    At each reset, samples ``(gain_scale, dropout_prob, noise_std, baseline_offset)`` per
    resetting environment and updates that noise model directly.

    Args:
        observations_cfg: Observations configclass (or mapping) owning the target group.
        group_name: Name of the ``ObservationGroupCfg`` on ``observations_cfg``.
        term_name: Name of the ``ObservationTermCfg`` inside ``group_name``.
        cfg: Tunable parameters. Override the parameter bounds via ``cfg.sampler_cfg``.
        name: Identifier under which this variation is registered on the asset.
            Defaults to ``"tactile_response_{group_name}_{term_name}"``.
    """

    cfg: TactileResponseVariationCfg

    def __init__(
        self,
        observations_cfg: Any,
        group_name: str,
        term_name: str,
        cfg: TactileResponseVariationCfg | None = None,
        name: str | None = None,
    ):
        self._observations_cfg = observations_cfg
        self.group_name = group_name
        self.term_name = term_name
        resolved_cfg = cfg if cfg is not None else TactileResponseVariationCfg()
        resolved_name = name if name is not None else f"tactile_response_{group_name}_{term_name}"
        super().__init__(cfg=resolved_cfg, name=resolved_name)

    def apply_cfg(self, cfg: VariationBaseCfg) -> None:
        """Apply ``cfg`` and eagerly validate sampler shape, bounds, and clamp limit."""
        assert isinstance(cfg, TactileResponseVariationCfg), (
            f"TactileResponseVariation expects TactileResponseVariationCfg; got {type(cfg).__name__}."
        )
        assert cfg.max_value > 0.0, f"TactileResponseVariation max_value must be positive; got {cfg.max_value}."
        _validate_sampler_bounds_cfg(cfg.sampler_cfg)
        super().apply_cfg(cfg)
        assert tuple(self._sampler.shape_per_sample) == (TACTILE_RESPONSE_DIM,), (
            f"TactileResponseVariation expects sampler shape_per_sample ({TACTILE_RESPONSE_DIM},); "
            f"got {tuple(self._sampler.shape_per_sample)}."
        )

    def validate_replay_samples(self, samples: list[Any]) -> None:
        """Validate recorded replay samples for both sampler schema and physical parameter bounds."""
        super().validate_replay_samples(samples)
        if samples:
            tensor = torch.as_tensor(samples, dtype=torch.float32)
            _validate_tactile_param_tensor(tensor, context=f"TactileResponseVariation('{self.name}') replay")

    def _prepare_at_build_time(self) -> None:
        """Attach a dedicated ``TactileResponseNoiseModelCfg`` to the target observation term."""
        group_cfg, term_cfg = _get_obs_group_and_term(self._observations_cfg, self.group_name, self.term_name)
        assert term_cfg.noise is None, (
            f"Observation term '{self.group_name}.{self.term_name}' already has a noise configuration "
            f"({type(term_cfg.noise).__name__}); cannot attach duplicate TactileResponseVariation '{self.name}'."
        )
        group_cfg.enable_corruption = True
        term_cfg.noise = TactileResponseNoiseModelCfg(max_value=self.cfg.max_value)

    def build_event_cfg(self) -> tuple[str, EventTermCfg]:
        """Build the reset event term that updates the target observation term's noise model."""
        assert self._sampler is not None, (
            f"TactileResponseVariation '{self.name}' is enabled but no sampler is set; "
            "call apply_cfg with a cfg that sets sampler_cfg before building the env."
        )
        event_name = f"{self.group_name}_{self.term_name}_{self.name}_variation"
        event_cfg = EventTermCfg(
            func=ApplyTactileResponseFromSampler,
            mode="reset",
            params={
                "sampler": self._sampler,
                "group_name": self.group_name,
                "term_name": self.term_name,
            },
        )
        return event_name, event_cfg


class ApplyTactileResponseFromSampler(ManagerTermBase):
    """Event term: sample tactile response parameters and write them into the term's ``NoiseModel``."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        sampler: ContinuousSampler = cfg.params["sampler"]
        assert tuple(sampler.shape_per_sample) == (TACTILE_RESPONSE_DIM,), (
            f"ApplyTactileResponseFromSampler expects shape_per_sample ({TACTILE_RESPONSE_DIM},); "
            f"got {tuple(sampler.shape_per_sample)}."
        )
        self._group_name: str = str(cfg.params["group_name"])
        self._term_name: str = str(cfg.params["term_name"])
        self._noise_model: TactileResponseNoiseModel | None = None

    def _resolve_noise_model(self, env: ManagerBasedEnv) -> TactileResponseNoiseModel:
        """Resolve the instantiated ``TactileResponseNoiseModel`` from ``env.observation_manager``."""
        if self._noise_model is None:
            _, term_cfg = _get_obs_group_and_term(env.observation_manager.cfg, self._group_name, self._term_name)
            noise_model = term_cfg.noise.func if isinstance(term_cfg.noise, NoiseModelCfg) else None
            assert isinstance(noise_model, TactileResponseNoiseModel), (
                f"Observation term '{self._group_name}.{self._term_name}' does not have an instantiated "
                f"TactileResponseNoiseModel (got {type(noise_model).__name__}). Ensure "
                "configure_at_build_time() ran and group enable_corruption is True."
            )
            self._noise_model = noise_model
        return self._noise_model

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        sampler: ContinuousSampler,
        group_name: str,  # noqa: ARG002
        term_name: str,  # noqa: ARG002
    ) -> None:
        noise_model = self._resolve_noise_model(env)
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        else:
            env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long).reshape(-1)
        if env_ids.numel() == 0:
            return

        samples = sampler.sample(num_samples=len(env_ids), env_ids=env_ids)
        noise_model.set_params(env_ids, samples)
