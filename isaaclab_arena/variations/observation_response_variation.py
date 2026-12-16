# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Per-env observation response variation backed by an Isaac Lab ``NoiseModel``.

Samples per-environment sensor response parameters at reset — multiplicative gain,
element dropout probability, additive Gaussian noise standard deviation, and
baseline offset — and applies them directly inside an ``ObservationTermCfg.noise``
:class:`ObservationResponseNoiseModel` managed by Isaac Lab's :class:`ObservationManager`.
Works for any floating-point observation term (for example tactile taxel arrays,
contact force-torque vectors, depth maps, or proprioception); configure output
clamping via ``ObservationTermCfg.clip`` when needed.
"""

from __future__ import annotations

import math
import torch
from dataclasses import field
from typing import TYPE_CHECKING, Any

from isaaclab.managers import EventTermCfg, ManagerTermBase, ObservationGroupCfg, ObservationTermCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import NoiseCfg, NoiseModel, NoiseModelCfg

from isaaclab_arena.utils.random import derive_seed
from isaaclab_arena.variations.continuous_sampler import ContinuousSampler
from isaaclab_arena.variations.uniform_sampler import UniformSamplerCfg
from isaaclab_arena.variations.variation_base import RunTimeVariationBase, VariationBaseCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

OBSERVATION_RESPONSE_DIM = 4
"""Number of per-environment response parameters: (gain_scale, dropout_prob, noise_std, baseline_offset)."""


def _validate_response_param_tensor(samples: torch.Tensor, *, context: str) -> None:
    """Validate a ``(N, 4)`` observation response parameter tensor."""
    assert samples.ndim == 2 and samples.shape[1] == OBSERVATION_RESPONSE_DIM, (
        f"{context} expected shape (N, {OBSERVATION_RESPONSE_DIM}); got {tuple(samples.shape)}."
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
    assert len(low) == OBSERVATION_RESPONSE_DIM and len(high) == OBSERVATION_RESPONSE_DIM, (
        f"ObservationResponseVariation sampler bounds must have length {OBSERVATION_RESPONSE_DIM}; "
        f"got len(low)={len(low)}, len(high)={len(high)}."
    )
    for idx, (lo, hi) in enumerate(zip(low, high)):
        assert math.isfinite(lo) and math.isfinite(hi), (
            f"ObservationResponseVariation bound[{idx}] must be finite; got [{lo}, {hi}]."
        )
        assert lo <= hi, f"ObservationResponseVariation bound[{idx}] has low > high: [{lo}, {hi}]."
    assert low[0] >= 0.0, f"ObservationResponseVariation gain_scale low must be >= 0; got {low[0]}."
    assert 0.0 <= low[1] and high[1] <= 1.0, (
        f"ObservationResponseVariation dropout_prob bounds must lie in [0, 1]; got [{low[1]}, {high[1]}]."
    )
    assert low[2] >= 0.0, f"ObservationResponseVariation noise_std low must be >= 0; got {low[2]}."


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

    assert hasattr(group_cfg, term_name), (
        f"Observation term '{term_name}' not found in group '{group_name}' ({type(group_cfg).__name__})."
    )
    term_cfg = getattr(group_cfg, term_name)
    assert isinstance(term_cfg, ObservationTermCfg), (
        f"Observation term '{group_name}.{term_name}' must be an ObservationTermCfg; "
        f"got {type(term_cfg).__name__}."
    )
    return group_cfg, term_cfg


def apply_observation_response(
    raw_obs: torch.Tensor,
    params: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply per-environment response parameters to a batch of observation tensors.

    Computes ``(raw_obs * gain_scale + baseline_offset + N(0, noise_std^2))`` out-of-place
    and zeros individual elements independently with probability ``dropout_prob``. No range
    clamp is applied here; set ``ObservationTermCfg.clip`` (for example ``(0.0, 255.0)`` on
    8-bit tactile arrays) when output clamping is desired.

    Args:
        raw_obs: Raw observation tensor of shape ``(num_envs, ...)``.
        params: Per-environment response parameters of shape ``(num_envs, 4)`` ordered as
            ``(gain_scale, dropout_prob, noise_std, baseline_offset)``.
        generator: Optional PyTorch random generator for deterministic dropout and noise draws.

    Returns:
        Perturbed observation tensor with the same shape as ``raw_obs`` (preserving floating
        dtypes and promoting non-floating inputs to ``torch.float32``).
    """
    assert raw_obs.ndim >= 2, f"raw_obs must have batch dimension plus feature dims; got {raw_obs.shape}."
    assert params.shape == (raw_obs.shape[0], OBSERVATION_RESPONSE_DIM), (
        f"params must have shape ({raw_obs.shape[0]}, {OBSERVATION_RESPONSE_DIM}); got {tuple(params.shape)}."
    )

    out_dtype = raw_obs.dtype if raw_obs.is_floating_point() else torch.float32
    x = raw_obs.to(dtype=out_dtype)
    p = params.to(device=x.device, dtype=out_dtype)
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
    return torch.where(keep_draw >= dropout_prob, perturbed, torch.zeros_like(perturbed))


class ObservationResponseNoiseModel(NoiseModel):
    """Isaac Lab ``NoiseModel`` holding per-environment observation response parameters.

    Owned directly by an ``ObservationTermCfg.noise`` instance so each observation term
    has an isolated parameter buffer and dedicated random stream without mutating ``env``.
    """

    def __init__(self, noise_model_cfg: ObservationResponseNoiseModelCfg, num_envs: int, device: str):
        super().__init__(noise_model_cfg, num_envs, device)
        self._params = torch.zeros((num_envs, OBSERVATION_RESPONSE_DIM), device=self._device, dtype=torch.float32)
        self._params[:, 0] = 1.0
        self._generator: torch.Generator | None = None
        if noise_model_cfg.seed is not None:
            self._generator = torch.Generator(device=self._device).manual_seed(int(noise_model_cfg.seed))

    @property
    def params(self) -> torch.Tensor:
        """Current per-environment parameter tensor of shape ``(num_envs, 4)``."""
        return self._params

    def set_params(self, env_ids: torch.Tensor, samples: torch.Tensor) -> None:
        """Update per-environment observation response parameters for ``env_ids``."""
        idx = torch.as_tensor(env_ids, device=self._device, dtype=torch.long).reshape(-1)
        if idx.numel() == 0:
            return
        values = samples.to(device=self._device, dtype=self._params.dtype)
        assert values.shape == (len(idx), OBSERVATION_RESPONSE_DIM), (
            f"Expected observation response samples of shape ({len(idx)}, {OBSERVATION_RESPONSE_DIM}); "
            f"got {tuple(values.shape)}."
        )
        _validate_response_param_tensor(values, context="ObservationResponseNoiseModel")
        self._params[idx] = values

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        """Apply the stored per-environment response parameters to ``data`` out-of-place."""
        return apply_observation_response(data, self._params, generator=self._generator)


@configclass
class ObservationResponseNoiseModelCfg(NoiseModelCfg):
    """Configuration for :class:`ObservationResponseNoiseModel`."""

    class_type: type[NoiseModel] = ObservationResponseNoiseModel
    """NoiseModel subclass instantiated by Isaac Lab's ``ObservationManager``."""

    noise_cfg: NoiseCfg | None = None
    """Unused base field; :class:`ObservationResponseNoiseModel` overrides ``__call__`` directly."""

    seed: int | None = None
    """Optional seed for an isolated per-term generator driving noise and element dropout draws."""


@configclass
class ObservationResponseVariationCfg(VariationBaseCfg):
    """Configuration for :class:`ObservationResponseVariation`."""

    sampler_cfg: UniformSamplerCfg = field(
        default_factory=lambda: UniformSamplerCfg(
            low=[0.8, 0.0, 0.0, -0.05],
            high=[1.2, 0.1, 0.05, 0.05],
        )
    )
    """Uniform distribution over (gain_scale, dropout_prob, noise_std, baseline_offset) in term units."""


class ObservationResponseVariation(RunTimeVariationBase):
    """Vary per-environment sensor response parameters on an observation term at reset.

    At build time, attaches a dedicated :class:`ObservationResponseNoiseModelCfg` (seeded from
    this variation's key) to the target ``ObservationTermCfg.noise`` and enables corruption on
    its ``ObservationGroupCfg`` (failing fast if enabling corruption would unintentionally
    activate pre-existing noise on sibling terms). At each reset, samples
    ``(gain_scale, dropout_prob, noise_std, baseline_offset)`` per resetting environment and
    updates that noise model directly.

    Args:
        observations_cfg: Observations configclass (or mapping) owning the target group.
        group_name: Name of the ``ObservationGroupCfg`` on ``observations_cfg``.
        term_name: Name of the ``ObservationTermCfg`` inside ``group_name``.
        cfg: Tunable parameters. Override the parameter bounds via ``cfg.sampler_cfg``.
        name: Identifier under which this variation is registered on the asset.
            Defaults to ``"observation_response_{group_name}_{term_name}"``.
    """

    cfg: ObservationResponseVariationCfg

    def __init__(
        self,
        observations_cfg: Any,
        group_name: str,
        term_name: str,
        cfg: ObservationResponseVariationCfg | None = None,
        name: str | None = None,
    ):
        self._observations_cfg = observations_cfg
        self.group_name = group_name
        self.term_name = term_name
        self._noise_seed: int | None = None
        resolved_cfg = cfg if cfg is not None else ObservationResponseVariationCfg()
        resolved_name = name if name is not None else f"observation_response_{group_name}_{term_name}"
        super().__init__(cfg=resolved_cfg, name=resolved_name)

    def apply_cfg(self, cfg: VariationBaseCfg) -> None:
        """Apply ``cfg`` and eagerly validate sampler shape and bounds."""
        assert isinstance(cfg, ObservationResponseVariationCfg), (
            f"ObservationResponseVariation expects ObservationResponseVariationCfg; got {type(cfg).__name__}."
        )
        _validate_sampler_bounds_cfg(cfg.sampler_cfg)
        super().apply_cfg(cfg)
        assert tuple(self._sampler.shape_per_sample) == (OBSERVATION_RESPONSE_DIM,), (
            f"ObservationResponseVariation expects sampler shape_per_sample ({OBSERVATION_RESPONSE_DIM},); "
            f"got {tuple(self._sampler.shape_per_sample)}."
        )

    def validate_replay_samples(self, samples: list[Any]) -> None:
        """Validate recorded replay samples for both sampler schema and parameter bounds."""
        super().validate_replay_samples(samples)
        if samples:
            tensor = torch.as_tensor(samples, dtype=torch.float32)
            _validate_response_param_tensor(tensor, context=f"ObservationResponseVariation('{self.name}') replay")

    def configure_at_build_time(self, seed: int, variation_key: str, rebuild_index: int = 0) -> None:
        """Derive isolated sampler and noise-model seeds and attach the observation noise model."""
        self._noise_seed = derive_seed(seed, variation_key, rebuild_index, "noise")
        super().configure_at_build_time(seed=seed, variation_key=variation_key, rebuild_index=rebuild_index)

    def _prepare_at_build_time(self) -> None:
        """Attach a seeded ``ObservationResponseNoiseModelCfg`` to the target observation term."""
        group_cfg, term_cfg = _get_obs_group_and_term(self._observations_cfg, self.group_name, self.term_name)
        assert term_cfg.noise is None, (
            f"Observation term '{self.group_name}.{self.term_name}' already has a noise configuration "
            f"({type(term_cfg.noise).__name__}); cannot attach duplicate ObservationResponseVariation '{self.name}'."
        )
        if not group_cfg.enable_corruption:
            noisy_term_names = [
                name
                for name, other_term_cfg in vars(group_cfg).items()
                if isinstance(other_term_cfg, ObservationTermCfg) and other_term_cfg.noise is not None
            ]
            assert not noisy_term_names, (
                f"Enabling corruption on observation group '{self.group_name}' would also turn on noise for "
                f"{noisy_term_names}. Move '{self.term_name}' to its own observation group."
            )
        group_cfg.enable_corruption = True
        term_cfg.noise = ObservationResponseNoiseModelCfg(seed=self._noise_seed)

    def build_event_cfg(self) -> tuple[str, EventTermCfg]:
        """Build the reset event term that updates the target observation term's noise model."""
        assert self._sampler is not None, (
            f"ObservationResponseVariation '{self.name}' is enabled but no sampler is set; "
            "call apply_cfg with a cfg that sets sampler_cfg before building the env."
        )
        event_name = f"{self.group_name}_{self.term_name}_{self.name}_variation"
        event_cfg = EventTermCfg(
            func=ApplyObservationResponseFromSampler,
            mode="reset",
            params={
                "sampler": self._sampler,
                "group_name": self.group_name,
                "term_name": self.term_name,
            },
        )
        return event_name, event_cfg


class ApplyObservationResponseFromSampler(ManagerTermBase):
    """Event term: sample response parameters and write them into the term's ``NoiseModel``."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        sampler: ContinuousSampler = cfg.params["sampler"]
        assert tuple(sampler.shape_per_sample) == (OBSERVATION_RESPONSE_DIM,), (
            f"ApplyObservationResponseFromSampler expects shape_per_sample ({OBSERVATION_RESPONSE_DIM},); "
            f"got {tuple(sampler.shape_per_sample)}."
        )
        self._group_name: str = str(cfg.params["group_name"])
        self._term_name: str = str(cfg.params["term_name"])
        self._noise_model: ObservationResponseNoiseModel | None = None

    def _resolve_noise_model(self, env: ManagerBasedEnv) -> ObservationResponseNoiseModel:
        """Resolve the instantiated ``ObservationResponseNoiseModel`` from ``env.observation_manager``."""
        if self._noise_model is None:
            _, term_cfg = _get_obs_group_and_term(env.observation_manager.cfg, self._group_name, self._term_name)
            noise_model = term_cfg.noise.func if isinstance(term_cfg.noise, NoiseModelCfg) else None
            assert isinstance(noise_model, ObservationResponseNoiseModel), (
                f"Observation term '{self._group_name}.{self._term_name}' does not have an instantiated "
                f"ObservationResponseNoiseModel (got {type(noise_model).__name__}). Ensure "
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
