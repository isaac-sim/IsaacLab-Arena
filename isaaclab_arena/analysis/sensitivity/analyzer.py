# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch

from sbi.inference import MNPE, NPE
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform

from isaaclab_arena.analysis.sensitivity.dataset import SensitivityDataset

MAX_SAMPLING_SECONDS = 60.0
"""Longest time, in seconds, that sampling the posterior may take before it stops with an error.

sbi keeps only the draws inside the factor ranges. A posterior that puts almost no density there,
such as one fitted without any episode matching the observation, can otherwise keep sampling without end.
"""


class SensitivityAnalyzer:
    """Fits a neural posterior over all factors, conditioned on all outcomes.

    Picks the sbi estimator from the schema:

    - MNPE when any factor is categorical (it handles mixed continuous + categorical theta, and needs at
      least one continuous factor).
    - NPE when every factor is continuous.

    Following sbi's convention, ``theta`` is the per-episode factor values (the inputs the
    posterior is inferred over) and ``x`` is the per-episode outcomes (the observations a query
    conditions on). It trains on the full (theta, x) and samples the joint posterior at a chosen
    observation. The single observation conditions on *all* outcome columns at once, so a
    query like "which factors produced success?" is answered for every factor jointly.

    Continuous factors are normalized to [0, 1] before fitting and denormalized when
    sampling, so factors on very different scales (e.g. light in thousands, an offset in
    hundredths) train on equal footing. Categorical columns keep their integer codes.
    """

    def __init__(self, dataset: SensitivityDataset):
        self.dataset = dataset
        self.posterior = None
        self.training_episode_indices: torch.Tensor | None = None
        """Indices of the episodes the last fit trained on. sbi holds out the other 10% for validation."""
        continuous_factors = [factor for factor in dataset.factors if factor.type == "continuous"]
        # theta is laid out continuous-first then categorical — built that way by
        # SensitivityDataset and defined by its factor_columns — so the leading
        # self._num_continuous columns are the continuous factors that _normalize/_denormalize slice.
        self._num_continuous = len(continuous_factors)
        assert self._num_continuous > 0, (
            f"Every factor is categorical ({', '.join(factor.name for factor in dataset.factors)}), but sbi's"
            " mixed estimator (MNPE) needs at least one continuous factor. Analyze them together with a"
            " continuous factor, or compare the success rate of each choice directly."
        )
        for factor in continuous_factors:
            assert factor.range is not None, (
                f"Continuous factor {factor.name!r} has no range to normalize against. Set a range on"
                " the FactorSpec, or build the dataset via dataset_from_episode_results() so the range is"
                " inferred from the data before constructing the analyzer."
            )
        self._continuous_low = torch.tensor([factor.range[0] for factor in continuous_factors])
        self._continuous_high = torch.tensor([factor.range[1] for factor in continuous_factors])

    def _select_inference_class(self):
        """Choose the sbi inference class for this schema.

        Returns MNPE when any factor is categorical (its mixed density estimator handles
        continuous + categorical theta together), and NPE when every factor is continuous.
        """
        return MNPE if self.dataset.has_categorical_factors else NPE

    def _normalized_prior(self):
        """Uniform prior matching the normalized theta: continuous dims [0, 1], categoricals [0, k-1]."""
        low_bounds = [0.0] * self._num_continuous
        high_bounds = [1.0] * self._num_continuous
        for factor in self.dataset.factors:
            if factor.type == "categorical":
                low_bounds.append(0.0)
                high_bounds.append(float(len(factor.choices) - 1))
        return BoxUniform(low=torch.tensor(low_bounds), high=torch.tensor(high_bounds))

    def _normalize(self, theta: torch.Tensor) -> torch.Tensor:
        """Scale the continuous (leading) theta columns to [0, 1]; leave categoricals untouched."""
        normalized = theta.clone()
        span = (self._continuous_high - self._continuous_low).clamp_min(1e-12)
        normalized[:, : self._num_continuous] = (theta[:, : self._num_continuous] - self._continuous_low) / span
        return normalized

    def _denormalize(self, theta: torch.Tensor) -> torch.Tensor:
        """Inverse of _normalize: map the continuous columns back to their original ranges."""
        denormalized = theta.clone()
        span = self._continuous_high - self._continuous_low
        denormalized[:, : self._num_continuous] = theta[:, : self._num_continuous] * span + self._continuous_low
        return denormalized

    def fit(self, training_batch_size: int = 50):
        """Train the estimator on the full (theta, x); store and return the fitted posterior."""
        print(
            f"[INFO] SensitivityAnalyzer: fitting {self._select_inference_class().__name__} on"
            f" {self.dataset.num_episodes} episodes"
            f" (theta dim={self.dataset.theta.shape[1]}, x dim={self.dataset.x.shape[1]})."
        )
        inference_class = self._select_inference_class()
        if inference_class is NPE:
            # A neural spline flow, as MNPE uses for its continuous factors. sbi's default flow for NPE (MAF)
            # drew a hump in the middle of the range for a factor that does not affect success.
            inference = NPE(prior=self._normalized_prior(), density_estimator="nsf")
        else:
            # Without these counts, sbi treats every whole-number column as categorical, so a continuous factor
            # that took two values (0 and 1 after normalizing) made the fit fail.
            categorical_codes = self.dataset.theta[:, self._num_continuous :]
            num_categories = torch.tensor([column.unique().numel() for column in categorical_codes.T])
            inference = MNPE(
                prior=self._normalized_prior(),
                density_estimator=posterior_nn("mnpe", num_categories_per_variable=num_categories),
            )
        inference.append_simulations(self._normalize(self.dataset.theta), self.dataset.x)
        density_estimator = inference.train(training_batch_size=training_batch_size)
        self.training_episode_indices = inference.train_indices
        self.posterior = inference.build_posterior(density_estimator)
        return self.posterior

    def sample_posterior(self, observation: torch.Tensor | None = None, num_samples: int = 5000) -> torch.Tensor:
        """Sample the joint posterior over all factors at observation.

        Defaults to the dataset's default observation (condition on success). Returns a
        (num_samples, num_factors) tensor laid out like theta — continuous columns first
        (in original, denormalized units), then integer-coded categorical columns.
        """
        assert self.posterior is not None, "Call fit() before sampling the posterior"
        if observation is None:
            observation = self.dataset.default_observation()
        with torch.no_grad():
            normalized_samples = self.posterior.sample(
                (num_samples,), x=observation, max_sampling_time=MAX_SAMPLING_SECONDS
            )
        return self._denormalize(normalized_samples)
