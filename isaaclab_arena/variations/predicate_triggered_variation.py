# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Run-time variations applied mid-episode, the first control step a predicate holds.

A reset-time variation changes the scene before the policy acts. A predicate-triggered variation
waits for a condition during the rollout, for example the gripper touching an object, and changes
the scene at that moment, for example by jerking the object out of the grasp.

Each episode draws its value at reset, like any reset-time variation, and keeps it until the
trigger fires. Drawing at reset gives every episode exactly one recorded value whether or not the
trigger fires, so variation recording, replay and per-variation seeding treat these variations
like any other run-time variation.
"""

from __future__ import annotations

import torch
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from isaaclab.managers import EventTermCfg, ManagerTermBase, TerminationTermCfg

from isaaclab_arena.progress_tracking.progress_tracker import _create_predicate_from_config
from isaaclab_arena.recording.arena_recorder_manager import env_ids_to_tensor
from isaaclab_arena.tasks.predicates.temporal import TrueForConsecutiveStepsCfg, _TrueForConsecutiveSteps
from isaaclab_arena.variations.variation_base import RunTimeVariationBase, VariationBaseCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from isaaclab_arena.variations.sampler_base import SamplerBase

PREDICATE_TRIGGERED_EVENT_MODE = "predicate_triggered"
"""Event mode the Arena env applies after every control step to the environments continuing their episode."""

TriggerPredicate = Callable | TerminationTermCfg | TrueForConsecutiveStepsCfg
"""Predicate types accepted as a trigger, the same as task progress predicates."""

SampleApplier = Callable[["ManagerBasedEnv", torch.Tensor, list[Any]], None]
"""Callable ``apply_sample(env, env_ids, samples)`` that realises one drawn sample per env in ``env_ids``."""


class PredicateTriggeredVariationBase(RunTimeVariationBase):
    """Run-time variation drawn at reset and applied the first control step ``trigger_predicate`` holds.

    The trigger fires at most once per episode. It is checked after each control step, so its change
    takes effect from the next physics step and the policy first observes it one control step later.
    Subclasses implement ``build_event_cfg`` by passing their sample applier to
    ``_build_triggered_event_cfg``.

    Args:
        cfg: Tunable parameters, including the sampler that draws each episode's value.
        name: Identifier under which this variation is registered on its asset.
        trigger_predicate: Per-env Boolean condition, given as for task progress: a callable
            ``predicate(env)``, a ``TerminationTermCfg``, or a ``TrueForConsecutiveStepsCfg`` to require
            the condition to hold for several consecutive control steps.
    """

    def __init__(self, cfg: VariationBaseCfg, name: str, trigger_predicate: TriggerPredicate):
        assert isinstance(trigger_predicate, (TerminationTermCfg, TrueForConsecutiveStepsCfg)) or (
            callable(trigger_predicate) and not isinstance(trigger_predicate, type)
        ), "trigger_predicate must be a configured callable, TerminationTermCfg, or TrueForConsecutiveStepsCfg."
        super().__init__(cfg=cfg, name=name)
        self.trigger_predicate = trigger_predicate

    def _build_triggered_event_cfg(self, apply_sample: SampleApplier) -> EventTermCfg:
        """Return the event term that draws this variation's samples at reset and applies them on trigger.

        Args:
            apply_sample: Called with the triggering env ids and their episode samples, in the same order.
        """
        return EventTermCfg(
            func=ApplySampleWhenPredicateHolds,
            mode=PREDICATE_TRIGGERED_EVENT_MODE,
            params={
                "trigger_predicate": self.trigger_predicate,
                "sampler": self._sampler,
                "apply_sample": apply_sample,
            },
        )


class ApplySampleWhenPredicateHolds(ManagerTermBase):
    """Event term: draw one sample per starting episode, then apply it the first step the trigger holds.

    ``reset(env_ids)`` draws the samples for the episodes starting in ``env_ids``. Calling the term with
    the env ids that continue their episode evaluates the trigger and applies the pending sample of each
    env where it holds. The sampler must draw with ``sample(num_samples, env_ids)``, as continuous and
    Bernoulli samplers do.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        trigger_predicate: TriggerPredicate = cfg.params["trigger_predicate"]
        self._sampler: SamplerBase = cfg.params["sampler"]
        self._consecutive_steps: _TrueForConsecutiveSteps | None = None
        if isinstance(trigger_predicate, TrueForConsecutiveStepsCfg):
            self._predicate = _create_predicate_from_config(trigger_predicate.predicate, env)
            self._consecutive_steps = _TrueForConsecutiveSteps(
                predicate=self._predicate,
                required_steps=trigger_predicate.required_steps,
                num_envs=self.num_envs,
                device=self.device,
            )
        else:
            self._predicate = _create_predicate_from_config(trigger_predicate, env)
        self._episode_samples: list[Any] = [None] * self.num_envs
        self._is_pending = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | slice | None = None) -> None:
        """Draw the samples for the episodes starting in ``env_ids`` and re-arm their triggers."""
        env_ids = env_ids_to_tensor(env_ids, self.num_envs, self.device)
        if len(env_ids) == 0:
            return
        samples = self._sampler.sample(num_samples=len(env_ids), env_ids=env_ids)
        for row, env_id in enumerate(env_ids.tolist()):
            self._episode_samples[env_id] = samples[row]
        self._is_pending[env_ids] = True
        if self._consecutive_steps is not None:
            self._consecutive_steps.reset(env_ids)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor,
        trigger_predicate: TriggerPredicate,  # noqa: ARG002
        sampler: SamplerBase,  # noqa: ARG002
        apply_sample: SampleApplier,
    ) -> None:
        is_candidate = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        is_candidate[env_ids] = True
        is_candidate &= self._is_pending
        # Fired triggers need no evaluation, and a consecutive-step streak only matters while pending.
        if not bool(is_candidate.any()):
            return
        holds = self._predicate(env)
        if self._consecutive_steps is not None:
            holds = self._consecutive_steps.update(holds, is_candidate)
        triggered_env_ids = (is_candidate & holds).nonzero(as_tuple=False).flatten()
        if len(triggered_env_ids) == 0:
            return
        self._is_pending[triggered_env_ids] = False
        samples = [self._episode_samples[env_id] for env_id in triggered_env_ids.tolist()]
        apply_sample(env, triggered_env_ids, samples)
