# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Per-env object mass variation.

Samples an absolute mass for a rigid object at reset and applies it through the
same mass/inertia setters used by Isaac Lab's rigid-body mass randomizer.
"""

from __future__ import annotations

import torch
from dataclasses import field
from typing import TYPE_CHECKING, Any

import warp as wp
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import State, Term, TermContext

from isaaclab_arena.variations.continuous_sampler import ContinuousSampler
from isaaclab_arena.variations.mdp2_variation import (
    MDP2Variation,
    fill_replay_table,
    recorded_quantities,
    replay_params,
    replay_row_quantity,
    replay_rows,
    replay_state,
    start_episodes,
)
from isaaclab_arena.variations.uniform_sampler import UniformSampler, UniformSamplerCfg
from isaaclab_arena.variations.variation_base import RunTimeVariationBase, VariationBaseCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

# Smallest physically meaningful mass [kg]. Sampled masses below this would inject invalid
# (near-zero / NaN-prone) values into the physics engine, so they are rejected rather than clamped.
_MIN_PHYSICAL_MASS_KG = 1e-6


@configclass
class ObjectMassVariationCfg(VariationBaseCfg):
    """Configuration for ObjectMassVariation."""

    sampler_cfg: UniformSamplerCfg = field(default_factory=lambda: UniformSamplerCfg(low=[0.05], high=[2.0]))
    """Uniform distribution over absolute object mass [kg]."""

    recompute_inertia: bool = True
    """Whether to scale inertia tensors by the sampled-mass/default-mass ratio."""


class ObjectMassVariation(RunTimeVariationBase):
    """Vary a rigid object's absolute mass at reset.

    Each reset samples one scalar mass per resetting environment. The event
    applies the sample directly, so the recorded variation value is the
    simulated mass.

    Args:
        asset_name: Scene-entity name of the target rigid object.
        cfg: Tunable parameters. Override the mass distribution via
            ``cfg.sampler_cfg``.
        name: Identifier under which this variation is registered on the asset.
    """

    cfg: ObjectMassVariationCfg

    def __init__(
        self,
        asset_name: str,
        cfg: ObjectMassVariationCfg | None = None,
        name: str = "mass",
    ):
        super().__init__(cfg=cfg if cfg is not None else ObjectMassVariationCfg(), name=name)
        self.asset_name = asset_name

    def build_event_cfg(self) -> tuple[str, EventTermCfg]:
        assert self._sampler is not None, (
            f"ObjectMassVariation on '{self.asset_name}' is enabled but no sampler is set; "
            "call apply_cfg with a cfg that sets sampler_cfg before building the env."
        )
        event_name = f"{self.asset_name}_mass_variation"
        event_cfg = EventTermCfg(
            func=ApplyObjectMassFromSampler,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(self.asset_name),
                "sampler": self._sampler,
                "recompute_inertia": self.cfg.recompute_inertia,
            },
        )
        return event_name, event_cfg

    def get_mdp2_variation(self, seed: int, replay_samples: list[Any] | None = None) -> MDP2Variation:
        sampler = self.sampler
        assert isinstance(sampler, ContinuousSampler) and tuple(sampler.shape_per_sample) == (1,), (
            f"ObjectMassVariation on '{self.asset_name}' draws one mass per episode; got {type(sampler).__name__}"
            " with another shape."
        )
        # The event cannot check the masses that it draws, as ApplyObjectMassFromSampler does, inside a CUDA graph.
        assert not isinstance(sampler, UniformSampler) or float(sampler.low.min()) >= _MIN_PHYSICAL_MASS_KG, (
            f"ObjectMassVariation on '{self.asset_name}' would draw masses below the minimum physical mass"
            f" ({_MIN_PHYSICAL_MASS_KG} kg); constrain sampler_cfg.low."
        )
        replay_values = None
        if replay_samples is not None:
            sampler.validate_samples(replay_samples)
            replay_values = [sample[0] for sample in replay_samples]
        event = f"{self.asset_name}_mass_variation"
        set_mass = Term(
            torch=_set_object_mass_in_mdp2,
            init=_init_object_mass_in_mdp2,
            state={
                "value": State(persistent=True),
                **replay_state(),
                "mass": State(("worlds", "body_ids"), persistent=True),
                "inertia": State(("worlds", "body_ids", 9), persistent=True),
            },
        )
        entity = mdp2.Entity(self.asset_name)
        event_cfg = mdp2.Event(
            set_mass,
            inputs={"body_ids": entity.bodies(".*")},
            # The event writes the masses through the asset's methods.
            outputs={"asset": entity},
            params={
                "sampler": sampler,
                "seed": seed,
                "recompute_inertia": self.cfg.recompute_inertia,
                **replay_params(replay_values),
            },
        )
        replay = replay_values is not None
        # Samples are one-element lists, as the sampler's are.
        return MDP2Variation(
            event_name=event,
            event=event_cfg,
            quantities=recorded_quantities(event, {event: "value"}, replay),
            value_columns=(event,),
            to_sample=lambda mass: [mass],
            replay_row=replay_row_quantity(event) if replay else None,
        )


def _set_object_mass_in_mdp2(
    mask: torch.Tensor,
    asset: Any,
    value: torch.Tensor,
    started: torch.Tensor,
    table: torch.Tensor,
    row: torch.Tensor,
    taken: torch.Tensor,
    mass: torch.Tensor,
    inertia: torch.Tensor,
    *,
    sampler: ContinuousSampler,
    seed: int,
    values: tuple[float, ...],
    recompute_inertia: bool,
) -> None:
    """MDP2 reset event: set the mass [kg] of every body of ``asset``, which ``sampler`` draws per episode, or the next
    of the recorded ``values``, and keep it as the state ``value``; with ``recompute_inertia``, scale the inertias with
    it."""
    if values:
        drawn = table[replay_rows(mask, table.shape[0], row, taken)]
    else:
        drawn = sampler.sample_for_episodes(start_episodes(mask, started), seed)[:, 0]
    value.copy_(torch.where(mask, drawn, value))
    # The mask setters take every world and body, and write the masked worlds without reading the mask on the host, so
    # that a graph can capture them. They also tell the solver that the masses changed, which every replay repeats.
    env_mask = wp.from_torch(mask)
    masses = value[:, None].expand_as(mass).contiguous()
    asset.set_masses_mask(masses=masses, env_mask=env_mask)
    if recompute_inertia:
        # Uniform density: the inertia scales with the mass, from the inertia at startup.
        asset.set_inertias_mask(inertias=inertia * (masses / mass)[..., None], env_mask=env_mask)


def _init_object_mass_in_mdp2(ctx: TermContext, values: tuple[float, ...] = (), **_) -> None:
    """Fill the table of recorded masses, and keep the startup masses and inertias of the asset's bodies."""
    fill_replay_table(ctx, values)
    asset = ctx.entity("body_ids")
    ctx.state["mass"].copy_(asset.data.body_mass.torch)
    ctx.state["inertia"].copy_(asset.data.body_inertia.torch)


class ApplyObjectMassFromSampler(ManagerTermBase):
    """Event term: set a rigid object's absolute mass from sampler draws.

    The sampler must produce one scalar per environment. Defaults are snapshotted
    on the first call so repeated resets always apply the new mass relative to
    the original inertia tensor, not the previous reset's randomized tensor.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        self.asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        sampler: ContinuousSampler = cfg.params["sampler"]

        self.asset = env.scene[self.asset_cfg.name]
        assert hasattr(self.asset, "set_masses_index") and hasattr(self.asset, "set_inertias_index"), (
            "ApplyObjectMassFromSampler expects a rigid object-like asset with mass/inertia setters at "
            f"scene['{self.asset_cfg.name}']; got {type(self.asset).__name__}."
        )
        assert tuple(sampler.shape_per_sample) == (1,), (
            "ApplyObjectMassFromSampler expects a sampler with shape_per_sample (1,) over absolute mass; "
            f"got {tuple(sampler.shape_per_sample)}."
        )
        selected_bodies_count = self._selected_body_count()
        assert selected_bodies_count == 1, (
            "ApplyObjectMassFromSampler currently supports exactly one selected body; "
            f"'{self.asset_cfg.name}' selected {selected_bodies_count} bodies."
        )

        self._default_mass: torch.Tensor | None = None
        self._default_inertia: torch.Tensor | None = None

    def _selected_body_count(self) -> int:
        """Return how many body IDs this term will update."""
        body_ids = self.asset_cfg.body_ids
        if body_ids == slice(None):
            return self.asset.num_bodies
        if isinstance(body_ids, int):
            return 1
        return len(body_ids)

    def _body_ids_tensor(self) -> torch.Tensor:
        """Return the selected body IDs as an index tensor."""
        body_ids = self.asset_cfg.body_ids
        if body_ids == slice(None):
            return torch.arange(self.asset.num_bodies, dtype=torch.int32, device=self.asset.device)
        if isinstance(body_ids, int):
            body_ids = [body_ids]
        return torch.tensor(body_ids, dtype=torch.int32, device=self.asset.device)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | None,
        asset_cfg: SceneEntityCfg,  # noqa: ARG002
        sampler: ContinuousSampler,
        recompute_inertia: bool,
    ):
        if self._default_mass is None:
            self._default_mass = wp.to_torch(self.asset.data.body_mass).clone()
        if self._default_inertia is None:
            self._default_inertia = wp.to_torch(self.asset.data.body_inertia).clone()

        assert self._default_mass is not None
        assert self._default_inertia is not None

        if env_ids is None:
            env_ids = torch.arange(env.scene.num_envs, device=self.asset.device, dtype=torch.int32)
        else:
            env_ids = torch.as_tensor(env_ids, device=self.asset.device, dtype=torch.int32).reshape(-1)
        body_ids = self._body_ids_tensor()

        # TODO(tstuyck, 2026-07-17): The sampler draws on CPU, so this moves the samples to the sim
        # device every reset. Make ContinuousSampler device-aware (draw directly on device) to drop
        # this transfer here and in the other variations that copy sampler output onto the device.
        sample = sampler.sample(num_samples=len(env_ids), env_ids=env_ids)
        masses_to_apply = sample.to(device=self._default_mass.device, dtype=self._default_mass.dtype)
        if masses_to_apply.numel() > 0:
            assert torch.all(masses_to_apply >= _MIN_PHYSICAL_MASS_KG), (
                f"ObjectMassVariation sampled a mass below the minimum physical mass ({_MIN_PHYSICAL_MASS_KG} kg); "
                f"constrain sampler_cfg.low. min sampled mass={float(masses_to_apply.min())}."
            )

        # set_masses_index writes only the (env_ids, body_ids) subset, so pass the sampled masses
        # straight through instead of cloning the full body_mass tensor to slice the same subset back out.
        self.asset.set_masses_index(masses=masses_to_apply, body_ids=body_ids, env_ids=env_ids)

        if recompute_inertia:
            default_masses = self._default_mass[env_ids[:, None], body_ids]
            assert torch.all(default_masses > 0.0), (
                "ObjectMassVariation cannot recompute inertia from non-positive default mass values; "
                f"default masses={default_masses}."
            )
            # Scale each inertia tensor by the same factor the mass changed by (uniform-density
            # assumption: I ∝ m for a fixed shape), always relative to the snapshotted default inertia.
            ratios = masses_to_apply / default_masses
            new_inertias = self._default_inertia[env_ids[:, None], body_ids] * ratios[..., None]
            self.asset.set_inertias_index(inertias=new_inertias, body_ids=body_ids, env_ids=env_ids)
