# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Variation that removes an object from the scene with a given probability.

Typical use is thinning out distractor clutter, so a policy sees a different subset of
non-task objects from episode to episode.

Each resetting environment draws independently, so parallel envs disagree and an object that was
gone last episode can be back this one. Coming back relies on something else restoring the pose:
relation placement, or the object's own pose reset event. MDP2 restores the default root state
when neither supplies it. In manager-based environments an object with neither stays away.

Parking is realized in a reset event rather than a spawn pose because relation placement rewrites
every non-anchor object's pose on reset, and per-object pose events restore their own. Variation
events are composed after both, so the park is what survives.
"""

from __future__ import annotations

import torch
from dataclasses import field
from typing import TYPE_CHECKING

from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils.configclass import configclass
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import State, Term

from isaaclab_arena.terms.events import set_object_pose
from isaaclab_arena.utils.pose import Pose
from isaaclab_arena.variations.bernoulli_sampler import BernoulliSampler, BernoulliSamplerCfg
from isaaclab_arena.variations.mdp2_variation import MDP2Variation, recorded_state
from isaaclab_arena.variations.sampler_base import SamplerBase
from isaaclab_arena.variations.variation_base import RunTimeVariationBase, VariationBaseCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


@configclass
class ObjectDisappearVariationCfg(VariationBaseCfg):
    """Configuration for :class:`ObjectDisappearVariation`."""

    away_position_xyz: tuple[float, float, float] = (1000.0, 0.0, 0.0)
    """Env-local position to park a disappeared object at, far enough out to clear every env's cameras.

    Both extremes of this axis misbehave, so an override wants to stay in the middle. Below the
    ground collider the solver depenetrates the object and launches it back up into the scene; the
    ground is an infinite half-space, so there is no free space under it. Past ~100 km, float32
    coordinates are too coarse for contact resolution and the object jitters and sinks through
    instead of resting.
    """

    sampler_cfg: BernoulliSamplerCfg = field(default_factory=BernoulliSamplerCfg)
    """Probability that the object disappears, drawn per environment on every reset."""


def set_object_poses_with_probability(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg,
    pose: Pose,
    sampler: BernoulliSampler,
) -> None:
    """Reset event that moves the object to ``pose`` in the resetting envs whose draw says so."""
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = torch.as_tensor(env_ids, device=env.device).reshape(-1)
    disappeared = torch.as_tensor(sampler.sample(num_samples=len(env_ids), env_ids=env_ids), device=env.device)
    away_env_ids = env_ids[disappeared]
    if len(away_env_ids) > 0:
        set_object_pose(env, away_env_ids, asset_cfg=asset_cfg, pose=pose)


class ObjectDisappearVariation(RunTimeVariationBase):
    """Remove an object from the scene with a per-env, per-reset probability.

    Args:
        asset_name: Scene-entity name of the target object. Holding the name rather than the object
            keeps the asset's variation list free of a back-reference, which ``cfg.validate()``
            would otherwise follow in circles.
        cfg: Tunable parameters. Defaults to a 50% chance of disappearing.
        name: Identifier under which this variation is registered on the asset.
            Defaults to ``"disappear"``.
    """

    cfg: ObjectDisappearVariationCfg

    def __init__(
        self,
        asset_name: str,
        cfg: ObjectDisappearVariationCfg | None = None,
        name: str = "disappear",
    ):
        super().__init__(cfg=cfg if cfg is not None else ObjectDisappearVariationCfg(), name=name)
        self.asset_name = asset_name

    def build_event_cfg(self) -> tuple[str, EventTermCfg]:
        assert self._sampler is not None, f"ObjectDisappearVariation on '{self.asset_name}': sampler not set."
        return (
            f"{self.asset_name}_{self.name}",
            EventTermCfg(
                func=set_object_poses_with_probability,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg(self.asset_name),
                    # Re-tupled because Hydra overrides arrive as lists.
                    "pose": Pose(position_xyz=tuple(self.cfg.away_position_xyz)),
                    "sampler": self._sampler,
                },
            ),
        )

    def get_mdp2_variation(self) -> MDP2Variation:
        assert len(self.cfg.away_position_xyz) == 3, "away_position_xyz must hold three values"
        event = f"{self.asset_name}_{self.name}"
        park = Term(
            torch=_park_object_in_mdp2,
            random=True,
            state={"value": State(persistent=True)},
        )
        entity = mdp2.Entity(self.asset_name)
        env_origins = mdp2.Entity("scene").env_origins
        outputs = {"root_link_pose_w": entity.root_link_pose_w, "root_com_vel_w": entity.root_com_vel_w}
        default_reset = mdp2.Event(
            Term(torch=_restore_object_defaults),
            inputs={
                "env_origins": env_origins,
                "default_root_pose": entity.default_root_pose,
                "default_root_vel": entity.default_root_vel,
            },
            outputs=outputs,
        )
        event_cfg = mdp2.Event(
            park,
            inputs={"env_origins": env_origins},
            outputs=outputs,
            params={
                "sampler": self.sampler,
                "away_position_xyz": tuple(map(float, self.cfg.away_position_xyz)),
            },
        )
        return MDP2Variation(
            event_name=event,
            event=event_cfg,
            quantities={event: recorded_state(event, "value")},
            default_reset=default_reset,
        )


def _restore_object_defaults(
    mask: torch.Tensor,
    env_origins: torch.Tensor,
    default_root_pose: torch.Tensor,
    default_root_vel: torch.Tensor,
    root_link_pose_w: torch.Tensor,
    root_com_vel_w: torch.Tensor,
) -> None:
    """Restore the object's default world pose and velocity in the resetting worlds."""
    T_W_O = default_root_pose.clone()
    T_W_O[:, :3] += env_origins
    root_link_pose_w.copy_(torch.where(mask[:, None], T_W_O, root_link_pose_w))
    root_com_vel_w.copy_(torch.where(mask[:, None], default_root_vel, root_com_vel_w))


def _park_object_in_mdp2(
    mask: torch.Tensor,
    env_origins: torch.Tensor,
    root_link_pose_w: torch.Tensor,
    root_com_vel_w: torch.Tensor,
    value: torch.Tensor,
    rng: torch.Tensor,
    *,
    sampler: SamplerBase,
    away_position_xyz: tuple[float, float, float],
) -> None:
    """MDP2 reset event: move the object, at rest, to ``away_position_xyz`` in its world's frame in the episodes whose
    draw from ``sampler`` is 1, and keep the draw, 1 or 0, as the state ``value``."""
    drawn = sampler.sample_from_mdp2_rng(rng)
    value.copy_(torch.where(mask, drawn, value))
    away = (mask & (value > 0.5))[:, None]
    # The away position in each world's frame, unrotated: element by element, so that no host data is copied while a
    # graph captures the step.
    T_W_A = torch.zeros_like(root_link_pose_w)
    for axis in range(3):
        T_W_A[:, axis] = env_origins[:, axis] + away_position_xyz[axis]
    T_W_A[:, 6] = 1.0
    root_link_pose_w.copy_(torch.where(away, T_W_A, root_link_pose_w))
    root_com_vel_w.copy_(torch.where(away, torch.zeros_like(root_com_vel_w), root_com_vel_w))
