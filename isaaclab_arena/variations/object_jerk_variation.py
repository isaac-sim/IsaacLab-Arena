# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Variation that jerks an object with a sudden root velocity change when a predicate first holds.

Typical use is testing grasp robustness: trigger on the gripper touching or grasping the object,
and the object jolts at that moment, as if knocked or slipping.
"""

from __future__ import annotations

import functools
import torch
from dataclasses import field
from typing import TYPE_CHECKING, Any

from isaaclab.managers import EventTermCfg
from isaaclab.utils.configclass import configclass

from isaaclab_arena.terms.events import write_root_velocity_to_sim
from isaaclab_arena.variations.predicate_triggered_variation import PredicateTriggeredVariationBase, TriggerPredicate
from isaaclab_arena.variations.uniform_sampler import UniformSamplerCfg
from isaaclab_arena.variations.variation_base import VariationBaseCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


@configclass
class ObjectJerkVariationCfg(VariationBaseCfg):
    """Configuration for :class:`ObjectJerkVariation`."""

    sampler_cfg: UniformSamplerCfg = field(
        default_factory=lambda: UniformSamplerCfg(
            low=[-0.3, -0.3, -0.3, -1.0, -1.0, -1.0],
            high=[0.3, 0.3, 0.3, 1.0, 1.0, 1.0],
        )
    )
    """Uniform distribution over the world-frame root velocity change [vx, vy, vz (m/s), wx, wy, wz (rad/s)]."""


def add_object_root_velocity(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    samples: list[Any],
    asset_name: str,
) -> None:
    """Add one sampled world-frame velocity change per env in ``env_ids`` to the object's root velocity.

    Args:
        env: Environment owning the object.
        env_ids: Environments to jerk.
        samples: One 6-vector [vx, vy, vz, wx, wy, wz] per env in ``env_ids``.
        asset_name: Scene-entity name of the object.
    """
    asset = env.scene[asset_name]
    root_velocity_W = asset.data.root_vel_w.torch[env_ids].clone()
    root_velocity_W += torch.stack(samples).to(device=root_velocity_W.device, dtype=root_velocity_W.dtype)
    write_root_velocity_to_sim(env, asset, root_velocity_W, env_ids)


class ObjectJerkVariation(PredicateTriggeredVariationBase):
    """Jerk an object with a sampled root velocity change, once per episode, when a predicate first holds.

    Each episode draws its velocity change at reset; episodes whose trigger never holds leave the object
    untouched.

    Jerk the cube the first step the gripper grasps it::

        def cube_grasped(env):
            return ~gripper_not_grasping(
                env, embodiment.get_gripper(), grasp_width_m=0.05, gap_band_m=0.01, stall_margin_m=0.002
            )

        cube.add_variation(ObjectJerkVariation(cube.name, trigger_predicate=cube_grasped))

    Args:
        asset_name: Scene-entity name of the rigid object or articulation to jerk.
        trigger_predicate: Per-env condition that fires the jerk, as for task progress predicates.
        cfg: Tunable parameters. Override the velocity change distribution via ``cfg.sampler_cfg``.
        name: Identifier under which this variation is registered on the asset. Defaults to ``"jerk"``.
    """

    cfg: ObjectJerkVariationCfg

    def __init__(
        self,
        asset_name: str,
        trigger_predicate: TriggerPredicate,
        cfg: ObjectJerkVariationCfg | None = None,
        name: str = "jerk",
    ):
        super().__init__(
            cfg=cfg if cfg is not None else ObjectJerkVariationCfg(),
            name=name,
            trigger_predicate=trigger_predicate,
        )
        self.asset_name = asset_name

    def apply_cfg(self, cfg: ObjectJerkVariationCfg) -> None:
        super().apply_cfg(cfg)
        assert tuple(self._sampler.shape_per_sample) == (6,), (
            "ObjectJerkVariation expects a sampler over 6-vectors [vx, vy, vz, wx, wy, wz]; "
            f"got shape_per_sample {tuple(self._sampler.shape_per_sample)}."
        )

    def build_event_cfg(self) -> tuple[str, EventTermCfg]:
        apply_sample = functools.partial(add_object_root_velocity, asset_name=self.asset_name)
        return f"{self.asset_name}_{self.name}", self._build_triggered_event_cfg(apply_sample)
