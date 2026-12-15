# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Read and reset the single joint used by an Arena door, button or knob."""

from __future__ import annotations

import torch

from isaaclab_experimental import mdp2

from isaaclab_arena.utils.joint_utils import get_joint_position_limits_from_articulation


def _init_joint(ctx: mdp2.TermContext, *, joint_name: str, **_) -> None:
    # Look up the exact name once. A cabinet can have several doors and a stove several knobs.
    asset = ctx.scene_data.scene[ctx.selectors["joint_pos"].entity]
    index = asset.data.joint_names.index(joint_name)
    ctx.cache["index"] = index
    lower, upper = get_joint_position_limits_from_articulation(asset, index)
    # Arena measures travel away from the rest stop, including hinges that open
    # towards a negative angle. Use hard limits rather than the robot's soft limits.
    lower, upper = float(lower), float(upper)
    if lower < 0:
        lower, upper = upper, lower
    ctx.cache["rest"] = lower
    ctx.cache["travel"] = upper - lower


def _reset_joint(
    mask: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    cache: dict,
    *,
    joint_name: str,
    value: float,
    normalized: bool,
) -> None:
    position = cache["rest"] + value * cache["travel"] if normalized else value
    joint_pos[:, cache["index"]].masked_fill_(mask, position)
    joint_vel[:, cache["index"]].masked_fill_(mask, 0.0)


def reset_joint(asset: mdp2.Entity, joint_name: str, value: float, *, normalized: bool = True) -> mdp2.Event:
    """Reset a joint by fraction of travel, or by angle in radians for a knob."""
    if normalized:
        assert 0 <= value <= 1, "Joint reset fraction must be in [0, 1]"
    return mdp2.Event(
        mdp2.Term(init=_init_joint, torch=_reset_joint),
        outputs={"joint_pos": asset.joint_pos, "joint_vel": asset.joint_vel},
        params={"joint_name": joint_name, "value": value, "normalized": normalized},
    )


def _joint_fraction(joint_pos: torch.Tensor, cache: dict, *, joint_name: str) -> torch.Tensor:
    return (joint_pos[:, cache["index"]] - cache["rest"]) / cache["travel"]


def joint_fraction(asset: mdp2.Entity, joint_name: str) -> mdp2.Quantity:
    """Return the fraction of travel from closed to open, or released to pressed."""
    return mdp2.Quantity(
        mdp2.Term(init=_init_joint, torch=_joint_fraction),
        inputs={"joint_pos": asset.joint_pos},
        params={"joint_name": joint_name},
    )


def _threshold(value: torch.Tensor, *, threshold: float, above: bool) -> torch.Tensor:
    return (value > threshold if above else value <= threshold).float()


def threshold(value: mdp2.FieldSelector, limit: float, *, above: bool = True) -> mdp2.Quantity:
    """Open and pressed are strictly above the threshold. Closed includes equality."""
    return mdp2.Quantity(
        mdp2.Term(torch=_threshold), inputs={"value": value}, params={"threshold": limit, "above": above}
    )


def _movement(openness: torch.Tensor, *, rest: float, minimum: float) -> torch.Tensor:
    return ((openness - rest).abs() > minimum).float()


def _peak_movement(openness: torch.Tensor, largest: torch.Tensor, *, rest: float) -> torch.Tensor:
    torch.maximum(largest, (openness - rest).abs(), out=largest)
    return largest.clone()


moved_from_rest = mdp2.Term(torch=_movement)
peak_movement = mdp2.Term(torch=_peak_movement, state={"largest": mdp2.State()})


def _at_level(
    joint_pos: torch.Tensor, cache: dict, *, joint_name: str, minimum: float, maximum: float, levels: int, target: int
) -> torch.Tensor:
    from isaaclab_arena.affordances.turnable import level_from_angle

    angle = joint_pos[:, cache["index"]]
    return (level_from_angle(angle, minimum, maximum, levels) == target).float()


at_level = mdp2.Term(init=_init_joint, torch=_at_level)
