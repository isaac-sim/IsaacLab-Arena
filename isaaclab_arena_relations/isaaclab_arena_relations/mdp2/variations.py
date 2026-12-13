# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Arena's variations in MDP2.

A run-time variation becomes a reset event that draws a value for every episode, applies it, and keeps it in a
quantity that the record of every episode holds. As in manager-based environments, an episode's draws depend on the
variation's seed and on the episode's index in the order that episodes start, not on the world that runs it: the k-th
episode draws the same values whatever the number of worlds. The events draw from streams keyed by both, rather than
from MDP2's streams of each world. To replay recorded episodes, an event takes recorded values instead, in the same
order: the k-th episode to start takes the k-th recorded value.

Build-time variations apply before the scene config is built, as for manager-based configs.
``assert_newton_cameras_render()`` checks that the Newton Warp cameras show the light that a light variation changes.
"""

from __future__ import annotations

import torch
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import warp as wp
from isaaclab.utils.math import quat_apply
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import State, Term, TermContext
from isaaclab_experimental.mdp2 import mdp as mdp2_mdp
from isaaclab_experimental.mdp2.rng import uniform

from isaaclab_arena_relations.utils.random import derive_seed


@dataclass(frozen=True)
class MDP2Variation:
    """A run-time variation in MDP2: the reset event that applies it, the quantities that record its value, and the
    record columns that hold the value."""

    event_name: str
    """Name of the reset event."""

    event: mdp2.Event
    """Reset event that draws the variation's value for every episode, or takes the next recorded value, and
    applies it."""

    quantities: dict[str, mdp2.Quantity]
    """Recorded quantities by name, which is also their record column: those that hold the value of every episode,
    and, when the variation replays recorded values, ``replay_row``."""

    value_columns: tuple[str, ...]
    """Record columns that hold the value of each episode, one per element of the value."""

    to_sample: Callable[..., Any]
    """Converts the recorded values of an episode, one per value column, into the sample that Arena's episode
    results hold for the variation."""

    replay_row: str | None = None
    """Recorded quantity, and record column, that holds the row of the recorded value that each episode took, when the
    variation replays recorded values, or None."""


_UINT32 = 0xFFFFFFFF

_EPISODE_PERIOD = 1 << 24
"""Started episodes after which their count starts over: float32 state holds counts below it exactly."""


def variation_seed(seed: int, key: str) -> int:
    """Return the seed of a variation's draws, derived from the environment's seed and the variation's
    ``<asset_name>.<variation_name>`` key, as manager-based environments seed each variation's generator."""
    return derive_seed(seed, key) & _UINT32


def _hash32(x: torch.Tensor) -> torch.Tensor:
    """Warp's PCG hash, ``rand_pcg``, of ``uint32`` values held in ``int64``."""
    b = (x * 747796405 + 2891336453) & _UINT32
    c = (((b >> ((b >> 28) + 4)) ^ b) * 277803737) & _UINT32
    return (c >> 22) ^ c


def start_episodes(mask: torch.Tensor, started: torch.Tensor) -> torch.Tensor:
    """Return, per world, the index of the episode that a masked world starts, in the order that episodes start, and
    add the started episodes to the count ``started``.

    As in manager-based environments, the episodes that start at the same step take their indices in world order, so
    that an episode's index does not depend on the number of worlds.
    """
    index = started.long() + torch.cumsum(mask.long(), dim=0) - 1
    started.copy_((started + mask.sum()) % _EPISODE_PERIOD)
    return index


def episode_uniform(
    index: torch.Tensor, seed: int, low: float, high: float, shape: tuple[int, ...] = ()
) -> torch.Tensor:
    """Draw uniform samples of shape ``(num_worlds, *shape)`` in ``[low, high)`` from the streams that ``seed`` and
    each world's episode ``index`` key, so that an episode draws the same samples whichever world runs it."""
    return uniform(_hash32((seed + _hash32(index & _UINT32)) & _UINT32), low, high, shape)


def replay_rows(mask: torch.Tensor, num_rows: int, row: torch.Tensor, taken: torch.Tensor) -> torch.Tensor:
    """Return the rows of a table of ``num_rows`` that the masked worlds take, and keep each one's row in ``row``.

    The resets take the rows in order, from the first again once all were taken, and worlds that reset at the same step
    take them in world order, as manager-based environments assign recorded episodes, so that the k-th episode to start
    takes row k whatever the number of worlds. ``taken`` counts the rows taken so far.
    """
    rank = torch.cumsum(mask.long(), dim=0) - 1
    rows = (taken.long() + rank) % num_rows
    row.copy_(torch.where(mask, rows.float(), row))
    # Modulo the table, so that the count stays exact in float32.
    taken.copy_((taken + mask.sum()) % num_rows)
    return rows


def replay_row_quantity(event: str) -> str:
    """Return the name of the recorded quantity that holds the row of the recorded value that each episode of a
    replaying variation event took."""
    return f"{event}_row"


def recorded_state(event: str, state: str) -> mdp2.Quantity:
    """Return a quantity that holds the state ``state`` of the event ``event``, which every episode record holds."""
    return mdp2.Quantity(mdp2_mdp.value, inputs={"value": mdp2.term_state(f"events.{event}", state)}, record=True)


def _recorded_quantities(event: str, values: dict[str, str], replay: bool) -> dict[str, mdp2.Quantity]:
    """Return the recorded quantities of a variation event: ``values`` maps each quantity that holds its value to the
    event's state that holds it, and, when the event replays, ``replay_row_quantity()`` holds its row."""
    quantities = {name: recorded_state(event, state) for name, state in values.items()}
    if replay:
        quantities[replay_row_quantity(event)] = recorded_state(event, "row")
    return quantities


_REPLAY_STATE = {
    "started": State((1,), persistent=True),
    "table": State(("num_values",), persistent=True),
    "row": State(persistent=True),
    "taken": State((1,), persistent=True),
}
"""State of a variation event that draws or replays: the count of started episodes, whose indices key the draws, the
table of recorded values, the row that each world's episode took, and the count of rows taken."""


def _replay_params(replay_values: Sequence[float] | None, width: int = 1) -> dict[str, Any]:
    """Return the params of a variation event that replays ``replay_values``, ``width`` values per recorded sample side
    by side, or that draws its values when there are none."""
    values = tuple(map(float, replay_values or ()))
    assert replay_values is None or values, "Replaying a variation needs at least one recorded value"
    assert len(values) % width == 0, f"Recorded values must come {width} per sample"
    # The table has one row when the event draws its values, as a state cannot be empty.
    return {"values": values, "num_values": max(len(values) // width, 1)}


def _fill_table(ctx: TermContext, values: tuple[float, ...] = (), **_) -> None:
    """Fill the table of recorded values, row by row."""
    if values:
        table = ctx.state["table"]
        table.copy_(torch.tensor(values, dtype=torch.float32).reshape(table.shape))


def _object_mass(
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
    low: float,
    high: float,
    seed: int,
    values: tuple[float, ...],
    recompute_inertia: bool,
) -> None:
    if values:
        drawn = table[replay_rows(mask, table.shape[0], row, taken)]
    else:
        drawn = episode_uniform(start_episodes(mask, started), seed, low, high)
    value.copy_(torch.where(mask, drawn, value))
    # The mask setters take every world and body, and write the masked worlds without reading the mask on the host, so
    # that a graph can capture them. They also tell the solver that the masses changed, which every replay repeats.
    env_mask = wp.from_torch(mask)
    masses = value[:, None].expand_as(mass).contiguous()
    asset.set_masses_mask(masses=masses, env_mask=env_mask)
    if recompute_inertia:
        # Uniform density: the inertia scales with the mass, from the inertia at startup.
        asset.set_inertias_mask(inertias=inertia * (masses / mass)[..., None], env_mask=env_mask)


def _init_object_mass(ctx: TermContext, values: tuple[float, ...] = (), **_) -> None:
    """Fill the table of recorded masses, and keep the startup masses and inertias of the asset's bodies."""
    _fill_table(ctx, values)
    asset = ctx.entity("body_ids")
    ctx.state["mass"].copy_(asset.data.body_mass.torch)
    ctx.state["inertia"].copy_(asset.data.body_inertia.torch)


object_mass_variation = Term(
    torch=_object_mass,
    init=_init_object_mass,
    state={
        "value": State(persistent=True),
        **_REPLAY_STATE,
        "mass": State(("worlds", "body_ids"), persistent=True),
        "inertia": State(("worlds", "body_ids", 9), persistent=True),
    },
)
"""Set the mass [kg] of every body of ``asset``, drawn per episode uniformly from ``[low, high)``, or the next of the
recorded ``values``, and keep it as the state ``value``. With ``recompute_inertia``, the inertias scale with the masses,
from the inertias at startup. ``body_ids`` selects every body of the asset, and sizes the state."""


def make_object_mass_variation(
    event: str,
    asset_name: str,
    low: float,
    high: float,
    recompute_inertia: bool,
    seed: int,
    replay_values: Sequence[float] | None = None,
) -> MDP2Variation:
    """Return the mass variation of a rigid object in MDP2.

    Args:
        event: Name of the reset event, and of the recorded quantity that holds the mass of each episode [kg].
        asset_name: Scene entity name of the rigid object.
        low: Smallest mass to draw [kg], positive.
        high: Largest mass to draw [kg].
        recompute_inertia: Whether the inertia scales with the mass.
        seed: Seed of the draws, see ``variation_seed()``.
        replay_values: Recorded masses [kg] that the episodes take in the order they start, or None to draw them.

    Returns:
        The variation, whose samples are one-element lists, as its uniform sampler's are.
    """
    assert 0.0 < low <= high, f"The mass range must satisfy 0 < low <= high; got [{low}, {high}]"
    assert replay_values is None or min(replay_values) > 0.0, "Recorded masses must be positive"
    entity = mdp2.Entity(asset_name)
    event_cfg = mdp2.Event(
        object_mass_variation,
        inputs={"body_ids": entity.bodies(".*")},
        # The event writes the masses through the asset's methods.
        outputs={"asset": entity},
        params={
            "low": float(low),
            "high": float(high),
            "seed": seed,
            "recompute_inertia": recompute_inertia,
            **_replay_params(replay_values),
        },
    )
    replay = replay_values is not None
    return MDP2Variation(
        event_name=event,
        event=event_cfg,
        quantities=_recorded_quantities(event, {event: "value"}, replay),
        value_columns=(event,),
        to_sample=lambda mass: [mass],
        replay_row=replay_row_quantity(event) if replay else None,
    )


def _object_disappear(
    mask: torch.Tensor,
    env_origins: torch.Tensor,
    root_link_pose_w: torch.Tensor,
    root_com_vel_w: torch.Tensor,
    value: torch.Tensor,
    started: torch.Tensor,
    table: torch.Tensor,
    row: torch.Tensor,
    taken: torch.Tensor,
    *,
    probability: float,
    away_position_xyz: tuple[float, float, float],
    seed: int,
    values: tuple[float, ...],
) -> None:
    if values:
        drawn = table[replay_rows(mask, table.shape[0], row, taken)]
    else:
        drawn = (episode_uniform(start_episodes(mask, started), seed, 0.0, 1.0) < probability).float()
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


object_disappear_variation = Term(
    torch=_object_disappear,
    init=_fill_table,
    state={"value": State(persistent=True), **_REPLAY_STATE},
)
"""Move the object to ``away_position_xyz`` in its world's frame, at rest, in the episodes whose draw is true, with
``probability``, or whose next recorded value is 1, and keep the draw, 1 or 0, as the state ``value``."""


def make_object_disappear_variation(
    event: str,
    asset_name: str,
    probability: float,
    away_position_xyz: Sequence[float],
    seed: int,
    replay_values: Sequence[bool] | None = None,
) -> MDP2Variation:
    """Return the variation that removes an object from its world in MDP2.

    Args:
        event: Name of the reset event, and of the recorded quantity that holds whether the object disappeared, 1 or 0.
        asset_name: Scene entity name of the object.
        probability: Chance that the object disappears at a reset.
        away_position_xyz: Position in the frame of the world's origin to move a disappeared object to [m].
        seed: Seed of the draws, see ``variation_seed()``.
        replay_values: Recorded draws that the episodes take in the order they start, or None to draw them.

    Returns:
        The variation, whose samples are booleans, as its Bernoulli sampler's are.
    """
    assert 0.0 <= probability <= 1.0, f"probability must be in [0, 1]; got {probability}"
    assert len(away_position_xyz) == 3, "away_position_xyz must hold three values"
    entity = mdp2.Entity(asset_name)
    event_cfg = mdp2.Event(
        object_disappear_variation,
        inputs={"env_origins": mdp2.Entity("scene").env_origins},
        outputs={"root_link_pose_w": entity.root_link_pose_w, "root_com_vel_w": entity.root_com_vel_w},
        params={
            "probability": float(probability),
            "away_position_xyz": tuple(map(float, away_position_xyz)),
            "seed": seed,
            **_replay_params(None if replay_values is None else [float(bool(draw)) for draw in replay_values]),
        },
    )
    replay = replay_values is not None
    return MDP2Variation(
        event_name=event,
        event=event_cfg,
        quantities=_recorded_quantities(event, {event: "value"}, replay),
        value_columns=(event,),
        to_sample=lambda draw: draw > 0.5,
        replay_row=replay_row_quantity(event) if replay else None,
    )


_ROS_TO_CAMERA = (1.0, -1.0, -1.0)
"""Signs that take an offset from a camera's ROS optical frame (+X right, +Y down, +Z forward) to its frame in Isaac
Lab (+X right, +Y up, -Z forward): a half turn about +X."""


def _camera_extrinsics(
    mask: torch.Tensor,
    cache: dict[str, Any],
    value_x: torch.Tensor,
    value_y: torch.Tensor,
    value_z: torch.Tensor,
    started: torch.Tensor,
    table: torch.Tensor,
    row: torch.Tensor,
    taken: torch.Tensor,
    nominal_pos: torch.Tensor,
    nominal_quat: torch.Tensor,
    *,
    low: tuple[float, float, float],
    high: tuple[float, float, float],
    seed: int,
    values: tuple[float, ...],
) -> None:
    if values:
        offsets = table[replay_rows(mask, table.shape[0], row, taken)]
    else:
        unit = episode_uniform(start_episodes(mask, started), seed, 0.0, 1.0, shape=(3,))
    t_C_Cnew = []
    for axis, value in enumerate((value_x, value_y, value_z)):
        if values:
            drawn = offsets[:, axis]
        else:
            # Axis by axis, so that no host data is copied while a graph captures the step.
            drawn = unit[:, axis] * (high[axis] - low[axis]) + low[axis]
        value.copy_(torch.where(mask, drawn, value))
        t_C_Cnew.append(value * _ROS_TO_CAMERA[axis])
    # Every world's camera at its nominal mount on its parent P, moved by its offset, which only reset worlds changed.
    t_P_Cnew = nominal_pos + quat_apply(nominal_quat, torch.stack(t_C_Cnew, dim=1))
    # A Newton camera takes its pose from a site: its parent body's pose and its local transform, (x, y, z, qx, qy, qz,
    # qw) per site, which its renderer reads after the step. The frame view's writers would also mirror the pose to
    # Fabric on the host, for Kit, which Newton's renderers do not read.
    view = cache["view"]
    site_local = wp.to_torch(view._site_local)
    site_local[wp.to_torch(view._site_indices).long(), :3] = t_P_Cnew


def _init_camera_extrinsics(ctx: TermContext, camera_name: str, values: tuple[float, ...] = (), **_) -> None:
    """Fill the table of recorded offsets, and keep the nominal mount of the camera on its parent in every world."""
    _fill_table(ctx, values)
    # MDP2 lets only observations bind cameras, so the event finds its camera by name.
    view = ctx.scene_data.entity(camera_name)._view
    assert hasattr(view, "_site_local"), (
        "Camera extrinsics in MDP2 environments move the Newton site that a camera's pose follows, but the camera's"
        f" frame view is a {type(view).__name__}"
    )
    assert view.count == ctx.num_worlds, f"Expected one camera per world; got {view.count} for {ctx.num_worlds} worlds"
    t_P_C, q_P_C = view.get_local_poses()
    ctx.state["nominal_pos"].copy_(t_P_C.torch)
    ctx.state["nominal_quat"].copy_(q_P_C.torch)
    ctx.cache["view"] = view


camera_extrinsics_variation = Term(
    torch=_camera_extrinsics,
    init=_init_camera_extrinsics,
    state={
        "value_x": State(persistent=True),
        "value_y": State(persistent=True),
        "value_z": State(persistent=True),
        **_REPLAY_STATE,
        "table": State(("num_values", 3), persistent=True),
        "nominal_pos": State(("worlds", 3), persistent=True),
        "nominal_quat": State(("worlds", 4), persistent=True),
    },
)
"""Move a camera from its nominal mount on its parent by an offset in its ROS optical frame [m], drawn per episode
uniformly from ``[low, high)`` per axis, or the next of the recorded ``values``, three per offset, and keep the offset as
the states ``value_x``, ``value_y``, and ``value_z``."""


def make_camera_extrinsics_variation(
    event: str,
    camera_name: str,
    low: Sequence[float],
    high: Sequence[float],
    seed: int,
    replay_values: Sequence[Sequence[float]] | None = None,
) -> MDP2Variation:
    """Return the variation that offsets a camera from its nominal mount in MDP2.

    Args:
        event: Name of the reset event, and the prefix of the recorded quantities that hold the offset of each episode
            [m], ``<event>_x``, ``<event>_y``, and ``<event>_z``.
        camera_name: Scene entity name of the camera.
        low: Smallest offset to draw along each axis of the camera's ROS optical frame [m].
        high: Largest offset to draw along each axis [m].
        seed: Seed of the draws, see ``variation_seed()``.
        replay_values: Recorded offsets [m] that the episodes take in the order they start, or None to draw them.

    Returns:
        The variation, whose samples are three-element lists, as its uniform sampler's are.
    """
    assert len(low) == len(high) == 3, "Camera offsets have three axes"
    assert all(lo <= hi for lo, hi in zip(low, high)), f"Camera offset bounds must satisfy low <= high: {low}, {high}"
    assert replay_values is None or all(len(offset) == 3 for offset in replay_values), "Recorded offsets have 3 axes"
    flat_values = None if replay_values is None else [value for offset in replay_values for value in offset]
    event_cfg = mdp2.Event(
        camera_extrinsics_variation,
        params={
            "camera_name": camera_name,
            "low": tuple(map(float, low)),
            "high": tuple(map(float, high)),
            "seed": seed,
            **_replay_params(flat_values, width=3),
        },
    )
    replay = replay_values is not None
    axes = {f"{event}_{axis}": f"value_{axis}" for axis in "xyz"}
    return MDP2Variation(
        event_name=event,
        event=event_cfg,
        quantities=_recorded_quantities(event, axes, replay),
        value_columns=tuple(axes),
        to_sample=lambda x, y, z: [x, y, z],
        replay_row=replay_row_quantity(event) if replay else None,
    )


def assert_newton_cameras_render(light: Any, variation: str) -> None:
    """Assert that the Newton Warp cameras of MDP2 environments render a light, so that a variation of the light shows.

    Newton Warp cameras render one distant light, and dome lights without a texture as ambient light, all shared by the
    worlds. They ignore other kinds of lights, the lights of each world, and dome lights with an HDR texture, whose
    color and intensity they then ignore too.

    Args:
        light: The light that the variation changes, an Arena light asset.
        variation: The variation, to name in the error.
    """
    import isaaclab.sim as sim_utils

    spawner_cfg, prim_path = light.spawner_cfg, light.prim_path or ""
    reason = None
    if "{ENV_REGEX_NS}" in prim_path or prim_path.startswith("/World/envs/"):
        reason = "they ignore the lights of each world"
    elif isinstance(spawner_cfg, sim_utils.DomeLightCfg):
        if spawner_cfg.texture_file:
            reason = "they ignore a dome light with an HDR texture, its color and intensity included"
    elif not isinstance(spawner_cfg, sim_utils.DistantLightCfg):
        reason = f"they render dome and distant lights only, not a {type(spawner_cfg).__name__}"
    assert reason is None, (
        f"{variation} cannot vary the light '{light.name}' in MDP2 environments: Newton Warp cameras render them, and"
        f" {reason}."
    )
