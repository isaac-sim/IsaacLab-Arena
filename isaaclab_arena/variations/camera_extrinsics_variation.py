# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Per-env camera extrinsics variation.

Adds a small sampler-drawn translation to a camera's nominal local position so
its observed pose drifts from the calibrated reference, modelling a mounting or
calibration error.

Sampled decalibration vectors are expressed in the camera's ROS optical frame:
+X right, +Y down, +Z forward. See :class:`CameraExtrinsicsVariationCfg` for the
sampler axis convention.
"""

from __future__ import annotations

import torch
from dataclasses import field
from typing import TYPE_CHECKING, Any

import warp as wp
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.sensors import Camera, TiledCamera
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import quat_apply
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
from isaaclab_arena.variations.uniform_sampler import UniformSamplerCfg
from isaaclab_arena.variations.variation_base import RunTimeVariationBase, VariationBaseCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


@configclass
class CameraExtrinsicsVariationCfg(VariationBaseCfg):
    """Configuration for CameraExtrinsicsVariation.

    ``sampler_cfg`` draws 3D translation offsets in the camera ROS optical frame
    (+X right, +Y down, +Z forward).
    """

    sampler_cfg: UniformSamplerCfg = field(
        default_factory=lambda: UniformSamplerCfg(
            low=[-0.005, -0.005, -0.005],
            high=[0.005, 0.005, 0.005],
        )
    )
    """Uniform distribution over decalibration XYZ in the ROS camera frame [m]."""


class CameraExtrinsicsVariation(RunTimeVariationBase):
    """Vary a camera's extrinsics by adding a small offset to its nominal local position.

    Each reset samples a translation in the camera ROS optical frame (+X right,
    +Y down, +Z forward), converts it to the parent frame, and adds it to the
    nominal local translation.

    Only the camera's local transform is touched, so wrist-mounted cameras keep
    tracking their parent body.

    Args:
        camera_name: Scene-entity name of the target camera.
        cfg: Tunable parameters. Override the translation distribution via
            ``cfg.sampler_cfg``.
        name: Identifier under which this variation is registered on the asset.
            Defaults to ``"camera_extrinsics_{camera_name}"``.
    """

    cfg: CameraExtrinsicsVariationCfg

    def __init__(
        self,
        camera_name: str,
        cfg: CameraExtrinsicsVariationCfg | None = None,
        name: str | None = None,
    ):
        cfg = cfg if cfg is not None else CameraExtrinsicsVariationCfg()
        name = name if name is not None else f"camera_extrinsics_{camera_name}"
        super().__init__(cfg=cfg, name=name)
        self.camera_name = camera_name

    def build_event_cfg(self) -> tuple[str, EventTermCfg]:
        assert self._sampler is not None, (
            f"CameraExtrinsicsVariation on '{self.camera_name}' is enabled but no sampler is set; "
            "call apply_cfg with a cfg that sets sampler_cfg before building the env."
        )
        event_name = f"{self.camera_name}_extrinsics_variation"
        event_cfg = EventTermCfg(
            func=apply_camera_extrinsics_from_sampler,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(self.camera_name),
                "sampler": self._sampler,
            },
        )
        return event_name, event_cfg

    def get_mdp2_variation(self, seed: int, replay_samples: list[Any] | None = None) -> MDP2Variation:
        assert isinstance(self.sampler, ContinuousSampler) and tuple(self.sampler.shape_per_sample) == (3,), (
            f"CameraExtrinsicsVariation on '{self.camera_name}' draws a three-axis offset per episode; got"
            f" {type(self.sampler).__name__} with another shape."
        )
        replay_values = None
        if replay_samples is not None:
            self.sampler.validate_samples(replay_samples)
            replay_values = [float(value) for sample in replay_samples for value in sample]
        event = f"{self.camera_name}_extrinsics_variation"
        offset_camera = Term(
            torch=_offset_camera_in_mdp2,
            init=_init_camera_offset_in_mdp2,
            state={
                "value_x": State(persistent=True),
                "value_y": State(persistent=True),
                "value_z": State(persistent=True),
                **replay_state(),
                "table": State(("num_values", 3), persistent=True),
                "nominal_pos": State(("worlds", 3), persistent=True),
                "nominal_quat": State(("worlds", 4), persistent=True),
            },
        )
        event_cfg = mdp2.Event(
            offset_camera,
            params={
                "camera_name": self.camera_name,
                "sampler": self.sampler,
                "seed": seed,
                **replay_params(replay_values, width=3),
            },
        )
        replay = replay_values is not None
        axes = {f"{event}_{axis}": f"value_{axis}" for axis in "xyz"}
        # Samples are three-element lists, as the sampler's are.
        return MDP2Variation(
            event_name=event,
            event=event_cfg,
            quantities=recorded_quantities(event, axes, replay),
            value_columns=tuple(axes),
            to_sample=lambda x, y, z: [x, y, z],
            replay_row=replay_row_quantity(event) if replay else None,
        )


_ROS_TO_CAMERA = (1.0, -1.0, -1.0)
"""Signs that take an offset from a camera's ROS optical frame (+X right, +Y down, +Z forward) to its frame in Isaac
Lab (+X right, +Y up, -Z forward): a half turn about +X."""


def _offset_camera_in_mdp2(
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
    sampler: ContinuousSampler,
    seed: int,
    values: tuple[float, ...],
) -> None:
    """MDP2 reset event: move the camera from its nominal mount by an offset in its ROS optical frame [m], which
    ``sampler`` draws per episode, or the next three of the recorded ``values``, and keep it as the states ``value_x``,
    ``value_y``, and ``value_z``."""
    if values:
        offsets = table[replay_rows(mask, table.shape[0], row, taken)]
    else:
        offsets = sampler.sample_for_episodes(start_episodes(mask, started), seed)
    t_C_Cnew = []
    for axis, value in enumerate((value_x, value_y, value_z)):
        value.copy_(torch.where(mask, offsets[:, axis], value))
        t_C_Cnew.append(value * _ROS_TO_CAMERA[axis])
    # Every world's camera at its nominal mount on its parent P, moved by its offset, which only reset worlds changed.
    t_P_Cnew = nominal_pos + quat_apply(nominal_quat, torch.stack(t_C_Cnew, dim=1))
    # A Newton camera takes its pose from a site: its parent body's pose and its local transform, (x, y, z, qx, qy, qz,
    # qw) per site, which its renderer reads after the step. The frame view's writers would also mirror the pose to
    # Fabric on the host, for Kit, which Newton's renderers do not read.
    view = cache["view"]
    site_local = wp.to_torch(view._site_local)
    site_local[wp.to_torch(view._site_indices).long(), :3] = t_P_Cnew


def _init_camera_offset_in_mdp2(ctx: TermContext, camera_name: str, values: tuple[float, ...] = (), **_) -> None:
    """Fill the table of recorded offsets, and keep the nominal mount of the camera on its parent in every world."""
    fill_replay_table(ctx, values)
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


class apply_camera_extrinsics_from_sampler(ManagerTermBase):
    """Event term: offset a camera's local position by a sampler-drawn delta.

    Sampler output is a translation in the ROS camera frame (+X right, +Y down,
    +Z forward). The nominal local pose is snapshotted on the first call; each
    later call rewrites the translation to nominal + delta so offsets don't
    compound across resets.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        sampler: ContinuousSampler = cfg.params["sampler"]

        camera = env.scene[asset_cfg.name]
        assert isinstance(camera, (Camera, TiledCamera)), (
            "apply_camera_extrinsics_from_sampler expects a Camera or TiledCamera at "
            f"scene['{asset_cfg.name}']; got {type(camera).__name__}."
        )
        assert tuple(sampler.shape_per_sample) == (3,), (
            "apply_camera_extrinsics_from_sampler expects a sampler with shape_per_sample (3,) over XYZ; "
            f"got {tuple(sampler.shape_per_sample)}."
        )

        self._camera = camera
        # Snapshotted on first ``__call__``.
        self._t_parent_C_in_parent: torch.Tensor | None = None
        self._q_parent_C_xyzw: torch.Tensor | None = None

    def __call__(
        self,
        env: ManagerBasedEnv,  # noqa: ARG002
        env_ids: torch.Tensor,
        asset_cfg: SceneEntityCfg,  # noqa: ARG002
        sampler: ContinuousSampler,
    ):
        view = self._camera._view
        assert view is not None, "Camera view was not initialized."
        if self._t_parent_C_in_parent is None:
            # NOTE(alexmillane): in the version of Isaac Lab that we're using, the get_local_poses()
            # method claims to return w,x,y,z, but it actually returns x,y,z,w.
            # I am testing this in the test test_isaaclab_bug_get_local_poses.py.
            t_parent_C, q_parent_C_xyzw = view.get_local_poses()
            self._t_parent_C_in_parent = t_parent_C.torch.detach().clone()
            self._q_parent_C_xyzw = q_parent_C_xyzw.torch.detach().clone()

        assert self._t_parent_C_in_parent is not None
        assert self._q_parent_C_xyzw is not None

        # Sample a decalibration vector in the camera's ROS-style optical frame. Pass env_ids so
        # sample listeners (e.g. the variation recorder) can attribute each row to its env.
        sample = sampler.sample(num_samples=len(env_ids), env_ids=env_ids)
        t_C_Cnew_in_Cros = sample.to(device=self._t_parent_C_in_parent.device, dtype=self._t_parent_C_in_parent.dtype)

        # Isaac Lab tensors use xyzw. 180 deg about +X maps ROS optical axes to OpenGL camera axes.
        q_ros_to_opengl_xyzw = t_C_Cnew_in_Cros.new_tensor((1.0, 0.0, 0.0, 0.0)).expand(len(env_ids), 4)
        t_C_Cnew_in_C = quat_apply(q_ros_to_opengl_xyzw, t_C_Cnew_in_Cros)

        # Compose the decalibration vector in the camera's parent frame, by first rotating into the
        # parent's frame, and then adding the original translation.
        t_C_Cnew_in_parent = quat_apply(self._q_parent_C_xyzw[env_ids], t_C_Cnew_in_C)
        t_parent_Cnew_in_parent = self._t_parent_C_in_parent[env_ids] + t_C_Cnew_in_parent

        view.set_local_poses(
            translations=t_parent_Cnew_in_parent,
            orientations=None,
            indices=wp.from_torch(env_ids.to(torch.int32)),
        )
        self._camera.reset(env_ids)
