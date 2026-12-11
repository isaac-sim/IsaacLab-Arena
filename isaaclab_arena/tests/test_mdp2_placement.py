# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of relation placement in MDP2 environments, with a fake sampler in place of the relation solver."""

import torch
from types import SimpleNamespace

ORIGINS = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
"""Origins of three worlds in the simulation world."""


class _FakeSampler:
    """Return, for each reset world, a sample that places scene root ``box`` at ``(env_id, 0, 1)``."""

    def __init__(self) -> None:
        self.calls: list[list[int]] = []

    def sample(self, num_samples: int, env_ids: torch.Tensor) -> list:
        from isaaclab_arena.relations.runtime.placement_sampler import PlacementSample
        from isaaclab_arena.utils.pose import Pose

        env_id_list = env_ids.tolist()
        assert num_samples == len(env_id_list)
        self.calls.append(env_id_list)
        return [
            PlacementSample(
                layout_id=f"layout_{env_id}",
                poses={"box": Pose(position_xyz=(float(env_id), 0.0, 1.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0))},
            )
            for env_id in env_id_list
        ]


def _fields() -> dict[str, torch.Tensor]:
    """Return the root pose and velocity fields of scene root ``box`` in three worlds, set to sentinel values."""
    return {"pose_0": torch.full((3, 7), -1.0), "vel_0": torch.full((3, 6), 5.0)}


def test_layout_placement_writes_the_samples_of_the_reset_worlds():
    """Reset worlds get their sample's root pose, moved to their origin, and zero velocity; other worlds keep theirs."""
    from isaaclab_arena.mdp2.placement import LayoutPlacement

    sampler = _FakeSampler()
    fields = _fields()
    LayoutPlacement(sampler, ["box"])(mask=torch.tensor([True, False, True]), env_origins=ORIGINS, **fields)

    assert sampler.calls == [[0, 2]]
    torch.testing.assert_close(fields["pose_0"][0], torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]))
    torch.testing.assert_close(fields["pose_0"][2], torch.tensor([22.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]))
    torch.testing.assert_close(fields["pose_0"][1], torch.full((7,), -1.0))
    torch.testing.assert_close(fields["vel_0"][[0, 2]], torch.zeros(2, 6))
    torch.testing.assert_close(fields["vel_0"][1], torch.full((6,), 5.0))


def test_layout_placement_draws_nothing_without_reset_worlds():
    """A step in which no world resets takes no layout from the sampler and writes nothing."""
    from isaaclab_arena.mdp2.placement import LayoutPlacement

    sampler = _FakeSampler()
    fields = _fields()
    LayoutPlacement(sampler, ["box"])(mask=torch.zeros(3, dtype=torch.bool), env_origins=ORIGINS, **fields)

    assert sampler.calls == []
    torch.testing.assert_close(fields["pose_0"], torch.full((3, 7), -1.0))


def test_get_placement_sampler_finds_the_sampler_of_an_mdp2_env():
    """The placement accessors reach an MDP2 env's sampler through its placement event, which an env may not have."""
    from isaaclab_experimental.mdp2 import Term

    from isaaclab_arena.mdp2.placement import LAYOUT_EVENT_NAME, LayoutPlacement
    from isaaclab_arena.relations.runtime.placement_events import get_placement_sampler

    sampler = _FakeSampler()
    event = SimpleNamespace(term=Term(torch=LayoutPlacement(sampler, ["box"]), capturable=False))
    placing_env = SimpleNamespace(
        unwrapped=SimpleNamespace(cfg=SimpleNamespace(task=SimpleNamespace(events={LAYOUT_EVENT_NAME: event})))
    )
    other_env = SimpleNamespace(unwrapped=SimpleNamespace(cfg=SimpleNamespace(task=SimpleNamespace(events={}))))

    assert get_placement_sampler(placing_env) is sampler
    assert get_placement_sampler(other_env) is None
