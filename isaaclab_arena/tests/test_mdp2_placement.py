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
    """Return, for each reset world, a sample that places the ``k``-th scene root at ``(env_id, k, 1)``."""

    def __init__(self, scene_keys: tuple[str, ...] = ("box",)) -> None:
        self.scene_keys = scene_keys
        self.calls: list[list[int]] = []

    def sample(self, num_samples: int, env_ids: torch.Tensor) -> list:
        from isaaclab_arena_relations.runtime.placement_sampler import PlacementSample
        from isaaclab_arena_relations.utils.pose import Pose

        env_id_list = env_ids.tolist()
        assert num_samples == len(env_id_list)
        self.calls.append(env_id_list)
        samples = []
        for env_id in env_id_list:
            poses = {}
            for k, scene_key in enumerate(self.scene_keys):
                poses[scene_key] = Pose(position_xyz=(float(env_id), float(k), 1.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0))
            samples.append(PlacementSample(layout_id=f"layout_{env_id}", poses=poses))
        return samples


def _fields() -> dict[str, torch.Tensor]:
    """Return the root pose and velocity fields of scene root ``box`` in three worlds, and the placement event's state
    ``row``, set to sentinel values."""
    return {"pose_0": torch.full((3, 7), -1.0), "vel_0": torch.full((3, 6), 5.0), "row": torch.full((3,), -1.0)}


def test_layout_placement_writes_the_samples_of_the_reset_worlds():
    """Reset worlds get their sample's root pose, moved to their origin, and zero velocity, and keep the row of their
    sample in the hook's layouts; other worlds keep theirs."""
    from isaaclab_arena_relations.mdp2.placement import LayoutPlacement

    sampler = _FakeSampler()
    placement = LayoutPlacement(sampler, ["box"])
    fields = _fields()
    placement(mask=torch.tensor([True, False, True]), env_origins=ORIGINS, **fields)

    assert sampler.calls == [[0, 2]]
    assert [layout.layout_id for layout in placement.layouts] == ["layout_0", "layout_2"]
    torch.testing.assert_close(fields["row"], torch.tensor([0.0, -1.0, 1.0]))
    torch.testing.assert_close(fields["pose_0"][0], torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]))
    torch.testing.assert_close(fields["pose_0"][2], torch.tensor([22.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]))
    torch.testing.assert_close(fields["pose_0"][1], torch.full((7,), -1.0))
    torch.testing.assert_close(fields["vel_0"][[0, 2]], torch.zeros(2, 6))
    torch.testing.assert_close(fields["vel_0"][1], torch.full((6,), 5.0))


def test_layout_placement_writes_each_scene_root_to_its_own_output():
    """Each scene root's pose goes to the output of its index, from one batched sample tensor."""
    from isaaclab_arena_relations.mdp2.placement import LayoutPlacement

    sampler = _FakeSampler(("box", "mug"))
    fields = _fields() | {"pose_1": torch.full((3, 7), -1.0), "vel_1": torch.full((3, 6), 5.0)}
    LayoutPlacement(sampler, ["box", "mug"])(mask=torch.tensor([False, True, False]), env_origins=ORIGINS, **fields)

    torch.testing.assert_close(fields["pose_0"][1], torch.tensor([11.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]))
    torch.testing.assert_close(fields["pose_1"][1], torch.tensor([11.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]))
    torch.testing.assert_close(fields["vel_1"][1], torch.zeros(6))
    torch.testing.assert_close(fields["pose_1"][[0, 2]], torch.full((2, 7), -1.0))


def test_layout_placement_draws_nothing_without_reset_worlds():
    """A step in which no world resets takes no layout from the sampler and writes nothing."""
    from isaaclab_arena_relations.mdp2.placement import LayoutPlacement

    sampler = _FakeSampler()
    fields = _fields()
    LayoutPlacement(sampler, ["box"])(mask=torch.zeros(3, dtype=torch.bool), env_origins=ORIGINS, **fields)

    assert sampler.calls == []
    torch.testing.assert_close(fields["pose_0"], torch.full((3, 7), -1.0))


def test_layout_placement_replays_recorded_episodes_as_manager_based_envs_assign_them():
    """Replaying, the episodes that start take the next recorded episodes in world order, and a finishing episode
    releases its recorded episode first, as the manager-based env's resets drive the replay scheduler."""
    from isaaclab_arena.variations.variation_replay_scheduler import VariationReplayScheduler
    from isaaclab_arena_relations.mdp2.placement import LayoutPlacement
    from isaaclab_arena_relations.runtime.placement_sampler import PlacementSample, RecordedPlacementSampler
    from isaaclab_arena_relations.utils.pose import Pose

    recorded = [
        PlacementSample(
            layout_id=f"recorded_{k}",
            poses={"box": Pose(position_xyz=(0.0, float(k), 1.0), rotation_xyzw=(0.0, 0.0, 0.0, 1.0))},
        )
        for k in range(3)
    ]
    record = SimpleNamespace(num_recorded_episodes=3, episode_records=[None] * 3)
    sampler = RecordedPlacementSampler(
        recorded_samples=recorded, scheduler=VariationReplayScheduler(record), write_assets=[]
    )
    placement = LayoutPlacement(sampler, ["box"])
    fields = _fields()

    placement(mask=torch.ones(3, dtype=torch.bool), env_origins=ORIGINS, **fields)
    torch.testing.assert_close(fields["row"], torch.tensor([0.0, 1.0, 2.0]))
    # World 1's episode ends, and its next episode takes the next recorded episode, the first again.
    placement(mask=torch.tensor([False, True, False]), env_origins=ORIGINS, **fields)
    torch.testing.assert_close(fields["row"], torch.tensor([0.0, 0.0, 2.0]))
    torch.testing.assert_close(fields["pose_0"][1], torch.tensor([10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]))
    # Then world 2's, which takes the recorded episode after that.
    placement(mask=torch.tensor([False, False, True]), env_origins=ORIGINS, **fields)
    torch.testing.assert_close(fields["row"], torch.tensor([0.0, 0.0, 1.0]))
    torch.testing.assert_close(fields["pose_0"][2], torch.tensor([20.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]))
    assert placement.layouts is recorded


def test_get_placement_sampler_finds_the_sampler_of_an_mdp2_env():
    """The placement accessors reach an MDP2 env's sampler through its placement event, which an env may not have."""
    from isaaclab_experimental.mdp2 import Term

    from isaaclab_arena_relations.mdp2.placement import LAYOUT_EVENT_NAME, LayoutPlacement
    from isaaclab_arena_relations.runtime.placement_events import get_placement_sampler

    sampler = _FakeSampler()
    event = SimpleNamespace(term=Term(torch=LayoutPlacement(sampler, ["box"]), capturable=False))
    placing_env = SimpleNamespace(
        unwrapped=SimpleNamespace(cfg=SimpleNamespace(task=SimpleNamespace(events={LAYOUT_EVENT_NAME: event})))
    )
    other_env = SimpleNamespace(unwrapped=SimpleNamespace(cfg=SimpleNamespace(task=SimpleNamespace(events={}))))

    assert get_placement_sampler(placing_env) is sampler
    assert get_placement_sampler(other_env) is None
