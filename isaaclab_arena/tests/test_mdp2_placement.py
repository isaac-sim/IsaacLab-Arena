# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of relation placement in MDP2 environments, with a fake sampler in place of the relation solver."""

import torch
from types import SimpleNamespace

import pytest

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

CAPTURES = (False, True) if torch.cuda.is_available() else (False,)
"""Whether the resets replay as CUDA graphs; on the CPU, they only run eagerly."""

ORIGINS = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
"""Origins of three worlds in the simulation world."""


class _FakeSampler:
    """Place the ``k``-th scene root of world ``env_id``'s ``n``-th layout at ``(env_id, k, n)``."""

    def __init__(self, scene_keys: tuple[str, ...] = ("box",)) -> None:
        self.scene_keys = scene_keys
        self.write_assets = [SimpleNamespace(name="movable", get_scene_root_keys=lambda: list(scene_keys))]
        self.calls: list[list[int]] = []
        self._num_drawn: dict[int, int] = {}

    def sample(self, num_samples: int, env_ids: torch.Tensor) -> list:
        from isaaclab_arena.relations.runtime.placement_sampler import PlacementSample
        from isaaclab_arena.utils.pose import Pose

        env_id_list = env_ids.tolist()
        assert num_samples == len(env_id_list)
        self.calls.append(env_id_list)
        samples = []
        for env_id in env_id_list:
            n = self._num_drawn.get(env_id, 0)
            self._num_drawn[env_id] = n + 1
            poses = {}
            for k, scene_key in enumerate(self.scene_keys):
                poses[scene_key] = Pose(
                    position_xyz=(float(env_id), float(k), float(n)), rotation_xyzw=(0.0, 0.0, 0.0, 1.0)
                )
            samples.append(PlacementSample(layout_id=f"layout_{env_id}_{n}", poses=poses))
        return samples


def _pose(x: float, y: float, z: float) -> torch.Tensor:
    """Return the pose at ``(x, y, z)`` with the identity rotation, as ``(x, y, z, qx, qy, qz, qw)``."""
    return torch.tensor([x, y, z, 0.0, 0.0, 0.0, 1.0])


def _state(num_roots: int = 1) -> dict:
    """Return the placement event's state and cache in three worlds, before any layout is buffered."""
    from isaaclab_arena.mdp2.placement import LAYOUT_BUFFER_CAPACITY

    return {"layouts": torch.zeros(3, LAYOUT_BUFFER_CAPACITY, 7 * num_roots), "cursor": torch.zeros(3), "cache": {}}


def _fields() -> dict[str, torch.Tensor]:
    """Return the root pose and velocity fields of scene root ``box`` in three worlds, set to sentinel values."""
    return {"pose_0": torch.full((3, 7), -1.0), "vel_0": torch.full((3, 6), 5.0)}


def test_layout_placement_writes_the_next_layout_of_the_reset_worlds():
    """Reset worlds get their next layout, moved to their origin, and zero velocity; other worlds keep theirs."""
    from isaaclab_arena.mdp2.placement import LayoutPlacement

    sampler = _FakeSampler()
    fields, state = _fields(), _state()
    LayoutPlacement(sampler, ["box"])(mask=torch.tensor([True, False, True]), env_origins=ORIGINS, **state, **fields)

    # An eager call first fills every world's buffer, one layout per world in each round.
    assert sampler.calls == [[0, 1, 2]] * 4
    torch.testing.assert_close(fields["pose_0"][0], _pose(0.0, 0.0, 0.0))
    torch.testing.assert_close(fields["pose_0"][2], _pose(22.0, 0.0, 0.0))
    torch.testing.assert_close(fields["pose_0"][1], torch.full((7,), -1.0))
    torch.testing.assert_close(fields["vel_0"][[0, 2]], torch.zeros(2, 6))
    torch.testing.assert_close(fields["vel_0"][1], torch.full((6,), 5.0))
    torch.testing.assert_close(state["cursor"], torch.tensor([1.0, 0.0, 1.0]))


def test_layout_placement_writes_each_scene_root_to_its_own_output():
    """Each scene root's pose goes to the output of its index."""
    from isaaclab_arena.mdp2.placement import LayoutPlacement

    sampler = _FakeSampler(("box", "mug"))
    fields = _fields() | {"pose_1": torch.full((3, 7), -1.0), "vel_1": torch.full((3, 6), 5.0)}
    state = _state(num_roots=2)
    LayoutPlacement(sampler, ["box", "mug"])(
        mask=torch.tensor([False, True, False]), env_origins=ORIGINS, **state, **fields
    )

    torch.testing.assert_close(fields["pose_0"][1], _pose(11.0, 0.0, 0.0))
    torch.testing.assert_close(fields["pose_1"][1], _pose(11.0, 1.0, 0.0))
    torch.testing.assert_close(fields["vel_1"][1], torch.zeros(6))
    torch.testing.assert_close(fields["pose_1"][[0, 2]], torch.full((2, 7), -1.0))


def test_layout_placement_writes_nothing_without_reset_worlds():
    """A reset of no world writes no field and takes no layout from the buffers."""
    from isaaclab_arena.mdp2.placement import LayoutPlacement

    fields, state = _fields(), _state()
    LayoutPlacement(_FakeSampler(), ["box"])(
        mask=torch.zeros(3, dtype=torch.bool), env_origins=ORIGINS, **state, **fields
    )

    torch.testing.assert_close(fields["pose_0"], torch.full((3, 7), -1.0))
    torch.testing.assert_close(state["cursor"], torch.zeros(3))


def test_reserve_reset_tops_up_only_the_taken_layouts_once_a_world_could_run_out():
    """The buffers last four resets; the top-up after them replaces only the layouts that the worlds took."""
    from isaaclab_arena.mdp2.placement import LayoutPlacement

    sampler = _FakeSampler()
    state = _state()
    placement = LayoutPlacement(sampler, ["box"])
    placement(mask=torch.tensor([True, False, False]), env_origins=ORIGINS, **state, **_fields())
    for _ in range(3):
        placement.reserve_reset(**state)
    assert len(sampler.calls) == 4

    placement.reserve_reset(**state)

    assert sampler.calls[4:] == [[0]]
    # World 0's fifth layout takes the slot of the first, which it used.
    torch.testing.assert_close(state["layouts"][0, 0], _pose(0.0, 0.0, 4.0))


class _BoxScene:
    """MDP2 scene data of three worlds at ``ORIGINS``, each with a scene root ``box`` at rest at the origin."""

    def __init__(self) -> None:
        import warp as wp
        from isaaclab.utils.warp import ProxyArray
        from isaaclab_experimental import mdp2

        root_fields = {
            "root_link_pose_w": mdp2.FieldSchema((), wp.transformf, writable=True),
            "root_com_vel_w": mdp2.FieldSchema((), wp.spatial_vectorf, writable=True),
        }
        scene_fields = {"env_origins": mdp2.FieldSchema((), wp.vec3f, writable=True)}
        entities = {
            "box": mdp2.EntitySchema(names={}, fields=root_fields),
            "scene": mdp2.EntitySchema(names={}, fields=scene_fields),
        }
        self.schema = mdp2.SceneSchema(num_worlds=3, step_dt=0.02, entities=entities)
        self._origins = ORIGINS.to(DEVICE)
        self._data = {
            "box": {
                "root_link_pose_w": ProxyArray(wp.zeros(3, dtype=wp.transformf, device=DEVICE)),
                "root_com_vel_w": ProxyArray(wp.zeros(3, dtype=wp.spatial_vectorf, device=DEVICE)),
            },
            "scene": {"env_origins": ProxyArray(wp.from_torch(self._origins, dtype=wp.vec3f))},
        }

    def data(self, entity: str, field: str):
        """Return the data of an entity's field."""
        return self._data[entity][field]

    def entity(self, name: str) -> "_BoxScene":
        """Return the scene object of an entity: the scene itself."""
        return self

    def commit(self, mask, fields) -> None:
        """Commit nothing: the fields are the simulation state."""


def _run_resets(masks: list[list[bool]], backend: str, capture: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Reset the worlds that each mask selects, each reset after the step's host stage, and return the box's root
    pose and velocity after each reset."""
    import warp as wp
    from isaaclab.utils.warp import ProxyArray
    from isaaclab_experimental import mdp2

    from isaaclab_arena.mdp2.placement import LAYOUT_EVENT_NAME, make_layout_event, top_up_layouts

    scene = _BoxScene()
    task = mdp2.TaskCfg(events={LAYOUT_EVENT_NAME: make_layout_event(_FakeSampler())})
    builder = mdp2.MDPBuilder(scene.schema)
    builder.add_task(task)
    mdp = builder.finalize(device=DEVICE, backend=backend)
    assert mdp.is_fully_capturable
    state = mdp.state(scene)
    mask = ProxyArray(wp.zeros(3, dtype=wp.bool, device=DEVICE))
    captured = None
    if capture:
        actions = ProxyArray(wp.zeros((3, mdp.action_dim), dtype=wp.float32, device=DEVICE))
        # Capture on a stream of its own, as Isaac Lab's Newton backend does: a capture on Warp's blocking default
        # stream fails when Kit, which earlier tests may have started, copies on the legacy stream meanwhile. The
        # graphs still replay on Warp's default stream.
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.Stream(device=DEVICE))):
            captured = mdp2.CapturedMDP(mdp, state, mdp.transition(), actions, mask)
    env = SimpleNamespace(cfg=SimpleNamespace(task=task), mdp=mdp, state=state)
    pose = scene.data("box", "root_link_pose_w").torch
    velocity = scene.data("box", "root_com_vel_w").torch
    poses, velocities = [], []
    for reset in masks:
        top_up_layouts(env)
        mask.torch.copy_(torch.tensor(reset, device=DEVICE))
        velocity.fill_(5.0)
        if captured is None:
            mdp2.reset(mdp, state, mask)
        else:
            captured.reset()
        poses.append(pose.cpu())
        velocities.append(velocity.cpu())
    return torch.stack(poses), torch.stack(velocities)


@pytest.mark.parametrize("backend", ["torch", "warp"])
def test_layout_event_gives_each_world_its_layouts_in_order_also_in_cuda_graphs(backend):
    """The event is capturable, and eager and replayed resets give each world its layouts in the sampler's order."""
    # World 0 resets in every step of the second four, which takes all four layouts of its buffer.
    masks = [
        [True, True, True],
        [True, False, False],
        [False, False, False],
        [True, False, True],
        [True, True, False],
        [True, False, False],
        [True, False, True],
        [True, True, False],
        [True, True, True],
        [True, False, False],
    ]
    # World w's n-th layout places the box at (w, 0, n) from its origin (10 w, 0, 0).
    expected_pose = torch.zeros(3, 7)
    num_resets = [0, 0, 0]
    expected_poses, expected_velocities = [], []
    for reset in masks:
        expected_velocity = torch.full((3, 6), 5.0)
        for world in range(3):
            if reset[world]:
                expected_pose[world] = _pose(11.0 * world, 0.0, float(num_resets[world]))
                expected_velocity[world] = 0.0
                num_resets[world] += 1
        expected_poses.append(expected_pose.clone())
        expected_velocities.append(expected_velocity)

    for capture in CAPTURES:
        poses, velocities = _run_resets(masks, backend, capture)

        assert torch.equal(poses, torch.stack(expected_poses)), capture
        assert torch.equal(velocities, torch.stack(expected_velocities)), capture


def test_get_placement_sampler_finds_the_sampler_of_an_mdp2_env():
    """The placement accessors reach an MDP2 env's sampler through its placement event, which an env may not have."""
    from isaaclab_experimental.mdp2 import Term

    from isaaclab_arena.mdp2.placement import LAYOUT_EVENT_NAME, LayoutPlacement
    from isaaclab_arena.relations.runtime.placement_events import get_placement_sampler

    sampler = _FakeSampler()
    event = SimpleNamespace(term=Term(torch=LayoutPlacement(sampler, ["box"])))
    placing_env = SimpleNamespace(
        unwrapped=SimpleNamespace(cfg=SimpleNamespace(task=SimpleNamespace(events={LAYOUT_EVENT_NAME: event})))
    )
    other_env = SimpleNamespace(unwrapped=SimpleNamespace(cfg=SimpleNamespace(task=SimpleNamespace(events={}))))

    assert get_placement_sampler(placing_env) is sampler
    assert get_placement_sampler(other_env) is None
