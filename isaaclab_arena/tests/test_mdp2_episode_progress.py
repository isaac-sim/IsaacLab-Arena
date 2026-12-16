# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Translate live Lab progress into Arena's episode records on a small CPU task."""

import io
import json
from types import SimpleNamespace

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_progress(simulation_app, steps):
    import warp as wp
    from isaaclab.utils.warp import ProxyArray
    from isaaclab_experimental import mdp2

    from isaaclab_arena.mdp2.evaluation import MDP2EpisodeState

    # Script the inputs to Lab's actual progress tracker. Contact on step 2 is
    # interrupted, then held continuously from step 4. Bumps never count toward success.
    def quantity(condition):
        return mdp2.Quantity(mdp2.Term(torch=condition), inputs={"step": mdp2.episode_length})

    task = mdp2.compose(
        mdp2.TaskCfg(
            quantities={
                "lift": quantity(lambda step: (step == 1).float()),
                "contact": quantity(lambda step: ((step == 2) | (step >= 4)).float()),
                "bump": quantity(lambda step: (step % 2 == 0).float()),
            },
            terminations={"limit": mdp2.TimeLimit(episode_length_s=float(steps))},
        ),
        move=mdp2.sequence(
            lifted=mdp2.Milestone(mdp2.quantities.lift),
            placed=mdp2.Milestone(mdp2.quantities.contact, hold=3),
        ),
        touched=mdp2.Milestone(mdp2.quantities.contact, tracked=True),
        bumps=mdp2.Milestone(mdp2.quantities.bump, tracked=True, repeat=True),
    )
    schema = mdp2.SceneSchema(num_worlds=1, step_dt=1.0, entities={})
    builder = mdp2.MDPBuilder(schema)
    builder.add_task(task)
    mdp = builder.finalize(diagnostics=True)
    state = mdp.state(SimpleNamespace(schema=schema))
    transition = mdp.transition()
    lab = SimpleNamespace(
        cfg=SimpleNamespace(task=task, seed=42, episode_budget=None),
        mdp=mdp,
        state=state,
        transition=transition,
        device="cpu",
        num_envs=1,
        episode_length_buf=state.episode_length.torch,
        step_dt=1.0,
        max_episode_length=steps,
    )
    log = io.StringIO()
    episodes = MDP2EpisodeState(lab, SimpleNamespace(name="move"), None, None, None, None, log)
    mask = ProxyArray(wp.ones(1, dtype=wp.bool, device="cpu"))
    mdp2.reset(mdp, state, mask)
    for _ in range(2):
        for _ in range(steps):
            mdp2.evaluate(mdp, state, transition)
            episodes.before_reset(lab)
            mdp2.reset(mdp, state, transition.done)
            episodes.after_step(transition.terminated.torch, transition.truncated.torch)

    rows = [json.loads(line) for line in log.getvalue().splitlines()]
    assert [row["episode_in_env"] for row in rows] == [0, 1]
    for row in rows:
        progress = row["progress"]
        assert row["termination_reasons"] == ["limit"]
        assert set(progress["criteria_by_name"]) == {"move"}
        assert progress["tracked_event_names"] == ["bumps", "touched"]
        assert progress["tracked_events"] == [
            {"name": "bumps", "step": 2},
            {"name": "touched", "step": 2},
        ] + [{"name": "bumps", "step": step} for step in (4, 6) if step <= steps]
        completed = steps == 6
        assert progress["all_complete"] is completed
        assert progress["overall_score"] == (1.0 if completed else 0.5)
        assert [event["step"] for event in progress["events"]] == ([1, 6] if completed else [1])
        criterion = progress["criteria_by_name"]["move"]
        assert criterion["active_predicates"]["default_sequence"] == (None if completed else "placed")
        (hold,) = progress["consecutive_step_summary"]
        assert hold["status"] == ("completed" if completed else "active")
        assert hold["consecutive_steps"] == steps - 3
    return True


@pytest.mark.parametrize("steps", [3, 5, 6], ids=["interrupted-hold", "partial-hold", "complete"])
def test_mdp2_reports_progress_and_tracked_events_before_reset(steps):
    assert run_function_with_persistent_simulation_app(_test_progress, steps=steps)


def _test_reserved_quantity(simulation_app, name):
    from isaaclab_experimental import mdp2

    from isaaclab_arena.mdp2.evaluation import MDP2EpisodeState

    # A quantity recording the length of an object must never replace the episode length.
    quantity = mdp2.Quantity(
        mdp2.Term(torch=lambda step: step.float() * 0.1), inputs={"step": mdp2.episode_length}, record=True
    )
    task = mdp2.TaskCfg(quantities={name: quantity})
    builder = mdp2.MDPBuilder(mdp2.SceneSchema(num_worlds=1, step_dt=1.0, entities={}))
    builder.add_task(task)
    lab = SimpleNamespace(
        cfg=SimpleNamespace(task=task, episode_budget=None), mdp=builder.finalize(), device="cpu", num_envs=1
    )
    with pytest.raises(AssertionError, match=f"Recorded quantity '{name}'"):
        MDP2EpisodeState(lab, SimpleNamespace(name="run"), None, None, None, None, io.StringIO())
    return True


@pytest.mark.parametrize("name", ["length", "episode", "world"])
def test_recorded_quantity_cannot_replace_an_episode_field(name):
    assert run_function_with_persistent_simulation_app(_test_reserved_quantity, name=name)
