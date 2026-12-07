# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Drive Arena and MDP2 in separate runtimes with identical batched predicate streams."""

import argparse
import itertools
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace


def patterns(keys, length):
    # Each world represents one complete input trace. Rows are control steps.
    width = len(keys)
    steps = itertools.product((0, 1), repeat=width)
    return list(itertools.product(steps, repeat=length))


def criterion(name, *chains, mode="all", k=None, weight=1):
    return dict(name=name, chains=chains, mode=mode, k=k, weight=weight)


def cases():
    a, b, c, d = ((key, 1, 1) for key in "abcd")
    x, y = criterion("x", [a]), criterion("y", [b])
    two = patterns("ab", 4)
    three = patterns("abc", 3)
    yield "ordered_holds", "ab", [criterion("x", [("a", 2, 1), ("b", 2, 3)])], False, None, two
    yield "parallel_holds", "ab", [criterion("x", [("a", 2, 1)], [("b", 2, 1)])], False, None, two
    yield "simultaneous_hold", "ab", [criterion("x", [("both", 2, 1)])], False, None, two
    yield "any", "abc", [criterion("x", [a, b], [c], mode="any")], False, None, three
    yield "two_of_three", "abc", [criterion("x", [a], [b], [c], mode="choose", k=2)], False, None, three
    yield "weighted_criteria", "abc", [
        criterion("x", [("a", 1, 1), ("b", 1, 3)], weight=0.75),
        criterion("y", [c], weight=0.25),
    ], False, None, three
    yield "seq", "ab", [x, y], True, None, two
    for order in (False, True):
        for desired in itertools.product((True, False, None), repeat=2):
            if desired == (None, None):
                continue  # Arena requires at least one participating subtask.
            yield f"final_{'seq' if order else 'parallel'}_{desired[0]}_{desired[1]}", "ab", [x, y], order, desired, two
    # An OR of a single predicate and a two-stage alternative, then a final operation.
    choice = criterion("x", [a], [b, c], mode="any")
    finish = criterion("y", [d])
    traces = [[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 1]]]
    yield "frozen_alternative", "abcd", [choice, finish], True, [True, True], traces
    yield "frozen_parallel_alternative", "abcd", [choice, finish], False, [True, True], traces


def read_signal(env, name):
    if name == "both":
        return env.signals.all(dim=1)
    return env.signals[:, env.keys.index(name)]


def arena_case(keys, criteria, ordered, desired, traces):
    import torch

    from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
    from isaaclab_arena.progress_tracking.progress_tracker import ProgressTracker
    from isaaclab_arena.tasks.predicates.temporal import TrueForConsecutiveStepsCfg

    tensor = torch.tensor(traces, dtype=torch.bool)
    env = SimpleNamespace(num_envs=len(traces), device="cpu", keys=keys)
    configs = []
    for index, spec in enumerate(criteria):
        chains = {}
        for branch, chain in enumerate(spec["chains"]):
            items = []
            for name, hold, weight in chain:
                predicate = partial(read_signal, name=name)
                if hold > 1:
                    predicate = TrueForConsecutiveStepsCfg(predicate, required_steps=hold)
                items.append((predicate, weight))
            chains[f"branch{branch}"] = items
        configs.append(
            CompletionCriteria(
                name=spec["name"],
                predicate_sequences=chains,
                logical=spec["mode"],
                K=spec["k"],
                score=spec["weight"],
                parent_subtask_idx=index,
            )
        )
    tracker = ProgressTracker(
        configs, len(traces), "cpu", env=env, subtasks_are_sequential=ordered, desired_subtask_success_state=desired
    )
    out = []
    for index in range(tensor.shape[1]):
        env.signals = tensor[:, index]
        tracker.step(env, torch.full((len(traces),), index + 1))
        out.append(dict(done=tracker.is_complete().tolist(), score=[s.overall_score for s in tracker.get_state()]))
    return out


def lab_case(keys, criteria, ordered, desired, traces):
    import torch
    from dataclasses import replace

    from test_mdp2 import above, mdp2, run_progress

    parts = {}
    for index, spec in enumerate(criteria):
        branches = {}
        for branch, chain in enumerate(spec["chains"]):
            nodes = [
                mdp2.Milestone(getattr(mdp2.quantities, key), hold=hold, score=weight) for key, hold, weight in chain
            ]
            branches[f"branch{branch}"] = (
                nodes[0] if len(nodes) == 1 else mdp2.sequence(**{f"p{i}": v for i, v in enumerate(nodes)})
            )
        required = {"all": None, "any": 1, "choose": spec["k"]}[spec["mode"]]
        criterion_task = (
            next(iter(branches.values())) if len(branches) == 1 else mdp2.compose(require=required, **branches)
        )
        parts[spec["name"]] = replace(
            criterion_task, score=spec["weight"], final=None if desired is None else desired[index]
        )
    core = mdp2.sequence(**parts) if ordered else mdp2.compose(**parts)
    base = mdp2.TaskCfg(quantities=above(*keys))
    if any(key == "both" for spec in criteria for chain in spec["chains"] for key, _, _ in chain):
        base.quantities["both"] = mdp2.Quantity(
            mdp2.Term(torch=lambda a, b: a * b), inputs={"a": mdp2.quantities.a, "b": mdp2.quantities.b}
        )
    if desired is not None:
        # Check whether an ordinary termination reading child progress fixes the simple final-state cases.
        fields = {}
        for spec, flag in zip(criteria, desired):
            if flag is not None:
                name = spec["name"]
                fields[name + "_done"] = mdp2.progress_field(name, "done")
                fields[name + "_holding"] = mdp2.progress_field(name, "holding")

        def live(**args):
            checks = []
            for spec, flag in zip(criteria, desired, strict=True):
                if flag is not None:
                    name = spec["name"]
                    checks.append(args[name + "_done"].bool() & (args[name + "_holding"].bool() == flag))
            return torch.stack(checks).all(dim=0)

        base.terminations["success"] = mdp2.Termination(mdp2.Term(torch=live), inputs=fields)
    task = mdp2.compose(base, core)
    _, _, history = run_progress(task, list(zip(*traces)), "warp", False, num_worlds=len(traces), joints=tuple(keys))
    return [
        dict(done=s["done"].tolist(), score=s["score"].tolist(), explicit=s["terminated"].tolist()) for s in history
    ]


def first_success(values):
    return next((step for step, success in enumerate(values, 1) if success), None)


def compare(arena_file, lab_file):
    """Count traces where the first success, live success, or partial score differs."""
    arena = json.loads(arena_file.read_text())
    lab = json.loads(lab_file.read_text())
    print("case | traces | first success differs | live differs | score differs | explicit live differs")
    for name, _, _, _, desired, traces in cases():
        first = live = score = explicit = 0
        for world in range(len(traces)):
            expected = [step["done"][world] for step in arena[name]]
            observed = [step["done"][world] for step in lab[name]]
            first += first_success(expected) != first_success(observed)
            live += expected != observed
            score += any(
                abs(a["score"][world] - b["score"][world]) > 1e-6 for a, b in zip(arena[name], lab[name], strict=True)
            )
            if desired is not None:
                explicit += expected != [step["explicit"][world] for step in lab[name]]
        print(name, len(traces), first, live, score, explicit if desired is not None else "-", sep=" | ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="engine", required=True)
    for engine in ("arena", "lab"):
        commands.add_parser(engine).add_argument("output", type=Path)
    report = commands.add_parser("compare")
    report.add_argument("arena_file", type=Path)
    report.add_argument("lab_file", type=Path)
    args = parser.parse_args()
    if args.engine == "compare":
        compare(args.arena_file, args.lab_file)
        return
    engine = arena_case if args.engine == "arena" else lab_case
    results = {}
    for name, keys, criteria, ordered, desired, traces in cases():
        results[name] = engine(keys, criteria, ordered, desired, traces)
    args.output.write_text(json.dumps(results))


if __name__ == "__main__":
    main()
