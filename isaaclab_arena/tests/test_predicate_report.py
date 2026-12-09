# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from isaaclab_arena.visualization.predicate_report import build_predicate_report


@pytest.fixture
def report_inputs(tmp_path):
    evaluation = tmp_path / "eval"
    evaluation.mkdir()
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    episodes = []
    rows = []
    for rebuild, steps in enumerate(([4, 2], [], None)):
        key = {"run": "cube", "rebuild_index": rebuild, "env_id": 0, "episode_in_env": 0}
        filename = f"wrist-{rebuild}.mp4"
        (evaluation / filename).write_bytes(b"source camera")
        episodes.append(
            dict(
                key,
                success=rebuild == 0,
                episode_length=4,
                control_step_dt=0.05,
                videos={"wrist": filename},
                video_fps={"wrist": 12.0},
                video_frames={"wrist": 3},
            )
        )
        rows.append(dict(key, steps=steps, note="Missing pose" if steps is None else ""))
    inventory = {"experiment_name": "test", "episodes": episodes}
    predicate = {
        "name": "tip",
        "description": "</script><unsafe>",
        "validation": "One reviewed tip.",
        "episodes": list(reversed(rows)),
    }
    scores = {"experiment_name": "test", "source": "original_recorded_states", "predicates": [predicate]}
    (analysis / "inventory.json").write_text(json.dumps(inventory))
    (analysis / "predicate_scores.json").write_text(json.dumps(scores))
    return evaluation, analysis


def test_report_joins_by_rebuild_and_links_original_camera(report_inputs):
    evaluation, analysis = report_inputs
    path = build_predicate_report(evaluation, analysis)
    page = path.read_text()
    assert "</script><unsafe>" not in page
    payload = page.split('<script id="predicate-data" type="application/json">', 1)[1].split("</script>", 1)[0]
    data = json.loads(payload)
    assert data["predicates"]["tip"]["validation"] == "One reviewed tip."
    episodes = data["episodes"]
    assert [row["id"] for row in episodes] == ["cube/0/0/0", "cube/1/0/0", "cube/2/0/0"]
    assert [row["scores"]["tip"]["steps"] for row in episodes] == [[2, 4], [], None]
    assert episodes[0]["length"] == 4 and episodes[0]["cameras"][0]["frames"] == 3
    assert episodes[0]["cameras"][0]["fps"] == 12 and episodes[0]["dt"] == 0.05
    for index, row in enumerate(episodes):
        assert (path.parent / row["cameras"][0]["url"]).resolve() == evaluation / f"wrist-{index}.mp4"


@pytest.mark.parametrize("problem", ["replay", "duplicate", "missing", "bad_step", "video_outside_evaluation"])
def test_report_rejects_mismatched_evidence(report_inputs, problem):
    evaluation, analysis = report_inputs
    scores_path = analysis / "predicate_scores.json"
    scores = json.loads(scores_path.read_text())
    rows = scores["predicates"][0]["episodes"]
    if problem == "replay":
        scores["source"] = "action_replay"
    elif problem == "duplicate":
        rows.append(rows[0])
    elif problem == "missing":
        rows.pop()
    elif problem == "bad_step":
        rows[0]["steps"] = [5]
    else:
        inventory_path = analysis / "inventory.json"
        inventory = json.loads(inventory_path.read_text())
        (analysis / "unrelated.mp4").write_bytes(b"outside")
        inventory["episodes"][0]["videos"]["wrist"] = "../analysis/unrelated.mp4"
        inventory_path.write_text(json.dumps(inventory))
    scores_path.write_text(json.dumps(scores))
    with pytest.raises(AssertionError):
        build_predicate_report(evaluation, analysis)
    assert not list(analysis.glob("predicate_report-*"))
