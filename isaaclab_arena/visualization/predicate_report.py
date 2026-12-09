# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build an interactive HTML report from failure predicates scored on original Arena recordings."""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import tempfile
from pathlib import Path

from isaaclab_arena.visualization.report_render import render_page


def _episode_key(row: dict) -> tuple:
    return row["run"], row["rebuild_index"], row["env_id"], row["episode_in_env"]


def build_predicate_report(evaluation_dir: Path, analysis_dir: Path) -> Path:
    """Join the inventory and original-state scores and write a fresh report under the analysis directory."""
    evaluation_dir = evaluation_dir.resolve()
    analysis_dir = analysis_dir.resolve()
    assert not analysis_dir.is_relative_to(evaluation_dir), "Keep report outputs outside the evaluation"
    inventory = json.loads((analysis_dir / "inventory.json").read_text())
    scores = json.loads((analysis_dir / "predicate_scores.json").read_text())
    assert scores["source"] == "original_recorded_states", "Only original-state scores align with these camera videos"
    assert scores["experiment_name"] == inventory["experiment_name"], "Scores and inventory name different experiments"

    episodes = {}
    media = []
    for row in inventory["episodes"]:
        key = _episode_key(row)
        assert key not in episodes, f"Duplicate inventory episode {key}"
        assert type(row["success"]) is bool and row["episode_length"] >= 1, f"Invalid outcome or length for {key}"
        cameras = []
        for camera, relative_path in row["videos"].items():
            path = (evaluation_dir / relative_path).resolve()
            assert (
                path.is_relative_to(evaluation_dir) and path.suffix.lower() == ".mp4" and path.is_file()
            ), f"Expected original evaluation MP4 for {key}, {camera}: {relative_path}"
            fps = row["video_fps"].get(camera)
            frames = row["video_frames"].get(camera)
            assert (
                fps and math.isfinite(fps) and fps > 0 and type(frames) is int and frames > 0
            ), f"Missing frame timing for {key}, {camera}. Refresh inventory.json."
            link = f"media/{len(media)}.mp4"
            media.append((link, path))
            cameras.append({"name": camera, "url": link, "fps": fps, "frames": frames})
        episodes[key] = {
            "id": "/".join(str(part) for part in key),
            "label": f"{key[0]} · rebuild {key[1]} · env {key[2]} · episode {key[3]}",
            "success": row["success"],
            "length": row["episode_length"],
            "dt": row.get("control_step_dt"),
            "cameras": cameras,
            "scores": {},
        }

    definitions = {}
    for predicate in scores["predicates"]:
        name = predicate["name"]
        assert isinstance(name, str) and name and name not in definitions, f"Invalid or duplicate predicate {name!r}"
        definitions[name] = {"description": predicate["description"], "validation": predicate.get("validation", "")}
        seen = set()
        for row in predicate["episodes"]:
            key = _episode_key(row)
            assert key in episodes and key not in seen, f"Unknown or duplicate episode for {name}: {key}"
            seen.add(key)
            steps = row["steps"]
            note = row.get("note", "")
            if steps is None:
                assert note, f"Explain why {key} could not be scored for {name}"
            else:
                assert isinstance(steps, list) and all(
                    type(step) is int and 1 <= step <= episodes[key]["length"] for step in steps
                ), f"Invalid control step for {name} in {key}"
                assert len(set(steps)) == len(steps), f"Duplicate firing steps for {name} in {key}"
                steps = sorted(steps)
            episodes[key]["scores"][name] = {"steps": steps, "note": note}
        assert seen == episodes.keys(), f"Missing episode scores for {name}: {episodes.keys() - seen}"

    title = "Failure predicate report"
    payload = {"episodes": list(episodes.values()), "predicates": definitions}
    # Escaping '<' keeps user-supplied labels and notes inside the JSON script element.
    data = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    body = Path(__file__).with_name("predicate_report_view.html").read_text(encoding="utf-8")
    page = render_page(
        title=title,
        heading=title,
        breadcrumb=f'Isaac Lab-Arena <span class="sep">/</span> {html.escape(inventory["experiment_name"])}',
        summary=f"{len(episodes)} episodes · {len(definitions)} predicates · Original recorded states",
        content=body.replace("__PREDICATE_REPORT_DATA__", data),
    )
    report_dir = Path(tempfile.mkdtemp(prefix="predicate_report-", dir=analysis_dir))
    (report_dir / "media").mkdir()
    for link, source in media:
        destination = report_dir / link
        destination.symlink_to(os.path.relpath(source, destination.parent))
    output = report_dir / "index.html"
    output.write_text(page, encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", required=True, type=Path, help="Original completed evaluation with camera MP4s")
    parser.add_argument(
        "--analysis", required=True, type=Path, help="Directory with inventory.json and predicate_scores.json"
    )
    args = parser.parse_args()
    print(build_predicate_report(args.evaluation, args.analysis))


if __name__ == "__main__":
    main()
