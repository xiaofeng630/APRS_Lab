"""Build an offline review page for HOS tasks with different completion outcomes."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from os.path import relpath
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np
from PIL import Image

from data_builder.aprs_search import REVISIT_DEG, close_pose
from data_builder.dog_overlay import file_hash
from data_builder.teacher import lock_directory
from memory.projection import erp_to_perspective
from tools.aprs_annotator.session import atomic_write, png, write_json

from .dog_rollout import read_json
from .hos_rollout import CR_STEP_LIMIT, VIEWS, load_boxes, review_track, search_completed, write_page

REASONS = {
    "small_target_missed": "目标入框但表观尺寸过小，疑似漏识别",
    "small_fov_scale_helped": "小 FOV 放大目标，疑似有助识别",
    "small_fov_context_missing": "小 FOV 场景线索不足，疑似影响搜索方向",
    "large_fov_context_helped": "大 FOV 场景线索疑似帮助定位",
    "repeated_views": "反复转动或重访朝向",
    "premature_stop": "未找到目标却提前 STOP",
    "other": "其他原因",
}
GROUPS = ("only_small", "only_large")


def pose_revisits(observations):
    poses = [(o["yaw"], o["pitch"]) for o in observations]
    return sum(any(close_pose(pose, earlier) for earlier in poses[:i]) for i, pose in enumerate(poses))


def render_pose(output, panorama, panorama_sha, camera, yaw, pitch):
    hfov, vfov, (width, height) = camera
    identity = json.dumps([panorama_sha, hfov, vfov, width, height, yaw % 360, pitch])
    name = sha256(identity.encode()).hexdigest() + ".png"
    path = output / "matched" / name
    if not path.is_file():
        rgb, _, _ = erp_to_perspective(panorama, yaw, pitch, width, height, hfov, vfov)
        atomic_write(path, png(rgb))
    return path.relative_to(output).as_posix()


def saved_tracks(source, plan):
    if set(plan["models"]) != set(VIEWS):
        raise ValueError("Expected both HOS FOV models in the saved run")
    tracks = {model: {} for model in VIEWS}
    for name in plan["tasks"]:
        for model in VIEWS:
            path = source / model / name / "trajectory.json"
            doc = read_json(path)
            if doc["task_id"] != name or not doc["observations"]:
                raise ValueError(f"Invalid saved trajectory: {path}")
            tracks[model][name] = doc
    return tracks


def build(source, output):
    manifest = source / "manifest.json"
    plan = read_json(manifest)
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Use a separate case output directory, outside the saved run")
    tracks = saved_tracks(source, plan)
    annotations, boxes = load_boxes(source / "targets.json", plan["tasks"])
    cases, tasks = {}, {}
    selected = {model: {} for model in VIEWS}
    groups = {group: Counter() for group in GROUPS}
    signature = sha256(manifest.read_bytes())
    cameras = plan["cameras"]
    prefix = quote(relpath(source, output)) + "/"
    cv2.setNumThreads(1)

    with lock_directory(output):
        if (output / "manifest.json").exists():
            raise ValueError("The case output directory is already used by a rollout")
        (output / "matched").mkdir(exist_ok=True)
        for name, task in plan["tasks"].items():
            docs = {model: tracks[model][name] for model in VIEWS}
            winners = [model for model, doc in docs.items() if search_completed(doc)]
            if len(winners) != 1:
                continue
            winner, = winners
            loser, = (model for model in VIEWS if model != winner)
            group = "only_small" if winner == "exp006" else "only_large"
            sha = task["panorama"]["sha256"]
            pano_path = Path("panoramas") / f"{sha}.jpg"
            if file_hash(source / pano_path) != sha:
                raise ValueError(f"Saved panorama differs from the manifest: {pano_path}")
            with Image.open(source / pano_path) as image:
                panorama = np.asarray(image.convert("RGB"))

            matched, poses, revisits = {}, {}, {}
            for model, doc in docs.items():
                review_track(doc, cameras[model], boxes.get(name))
                signature.update(bytes.fromhex(file_hash(source / model / name / "trajectory.json")))
                selected[model][name] = doc
                revisits[model] = pose_revisits(doc["observations"])
                poses[model] = []
                for frame in doc["observations"]:
                    yaw, pitch = frame["yaw"], frame["pitch"]
                    key = (yaw % 360, pitch)
                    if key not in matched:
                        matched[key] = {
                            tag: render_pose(output, panorama, sha, camera, yaw, pitch)
                            for tag, camera in cameras.items()
                        }
                    poses[model].append({"yaw": yaw, "pitch": pitch, "images": matched[key]})
                    for kind in ("rgb", "egosphere"):
                        path = source / frame[kind]
                        if not path.is_file() or not path.resolve().is_relative_to(source):
                            raise ValueError(f"Invalid saved frame: {path}")
                        frame[kind] = prefix + quote(frame[kind])

            tasks[name] = {**task, "review_image": prefix + pano_path.as_posix()}
            cases[name] = {"group": group, "winner": winner, "loser": loser, "revisits": revisits, "poses": poses}
            totals = groups[group]
            totals["tasks"] += 1
            totals["failed_with_revisit"] += revisits[loser] > 0
            totals["completed_with_revisit"] += revisits[winner] > 0
            totals[docs[loser]["end_reason"]] += 1
            if "vending machine" in task["instruction"].casefold():
                totals["vending_tasks"] += 1
                totals["vending_failed_with_revisit"] += revisits[loser] > 0

        if not cases:
            raise ValueError("No paired tasks have different completion outcomes")
        report = {
            "cr_step_limit": CR_STEP_LIMIT, "revisit_degrees_per_axis": REVISIT_DEG,
            "groups": groups,
            "cases": {
                name: {key: value for key, value in case.items() if key != "poses"}
                for name, case in cases.items()
            },
        }
        view = {
            "tasks": tasks, "tracks": selected, "cameras": cameras,
            "annotations": {name: annotations[name] for name in cases if name in annotations},
            "report": report, "case_analysis": {"cases": cases, "reasons": REASONS, "id": signature.hexdigest()},
        }
        workspace = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
        script = Path(__file__).with_suffix(".js").read_text(encoding="utf-8")
        fragments = {
            "<!-- CASE_FILTER -->": '<label>分组 <select id="case-group"></select></label>',
            "<!-- CASE_NAVIGATION -->": (
                '<button type="button" id="previous-case">上一任务</button>'
                '<button type="button" id="next-case">下一任务</button>'
            ),
            "<!-- CASE_WORKSPACE -->": workspace,
            "// CASE_ANALYSIS_SCRIPT": script,
        }
        write_page(output, view, "HOS 双 FOV 分歧案例审核", fragments)
        write_json(output / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Saved rollout directory")
    parser.add_argument("--output", type=Path, help="Defaults to a sibling directory named <source>-cases")
    args = parser.parse_args()
    source = args.source.resolve()
    output = (args.output or source.with_name(source.name + "-cases")).resolve()
    try:
        build(source, output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(output / "index.html")


if __name__ == "__main__":
    main()
