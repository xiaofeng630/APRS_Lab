"""Append published human SmallFOV annotations to a frozen training snapshot."""

import argparse
import fcntl
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from PIL import Image

from camera.hikvision import pan_delta
from data_builder.aprs_small_fov_rl import panorama_hashes, sft_index
from data_builder.aprs_small_fov_test import sha
from tools.aprs_annotator.geometry import box_visibility
from tools.aprs_annotator.session import write_json
from tools.aprs_annotator.small_fov_catalog import (
    CAMERA, DATASET, OUTPUT as ANNOTATIONS, STEP, STOP_THRESHOLD, action_space,
)
from tools.aprs_annotator.small_fov_session import SYSTEM, read_json, system_prompt

BASELINE = DATASET.with_name("APRS_SFT_SmallFOV_Train_v2")
OUTPUT = BASELINE.with_name("APRS_SFT_SmallFOV_Train_v3")
HOLDOUTS = {
    "APRS_RL_SmallFOV": "val",
    "APRS_Test_SmallFOV": "test",
    "APRS_Test_SmallFOV_200": "test",
}
USER_PREFIX = "Current observation: <image>\nEgoSphere: <image>\nReferring instruction: "


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def panorama_id(name):
    return Path(name).stem.casefold()


def asset(root, relative):
    path = Path(relative)
    require(not path.is_absolute() and ".." not in path.parts, f"Nonportable path: {relative}")
    current = root
    for part in path.parts:
        current = current / part
        require(not current.is_symlink(), f"Symlink: {relative}")
    require(current.is_file(), f"Missing file: {relative}")
    return current


def holdout_index(dataset, roots, task_level=False):
    groups = {}
    audit = {}
    train_rows = None
    for root, split in roots:
        manifest = root / f"tasks/{split}.json"
        rows = read_json(manifest)
        names = {Path(row["panorama"]).name for row in rows}
        digests = {name: sha(asset(root, f"panoramas/{name}")) for name in names}
        ids = {panorama_id(name) for name in names}
        hashes = set(digests.values())
        panorama_count = len(ids)
        if task_level:
            official = []
            for row in rows:
                if "official" in row:
                    official.append(row["official"])
                else:
                    require(row["id"].startswith("train-"), "Holdout has no official task identity")
                    if train_rows is None:
                        train_rows = pq.read_table(dataset / "data/train.parquet").to_pylist()
                    source = train_rows[int(row["id"].removeprefix("train-"))]
                    require(Path(row["panorama"]).name == source["Filename"], "Holdout panorama mismatch")
                    official.append(source)
            ids = {(panorama_id(row["Filename"]), task_signature(row)) for row in official}
            hashes = {(digests[row["Filename"]], task_signature(row)) for row in official}
        groups[root.name] = (ids, hashes)
        audit[root.name] = {"tasks": len(rows), "panoramas": panorama_count,
                            "level": "task" if task_level else "panorama", "manifest_sha256": sha(manifest)}

    manifest = dataset / "data/test.parquet"
    rows = pq.read_table(manifest).to_pylist()
    hashes = panorama_hashes(dataset, "test", rows)
    require(hashes.keys() == {row["Filename"] for row in rows}, "Incomplete official Test panoramas")
    ids = {panorama_id(name) for name in hashes}
    audit["official_test"] = {"tasks": len(rows), "panoramas": len(ids),
                              "level": "task" if task_level else "panorama", "manifest_sha256": sha(manifest)}
    groups["official_test"] = (
        ({(panorama_id(row["Filename"]), task_signature(row)) for row in rows},
         {(hashes[row["Filename"]], task_signature(row)) for row in rows})
        if task_level else (ids, set(hashes.values()))
    )
    return groups, audit


def holdout_matches(holdouts, scene, digest, official, task_level=False):
    identity = panorama_id(scene)
    if task_level:
        signature = task_signature(official)
        identity, digest = (identity, signature), (digest, signature)
    return [name for name, (ids, hashes) in holdouts.items() if identity in ids or digest in hashes]


def task_signature(row):
    # Distinct targets or start poses from the same panorama are distinct tasks.
    return (row["Description"], row["Category"], *(row[key] for key in (
        "Pt_Theta", "Pt_Phi", "Box_X", "Box_Y", "Box_W", "Box_H",
    )))


def annotation_rows(annotations, task_id, official, track, *, step_deg=STEP):
    require(track["status"] == "completed" and type(track["assisted"]) is bool, "Invalid publication")
    frames = track["frames"]
    require(frames and frames[0]["pose"] == {"yaw_deg": official["Pt_Theta"], "pitch_deg": official["Pt_Phi"]},
            "Initial pose differs from official Train")
    rows, images = [], {}
    yaw_offsets, pitch_offsets = action_space(step_deg)
    prompt = system_prompt(step_deg)
    for step, frame in enumerate(frames, 1):
        yaw, pitch = (frame["pose"][key] for key in ("yaw_deg", "pitch_deg"))
        require(-180 <= yaw <= 180 and -90 <= pitch <= 90, "Pose outside camera bounds")
        action = frame["action"]
        if step == len(frames):
            visibility = box_visibility(official, yaw, pitch)
            require(action == {"action": "stop"} and frame["stop"]["passed"] is True
                    and visibility >= STOP_THRESHOLD and visibility == frame["stop"]["visible_fraction"],
                    "STOP does not meet the SmallFOV visibility criterion")
        else:
            dy, dp = action["delta_theta"], action["delta_phi"]
            require(action == {"action": "move", "delta_theta": dy, "delta_phi": dp}
                    and type(dy) is type(dp) is int and dy in yaw_offsets and dp in pitch_offsets
                    and (dy, dp) != (0, 0), "Invalid MOVE")
            next_pose = frames[step]["pose"]
            require(abs(pan_delta(yaw + dy, next_pose["yaw_deg"])) < 1e-8
                    and math.isclose(pitch + dp, next_pose["pitch_deg"], abs_tol=1e-8),
                    "MOVE and next pose disagree")
        paths = []
        for kind, suffix in (("rgb", "_rgb.png"), ("egosphere", "_egosphere_numbered.png")):
            relative = Path(frame["images"][kind])
            require(relative.parent == Path("tasks", task_id, "frames") and relative.name.endswith(suffix),
                    f"Invalid {kind} path")
            destination = Path("images", task_id, relative.name).as_posix()
            require(destination not in images, f"Repeated frame image: {destination}")
            images[destination] = asset(annotations, relative)
            paths.append(destination)
        rows.append({
            "sample_id": f"{task_id}-{step:04d}", "scene_id": official["Filename"],
            "trajectory_id": task_id, "step": step, "category": official["Category"],
            "orientation_deg": [yaw, pitch], "assisted": track["assisted"], "images": paths,
            "system": prompt, "conversations": [
                {"from": "human", "value": USER_PREFIX + official["Description"]},
                {"from": "gpt", "value": json.dumps(action, separators=(",", ":"))},
            ],
        })
    index = {
        "task_id": task_id, "scene_id": official["Filename"], "category": official["Category"],
        "published_sha256": json_sha(track), "assisted": track["assisted"], "samples": len(rows),
        "stop_visible_fraction": frames[-1]["stop"]["visible_fraction"],
    }
    return rows, images, index


def verify_image(path, size):
    with Image.open(path) as image:
        require(image.size == tuple(size) and image.format == "PNG" and image.mode == "RGB",
                f"Invalid training PNG: {path.name}")
        image.verify()
    with Image.open(path) as image:
        image.load()


def image_inventory(root, rows):
    paths = {}
    sample_ids = set()
    for row in rows:
        require(row["sample_id"] not in sample_ids, f"Repeated sample ID: {row['sample_id']}")
        sample_ids.add(row["sample_id"])
        require(row["system"] == SYSTEM and len(row["images"]) == 2, "Invalid ShareGPT row")
        for relative, size in zip(row["images"], (CAMERA["rgb_size"], CAMERA["egosphere_size"])):
            require(relative not in paths and Path(relative).parent == Path("images", row["trajectory_id"]),
                    f"Invalid or repeated image path: {relative}")
            path = asset(root, relative)
            verify_image(path, size)
            paths[relative] = sha(path)
    actual = {p.relative_to(root).as_posix() for p in (root / "images").rglob("*") if not p.is_dir()}
    require(actual == paths.keys(), "Unreferenced or missing files under images/")
    require(not any(p.is_symlink() for p in root.rglob("*")), "Dataset contains symlinks")
    return paths


def statistics(rows):
    lengths = Counter(row["trajectory_id"] for row in rows)
    actions = Counter(json.loads(row["conversations"][1]["value"])["action"] for row in rows)
    return {
        "panorama_scenes": len({panorama_id(row["scene_id"]) for row in rows}),
        "trajectories": len(lengths), "samples": len(rows),
        "actions": {key: {"count": actions[key], "percent": 100 * actions[key] / len(rows) if rows else 0}
                    for key in ("move", "stop")},
        "mean_trajectory_steps": len(rows) / len(lengths) if lengths else 0,
        "min_trajectory_steps": min(lengths.values(), default=0),
        "max_trajectory_steps": max(lengths.values(), default=0),
    }


def scan(annotations, dataset, official_rows, old_index, old_scenes, holdouts, task_level=False):
    catalog = read_json(annotations / "tasks/train.json")
    config = catalog["configuration"]
    require(config == read_json(annotations / "metadata/dataset.json")["configuration"],
            "Annotation catalog and metadata disagree")
    require(config["train_sha256"] == sha(dataset / "data/train.parquet") and config["camera"] == CAMERA
            and config["action_step_deg"] == STEP and config["stop_visible_fraction"] == STOP_THRESHOLD,
            "Annotation catalog is incompatible with EXP008")
    tasks = {item["id"]: item for item in catalog["tasks"]}
    require(len(tasks) == len(catalog["tasks"]), "Duplicate task IDs in official annotation catalog")
    records = {p.parent.name: read_json(p) for p in sorted((annotations / "tasks").glob("*/trajectory.json"))}
    audit = {
        "catalog": catalog["statistics"],
        "current_status": dict(Counter(record["track"]["status"] for record in records.values())),
        "published_tasks": sum(record["published"] is not None for record in records.values()),
        "existing_tasks": [], "modified_existing_tasks": [], "missing_existing_tasks": [],
        "duplicates_under_other_ids": [], "unpublished": [], "invalid": [], "holdout_excluded": [], "added": [],
        "annotation_sft_export": read_json(annotations / "metadata/export.json")["samples"],
        "annotation_index_as_of": read_json(annotations / "metadata/annotation_index.json")["as_of"],
    }
    signatures = {}
    for task_id, scene in old_scenes.items():
        row = official_rows[int(task_id.removeprefix("train-"))]
        signatures.setdefault((panorama_id(scene), task_signature(row)), task_id)
        signatures.setdefault((sha(asset(dataset, row["image_path"])), task_signature(row)), task_id)
    rows, images, index = [], {}, []
    for task_id, record in records.items():
        track = record["published"]
        if task_id in old_index:
            audit["existing_tasks"].append(task_id)
            latest_sha = json_sha(track) if track is not None else None
            if latest_sha != old_index[task_id]["published_sha256"]:
                audit["modified_existing_tasks"].append({"task_id": task_id, "latest_sha256": latest_sha})
            continue
        if track is None:
            last = record["track"]["frames"][-1]
            audit["unpublished"].append({"task_id": task_id, "status": record["track"]["status"],
                                         "stop": last.get("stop")})
            continue
        try:
            task = tasks[task_id]
            official = official_rows[task["row_index"]]
            require(task["eligibility"] == "candidate" and task["official"] == official
                    and task_id == record["task_id"] == f"train-{task['row_index']:06d}",
                    "Task is inconsistent with the official Train catalog")
            scene = official["Filename"]
            identity = panorama_id(scene)
            relative = f"panoramas/{scene}"
            require(record["panorama"] == relative, "Annotation panorama differs from official Train")
            digest = sha(asset(dataset, official["image_path"]))
            require(sha(asset(annotations, relative)) == digest, "Annotation panorama bytes differ from official Train")
            matching = holdout_matches(holdouts, scene, digest, official, task_level)
            if matching:
                audit["holdout_excluded"].append({"task_id": task_id, "scene_id": scene, "splits": matching})
                continue
            keys = [(key, task_signature(official)) for key in (identity, digest)]
            duplicate = next((signatures[key] for key in keys if key in signatures), None)
            if duplicate:
                audit["duplicates_under_other_ids"].append({"task_id": task_id, "matches": duplicate})
                continue
            samples, files, item = annotation_rows(annotations, task_id, official, track)
            for relative, path in files.items():
                size = CAMERA["rgb_size"] if relative.endswith("_rgb.png") else CAMERA["egosphere_size"]
                verify_image(path, size)
        except (KeyError, ValueError, TypeError, IndexError, OSError, SyntaxError) as error:
            audit["invalid"].append({"task_id": task_id, "reason": str(error)})
            continue
        for key in keys:
            signatures[key] = task_id
        rows.extend(samples)
        images.update(files)
        index.append(item)
        audit["added"].append(task_id)
    audit["missing_existing_tasks"] = sorted(old_index.keys() - records.keys())
    return rows, images, index, audit


def build(dataset, annotations, baseline, output, holdout_roots, output_version="v3", task_level=False):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    train = dataset / "data/train.parquet"
    train_digest = sha(train)
    official_rows = pq.read_table(train).to_pylist()
    old_scenes = sft_index(baseline, train_digest, official_rows)
    old_meta = read_json(baseline / "metadata.json")
    require((old_meta["camera"], old_meta["action_step_deg"], old_meta["stop_visible_fraction"])
            == (CAMERA, STEP, STOP_THRESHOLD), "Baseline protocol differs from the annotator")
    old_bytes = (baseline / "train.jsonl").read_bytes()
    require(old_bytes.endswith(b"\n"), "Expected a newline-terminated EXP008 manifest")
    old_rows = [json.loads(line) for line in old_bytes.splitlines()]
    old_index = {item["task_id"]: item for item in old_meta["trajectory_index"]}
    holdouts, holdout_audit = holdout_index(dataset, holdout_roots, task_level)
    for task, scene in old_scenes.items():
        official = official_rows[int(task.removeprefix("train-"))]
        matches = holdout_matches(holdouts, scene, sha(asset(dataset, official["image_path"])), official, task_level)
        require(not matches, f"Frozen baseline task {task} overlaps {matches}")

    # The annotation service owns this lock. Opening read-only leaves the source unchanged.
    with (annotations / ".lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        new_rows, new_images, new_index, audit = scan(
            annotations, dataset, official_rows, old_index, old_scenes, holdouts, task_level)
        publish(baseline, output, old_meta, old_bytes, old_rows, new_rows, new_images, new_index,
                audit, holdout_audit, train_digest, annotations.name, output_version)


def publish(baseline, output, old_meta, old_bytes, old_rows, new_rows, new_images, new_index,
            audit, holdouts, train_digest, annotation_name, output_version="v3"):
    baseline_version = old_meta["version"]
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temp:
        stage = Path(temp) / output.name
        stage.mkdir()
        shutil.copytree(baseline / "images", stage / "images", symlinks=True)
        shutil.copyfile(baseline / "dataset_info.json", stage / "dataset_info.json")
        manifest = stage / "train.jsonl"
        with manifest.open("wb") as stream:
            stream.write(old_bytes)
            for row in new_rows:
                stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
        for relative, source in new_images.items():
            destination = stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        require(manifest.read_bytes().startswith(old_bytes), "Frozen manifest prefix differs")
        rows = [json.loads(line) for line in manifest.read_bytes().splitlines()]
        require(rows == old_rows + new_rows, "Written manifest differs from planned samples")
        inventory = image_inventory(stage, rows)
        for relative, digest in inventory.items():
            source = new_images[relative] if relative in new_images else asset(baseline, relative)
            require(digest == sha(source) and not (stage / relative).samefile(source),
                    f"Image copy mismatch: {relative}")
        info = read_json(stage / "dataset_info.json")
        require(len(info) == 1 and next(iter(info.values())) == {
            "file_name": "train.jsonl", "formatting": "sharegpt",
            "columns": {"messages": "conversations", "system": "system", "images": "images"},
        }, "Training loader registration differs from EXP008")

        before, after, added = (statistics(items) for items in (old_rows, rows, new_rows))
        growth = {key: 100 * (after[key] / before[key] - 1) for key in ("panorama_scenes", "trajectories", "samples")}
        index = old_meta["trajectory_index"] + new_index
        write_json(stage / "metadata.json", {
            "version": output_version, "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "source_annotations": annotation_name, "baseline": baseline.name,
            "official_split": "train", "official_train_sha256": train_digest,
            "camera": CAMERA, "action_step_deg": STEP, "stop_visible_fraction": STOP_THRESHOLD,
            "trajectories": after["trajectories"], "panorama_scenes": after["panorama_scenes"],
            "samples": after["samples"], "actions": {k: v["count"] for k, v in after["actions"].items()},
            "images": len(inventory), "categories": dict(Counter(item["category"] for item in index)),
            "assisted_trajectories": sum(item["assisted"] for item in index), "split": {"train": len(rows)},
            "image_paths_relative_to": ".", "train_jsonl_sha256": sha(manifest),
            "image_inventory_sha256": json_sha(inventory),
            "image_inventory_fingerprint_method": "SHA-256 of sorted JSON mapping relative paths to SHA-256",
            "trajectory_index": index,
        })
        (stage / "metadata").mkdir()
        report_path = stage / "metadata/incremental_report.json"
        report = {
            "datasets": {"baseline": baseline.name, "output": output.name, "annotations": annotation_name,
                         "baseline_version": baseline_version, "output_version": output_version},
            "statistics": {"baseline": before, "output": after, "added_tasks": added, "growth_percent": growth},
            "holdouts": {name: {**entry, "baseline_overlap": 0, "output_overlap": 0} for name, entry in holdouts.items()},
            "task_audit": audit,
            "protocol": {
                "camera": CAMERA, "action_step_deg": STEP, "stop_visible_fraction": STOP_THRESHOLD,
                "stop_sampling": "256 x 256 ERP bounding box sample centers",
                "egosphere": "Initial-yaw centered numbered EgoSphere with cumulative observations",
                "sft": "EXP008 ShareGPT action-only, RGB then numbered EgoSphere, one row per action including STOP",
                "trajectory_length": "Number of action rows including STOP",
            },
            "integrity": {
                "result": "passed", "baseline_manifest_prefix_byte_identical": True, "image_copies_byte_identical": True,
                "verified_decodable_pngs": len(inventory), "missing_images": 0, "unreferenced_images": 0,
                "absolute_asset_paths": 0, "symlinks": 0, "manifest_sha256": sha(manifest),
                "baseline_manifest_sha256": old_meta["train_jsonl_sha256"],
                "loader_key": next(iter(info)),
            },
            "layout": {
                "dataset_info.json": "ShareGPT loader registration",
                "train.jsonl": "Complete training manifest",
                "images/<task_id>/*.png": {"task_directories": len(index), "files": len(inventory)},
                "metadata.json": "Dataset metadata and trajectory index",
                "metadata/incremental_report.json": "This report",
            },
            "disk_usage": {"file_bytes": 0, "allocated_bytes": 0},
        }
        # Include the report itself and directory blocks in the final size.
        for _ in range(5):
            write_json(report_path, report)
            paths = [path.stat() for path in (stage, *stage.rglob("*"))]
            usage = {"file_bytes": sum(p.st_size for p in paths if p.st_mode & 0o170000 == 0o100000),
                     "allocated_bytes": sum(p.st_blocks * 512 for p in paths)}
            if usage == report["disk_usage"]:
                break
            report["disk_usage"] = usage
        else:
            raise RuntimeError("Report size did not stabilize")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    print(json.dumps({"output": output.name, "statistics": report["statistics"],
                      "disk_usage": report["disk_usage"]}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--output-version", default="v3", help="Snapshot version written to metadata (e.g. v4).")
    parser.add_argument("--holdout-level", choices=("panorama", "task"), default="panorama",
                        help="Task checks match panorama plus description, category, start pose and target box.")
    parser.add_argument("--holdout", nargs=2, action="append", metavar=("ROOT", "SPLIT"),
                        help="Holdout with tasks/<split>.json. Repeat to specify all protected local splits.")
    args = parser.parse_args()
    holdouts = [(Path(root).resolve(), split) for root, split in (
        args.holdout or [(args.dataset.parent / name, split) for name, split in HOLDOUTS.items()])]
    dataset, annotations, baseline = (path.resolve(strict=True) for path in (
        args.dataset, args.annotations, args.baseline))
    output = args.output.parent.resolve(strict=True) / args.output.name
    inputs = [dataset, annotations, baseline, *(root for root, _ in holdouts)]
    if any(source.is_relative_to(output) or output.is_relative_to(source) for source in inputs):
        parser.error("The output directory must be separate from all inputs")
    build(dataset, annotations, baseline, output, holdouts, args.output_version, args.holdout_level == "task")


if __name__ == "__main__":
    main()
