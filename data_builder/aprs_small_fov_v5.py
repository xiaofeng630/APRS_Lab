"""Export an independent SFT snapshot of published 5° SmallFOV trajectories."""

import argparse
import json
import math
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from configs.paths import ROOT
from data_builder.aprs_rows import indexed_rows
from data_builder.aprs_small_fov_sft import (
    annotation_rows, asset, holdout_index, json_sha, panorama_id, require, statistics, task_signature,
)
from data_builder.aprs_small_fov_test import sha
from data_builder.aprs_visibility import EPS, box_angles, frame_margin, frustum_planes
from tools.aprs_annotator.geometry import Scene
from tools.aprs_annotator.session import write_json
from tools.aprs_annotator.small_fov_catalog import CAMERA, DATASET, FINE_OUTPUT, FINE_STEP, STOP_THRESHOLD, unit_rays
from tools.aprs_annotator.small_fov_session import read_json, system_prompt

OUTPUT = DATASET.with_name("APRS_SFT_SmallFOV_Train_v5")
REGISTRATION = "aprs_small_fov_v5"


def target_size(row):
    box = box_angles(row)
    yaw, pitch = np.radians([row["Box_Theta"], row["Box_Phi"]])
    hfov, vfov = CAMERA["hfov_deg"], CAMERA["vfov_deg"]
    require(frame_margin(box, frustum_planes(yaw, pitch, hfov, vfov)) >= -EPS, "Target extends outside the centered view")
    forward = unit_rays(yaw, pitch)
    right = unit_rays(yaw + math.pi / 2, 0)
    up = np.cross(forward, right)
    depth = frame_margin(box, forward[None, :])
    require(depth > 0, "Target crosses the camera plane")

    def maximum(axis):
        low, high = -1 / depth, 1 / depth
        for _ in range(52):
            middle = (low + high) / 2
            if frame_margin(box, (middle * forward - axis)[None, :]) >= 0:
                high = middle
            else:
                low = middle
        return high

    fractions = [(maximum(axis) + maximum(-axis)) / (2 * math.tan(math.radians(fov / 2)))
                 for axis, fov in ((right, hfov), (up, vfov))]
    require(all(value <= 0.8 + 1e-11 for value in fractions), f"Target exceeds the centered size cap: {fractions}")
    return [float(value) for value in fractions]


def published_records(annotations):
    records = {}
    for path in sorted((annotations / "tasks").glob("train-*/trajectory.json")):
        record = read_json(path)
        if record["published"] is not None:
            task = path.parent.name
            require(record["task_id"] == task and record.get("action_step_deg") == FINE_STEP,
                    f"Wrong annotation identity or step: {path}")
            records[task] = (record["panorama"], record["published"])
    return records


def check_frames(annotations, row, relative, task, track):
    scene = Scene(annotations, {**row, "image_path": relative})
    kinds = {"rgb": "_rgb.png", "raw": "_egosphere_raw.png", "egosphere": "_egosphere_numbered.png"}
    for position, frame in enumerate(track["frames"], 1):
        rgb = scene.observe(frame["pose"], position)
        expected = {"rgb": rgb, "raw": scene.memory.rgb, "egosphere": scene.memory.render_numbered()}
        stems = set()
        for kind, suffix in kinds.items():
            name = Path(frame["images"][kind])
            require(name.parent == Path("tasks", task, "frames") and name.name.endswith(suffix),
                    f"Unexpected {kind} path: {name}")
            stems.add(name.name.removesuffix(suffix))
            with Image.open(asset(annotations, name)) as image:
                require(image.format == "PNG" and image.mode == "RGB"
                        and np.array_equal(np.asarray(image), expected[kind]),
                        f"Frame does not reproduce from the recorded pose and preceding views: {task}/{position}/{kind}")
        require(len(stems) == 1, f"Frame paths do not share a frame ID: {task}/{position}")


def export_task(task, *, annotations, stage, source):
    cv2.setNumThreads(1)
    task_id, row, relative, track, panorama_hash, fractions = task
    rows, images, index = annotation_rows(annotations, task_id, row, track, step_deg=FINE_STEP)
    check_frames(annotations, row, relative, task_id, track)
    inventory = {}
    for name, path in images.items():
        destination = stage / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
        inventory[name] = sha(destination)
        require(sha(path) == inventory[name], f"Frame changed while copying: {path}")
    require(sha(asset(annotations, relative)) == panorama_hash == sha(source / row["image_path"]),
            f"Panorama changed while exporting: {task_id}")
    index["centered_width_fraction"], index["centered_height_fraction"] = fractions
    return rows, inventory, index


def build(dataset, annotations, output, holdouts, *, workers):
    require(not output.exists() and not output.is_symlink(), f"Output already exists: {output}")
    require(all(not output.is_relative_to(root) and not root.is_relative_to(output)
                for root in (dataset, annotations, *holdouts)), "Output overlaps an input dataset")
    catalog = read_json(annotations / "tasks/train.json")
    source = dataset / "data/train.parquet"
    source_hash = sha(source)
    configuration = catalog["configuration"]
    require(configuration == read_json(annotations / "metadata/dataset.json")["configuration"]
            and configuration["source"] == str(source)
            and configuration["train_sha256"] == source_hash
            and configuration["version"] == "APRS_SFT_SmallFOV_5deg_v1"
            and configuration["action_step_deg"] == FINE_STEP and configuration["camera"] == CAMERA
            and configuration["stop_visible_fraction"] == STOP_THRESHOLD, "Unexpected annotation protocol or source")
    official = {f"train-{i:06d}": row for i, row in indexed_rows(pq.read_table(source).to_pylist())}
    candidates = {item["id"]: item["official"] for item in catalog["tasks"] if item["eligibility"] == "candidate"}
    records = published_records(annotations)
    require(records, "No published 5° trajectories")
    groups, audit = holdout_index(dataset, [(path, "test") for path in holdouts], task_level=True)
    identities = {key: ({name for name, _ in ids}, {name for name, _ in hashes})
                  for key, (ids, hashes) in groups.items()}
    jobs, rejected, seen = [], [], set()
    for task_id, (relative, track) in records.items():
        row = official[task_id]
        require(candidates.get(task_id) == row and relative == f"panoramas/{row['Filename']}"
                and row["image_path"] == f"train/{row['Filename']}", f"Source mismatch: {task_id}")
        panorama_hash = sha(asset(annotations, relative))
        require(panorama_hash == sha(asset(dataset, row["image_path"])), f"Panorama mismatch: {task_id}")
        stem, signature = panorama_id(row["Filename"]), task_signature(row)
        scene_matches = [key for key, (stems, hashes) in identities.items()
                         if stem in stems or panorama_hash in hashes]
        task_matches = [key for key, (stems, hashes) in groups.items()
                        if (stem, signature) in stems or (panorama_hash, signature) in hashes]
        if scene_matches or task_matches:
            rejected.append({"task_id": task_id, "panorama_overlap": scene_matches, "task_overlap": task_matches})
            continue
        require((panorama_hash, signature) not in seen, f"Duplicate task: {task_id}")
        seen.add((panorama_hash, signature))
        jobs.append((task_id, row, relative, track, panorama_hash, target_size(row)))
    require(jobs, "No leakage-free trajectories to export")
    print(f"Published trajectories: {len(records)}. Export candidates: {len(jobs)}. Holdout exclusions: {len(rejected)}.", flush=True)
    with TemporaryDirectory(dir=output.parent, prefix=".aprs-v5-") as directory:
        stage = Path(directory) / output.name
        (stage / "metadata").mkdir(parents=True)
        worker = partial(export_task, annotations=annotations, stage=stage, source=dataset)
        rows, inventory, index = [], {}, []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for position, (examples, images, trajectory) in enumerate(pool.map(worker, jobs), 1):
                require(not images.keys() & inventory.keys(), "Repeated image path")
                rows.extend(examples)
                inventory.update(images)
                index.append(trajectory)
                if position % 25 == 0:
                    print(f"Verified and copied {position}/{len(jobs)} trajectories.", flush=True)
        require(records == published_records(annotations), "Published annotations changed during export; retry with a stable set")
        require(sha(source) == source_hash, "Official Train changed during export")
        manifest = stage / "train.jsonl"
        with manifest.open("w", encoding="utf-8") as stream:
            for sample in rows:
                stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
        require(len({row["sample_id"] for row in rows}) == len(rows), "Duplicate sample ID")
        write_json(stage / "dataset_info.json", {REGISTRATION: {
            "file_name": "train.jsonl", "formatting": "sharegpt",
            "columns": {"messages": "conversations", "system": "system", "images": "images"},
        }})
        stats = statistics(rows)
        write_json(stage / "metadata.json", {
            "version": "v5", "official_split": "train", "source_annotations": str(annotations),
            "official_train_sha256": source_hash, "camera": CAMERA, "action_step_deg": FINE_STEP,
            "stop_visible_fraction": STOP_THRESHOLD, "trajectories": stats["trajectories"],
            "panorama_scenes": stats["panorama_scenes"], "images": len(inventory), "samples": len(rows),
            "actions": {key: item["count"] for key, item in stats["actions"].items()},
            "split": {"train": len(rows)}, "categories": dict(Counter(t["category"] for t in index)),
            "assisted_trajectories": sum(t["assisted"] for t in index),
            "train_jsonl_sha256": sha(manifest), "image_inventory_sha256": json_sha(inventory),
            "trajectory_index": index,
        })
        write_json(stage / "metadata/image_sha256.json", inventory)
        write_json(stage / "metadata/panorama_manifest.json", {
            row["Filename"]: {"official_path": row["image_path"], "sha256": digest}
            for _, row, _, _, digest, _ in jobs
        })
        validation = {
            **stats, "input_published_trajectories": len(records), "excluded": rejected, "images": len(inventory),
            "action_step_deg": FINE_STEP, "stop_visibility_min": min(t["stop_visible_fraction"] for t in index),
            "stop_visibility_mean": sum(t["stop_visible_fraction"] for t in index) / len(index),
            "max_centered_width_fraction": max(t["centered_width_fraction"] for t in index),
            "max_centered_height_fraction": max(t["centered_height_fraction"] for t in index),
            "pixel_verified_frames": len(rows), "pixel_verified_images_rgb_raw_numbered": len(rows) * 3,
            "holdouts": audit, "panorama_overlap_exported": 0, "task_overlap_exported": 0,
        }
        write_json(stage / "metadata/validation.json", validation)
        require(not output.exists(), f"Output already exists: {output}")
        stage.rename(output)
    print(json.dumps(validation, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--annotations", type=Path, default=FINE_OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--holdout", type=Path, action="append", help="Additional frozen test dataset")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    base = args.dataset.resolve().parent
    frozen = [base / name for name in ("APRS_Test_SmallFOV", "APRS_Test_SmallFOV_200", "APRS_Test_SmallFOV_400")]
    frozen.extend(ROOT / "datasets/aprs_small_fov_clean" / f"APRS_Test_SmallFOV_{n}_Clean" for n in (265, 400))
    build(args.dataset.resolve(), args.annotations.resolve(), args.output.resolve(),
          [path.resolve(strict=True) for path in [*frozen, *(args.holdout or [])]], workers=args.workers)


if __name__ == "__main__":
    main()
