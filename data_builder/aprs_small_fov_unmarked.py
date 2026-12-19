"""Replay the frozen V5 trajectories with unmarked EgoSphere inputs for EXP017."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from camera.hikvision import Observation
from data_builder.aprs_small_fov_sft import annotation_rows, asset, json_sha, require, statistics
from data_builder.aprs_small_fov_test import sha
from data_builder.aprs_small_fov_v5 import OUTPUT as V5, REGISTRATION as V5_REGISTRATION, published_records
from data_builder.prepare import read_jsonl
from memory.egosphere import EgoSphere
from tools.aprs_annotator.session import write_json
from tools.aprs_annotator.small_fov_catalog import CAMERA, FINE_STEP
from tools.aprs_annotator.small_fov_session import read_json, system_prompt
from training.runtime import UNMARKED_DATASET_VERSION

OUTPUT = V5.with_name("APRS_SFT_SmallFOV_Train_v5_unmarked")
REGISTRATION = "aprs_small_fov_v5_unmarked"


def pixels(path, size):
    with Image.open(path) as image:
        require(image.format == "PNG" and image.mode == "RGB" and image.size == tuple(size),
                f"Unexpected image format: {path}")
        return np.asarray(image)


def replay(job, *, source, annotations, stage, frozen_images):
    cv2.setNumThreads(1)
    frozen_rows, official, track = job
    task = frozen_rows[0]["trajectory_id"]
    rows, _, _ = annotation_rows(annotations, task, official, track, step_deg=FINE_STEP)
    require(rows == frozen_rows, f"Annotation and frozen V5 samples differ: {task}")
    memory = EgoSphere(*CAMERA["egosphere_size"], center_on_initial_pan=True)
    inventory, changed = {}, 0
    for row, frame in zip(rows, track["frames"], strict=True):
        rgb_name, numbered_name = row["images"]
        rgb_path, numbered_path = (asset(source, name) for name in row["images"])
        for name, path in zip(row["images"], (rgb_path, numbered_path)):
            require(sha(path) == frozen_images[name], f"V5 image digest mismatch: {name}")
        raw_path = asset(annotations, frame["images"]["raw"])
        rgb = pixels(rgb_path, CAMERA["rgb_size"])
        yaw, pitch = row["orientation_deg"]
        memory.update(Observation(rgb, yaw, pitch, 1.0, CAMERA["hfov_deg"], CAMERA["vfov_deg"],
                                  *CAMERA["rgb_size"], "", row["step"]))
        size = CAMERA["egosphere_size"]
        require(np.array_equal(memory.rgb, pixels(raw_path, size)), f"Raw history differs: {raw_path}")
        numbered = pixels(numbered_path, size)
        require(np.array_equal(memory.render_numbered(), numbered), f"Numbered history differs: {numbered_path}")
        unmarked = memory.render_unmarked()
        changed += int(np.any(unmarked != numbered))

        rgb_out = stage / rgb_name
        rgb_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(rgb_path, rgb_out)
        inventory[rgb_name] = sha(rgb_out)
        require(inventory[rgb_name] == frozen_images[rgb_name], f"RGB copy differs: {rgb_name}")
        name = numbered_name.removesuffix("_numbered.png") + "_unmarked.png"
        Image.fromarray(unmarked).save(stage / name, compress_level=1)
        require(np.array_equal(pixels(stage / name, size), unmarked), f"Saved pixels differ: {name}")
        inventory[name] = sha(stage / name)
        row["images"][1] = name
        row["system"] = system_prompt(FINE_STEP, numbered=False)
    return rows, inventory, changed


def build(source, output, workers):
    output = output.parent.resolve(strict=True) / output.name
    metadata = read_json(source / "metadata.json")
    annotations = Path(metadata["source_annotations"]).resolve(strict=True)
    require(all(not output.is_relative_to(root) and not root.is_relative_to(output)
                for root in (source, annotations)), "Output overlaps a source")
    require(not output.exists() and not output.is_symlink(), f"Output already exists: {output}")
    manifest = source / "train.jsonl"
    before = sha(manifest)
    require(metadata["version"] == "v5" and metadata["camera"] == CAMERA
            and metadata["action_step_deg"] == FINE_STEP and metadata["split"] == {"train": 1047}
            and before == metadata["train_jsonl_sha256"], "Expected the frozen EXP016 V5 train split")
    frozen_images = read_json(source / "metadata/image_sha256.json")
    require(json_sha(frozen_images) == metadata["image_inventory_sha256"], "V5 image inventory differs")
    rows = read_jsonl(manifest)
    records = published_records(annotations)
    index = {item["task_id"]: item for item in metadata["trajectory_index"]}
    official = {item["id"]: item["official"] for item in read_json(annotations / "tasks/train.json")["tasks"]
                if item["id"] in index}
    jobs = []
    for task, group in groupby(rows, key=lambda row: row["trajectory_id"]):
        track = records[task][1]
        require(json_sha(track) == index[task]["published_sha256"], f"Published annotation changed: {task}")
        jobs.append((list(group), official[task], track))
    require(len(jobs) == len(index) == len(records) == 200 and len(rows) == 1047
            and {group[0]["trajectory_id"] for group, _, _ in jobs} == index.keys() == records.keys()
            and {name for row in rows for name in row["images"]} == frozen_images.keys(), "Incomplete V5 snapshot")

    with TemporaryDirectory(dir=output.parent, prefix=".aprs-exp017-") as directory:
        stage = Path(directory) / output.name
        (stage / "metadata").mkdir(parents=True)
        inventory, derived, changed = {}, [], 0
        worker = partial(replay, source=source, annotations=annotations, stage=stage, frozen_images=frozen_images)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for count, (samples, files, different) in enumerate(pool.map(worker, jobs), 1):
                require(not files.keys() & inventory.keys(), "Repeated output path")
                inventory.update(files)
                derived.extend(samples)
                changed += different
                if count % 25 == 0:
                    print(f"Verified {count}/{len(jobs)} trajectories.", flush=True)
        require(len(derived) == len(rows) and len(inventory) == 2 * len(rows), "Incomplete export")
        for old, new in zip(rows, derived, strict=True):
            require(old == {**new, "images": [new["images"][0], old["images"][1]], "system": old["system"]},
                    f"V5 row changed outside expected fields: {old['sample_id']}")
        require(sha(manifest) == before and published_records(annotations) == records,
                "Source manifest or publications changed during export")

        train = stage / "train.jsonl"
        with train.open("w", encoding="utf-8") as stream:
            for row in derived:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        write_json(stage / "dataset_info.json", {
            REGISTRATION: read_json(source / "dataset_info.json")[V5_REGISTRATION],
        })
        write_json(stage / "metadata.json", {
            **metadata, "version": UNMARKED_DATASET_VERSION, "source_v5": str(source),
            "source_train_jsonl_sha256": before, "train_jsonl_sha256": sha(train),
            "image_inventory_sha256": json_sha(inventory),
        })
        write_json(stage / "metadata/image_sha256.json", inventory)
        shutil.copyfile(source / "metadata/panorama_manifest.json", stage / "metadata/panorama_manifest.json")
        validation = {
            **statistics(derived), "source_split": metadata["split"], "verified_rgb_byte_identical": len(rows),
            "verified_against_published_annotations": len(rows), "verified_raw_history": len(rows),
            "verified_v5_numbered_history": len(rows), "verified_unmarked_png": len(rows),
            "egospheres_with_pixel_changes": changed, "source_train_jsonl_sha256": before,
            "train_jsonl_sha256": sha(train), "image_inventory_sha256": json_sha(inventory),
            "holdouts": read_json(source / "metadata/validation.json")["holdouts"],
        }
        write_json(stage / "metadata/validation.json", validation)
        require(not output.exists(), f"Output already exists: {output}")
        stage.rename(output)
    print(json.dumps(validation, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=V5)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    build(args.source.resolve(strict=True), args.output.absolute(), args.workers)


if __name__ == "__main__":
    main()
