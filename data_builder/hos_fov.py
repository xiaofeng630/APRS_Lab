"""Build and publish the full, scene-isolated pair of HOS FOV datasets."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from configs.paths import ACTION_DIR, LEGACY_RAW_ROOT
from data_builder.hos_fov_pilot import (
    CAMERAS, ERP_SIZE, OFFICIAL_RELEASE, OFFICIAL_RENDERER, REVIEW,
    file_hash, image_rgb, read_jsonl, render_step, require, sft_row, source_steps, write_json,
)
from memory.egosphere import EgoSphere
from models.actions import parse_action

SPLITS = ("train", "val", "test")
DATASETS = {name: f"HOS_SFT_{name}" for name in CAMERAS}
ARCHIVE = "HOS_SFT_FOV_Pilot_Archive"
COLUMNS = {"messages": "conversations", "system": "system", "images": "images"}


def pixel_hash(array):
    digest = sha256(str(array.shape).encode())
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def plan(source):
    scenes, rejected = [], []
    index = read_jsonl(source / "hos_sft_sharegpt.jsonl")
    official_crops = {tuple(row["images"]) for row in index}
    for annotation in sorted((source / "hos_sft_panorama").glob("*/sft.json"), key=lambda path: int(path.parent.name)):
        scene = int(annotation.parent.name)
        panorama_files = sorted(annotation.parent.glob("*.jpg"))
        panorama = panorama_files[0] if len(panorama_files) == 1 else None
        panorama_error = None
        if panorama is None:
            panorama_error = "missing_original_panorama" if not panorama_files else "ambiguous_original_panorama"
        else:
            try:
                with Image.open(panorama) as image:
                    decoded_hash = pixel_hash(np.asarray(image.convert("RGB")))
                panorama_info = {
                    "path": panorama.relative_to(source).as_posix(),
                    "sha256": file_hash(panorama), "decoded_rgb_sha256": decoded_hash,
                }
            except (OSError, ValueError) as error:
                panorama_error = "unreadable_original_panorama"
                panorama_info = {"path": panorama.relative_to(source).as_posix(), "error": str(error)}
        accepted = []
        for task, track in enumerate(json.loads(annotation.read_bytes())):
            trajectory = f"hos_{scene}_{task}"
            reasons = {}
            if panorama_error:
                reasons[panorama_error] = str(annotation.parent.relative_to(source))
                if panorama_error == "unreadable_original_panorama":
                    reasons[panorama_error] = panorama_info
            try:
                labels = list(source_steps(track, trajectory))
                require(all(isinstance(step["content"], str) for step in track["outputs"]),
                        f"Invalid official reasoning field at {trajectory}")
            except (ValueError, TypeError, KeyError, IndexError) as error:
                detail = str(error)
                reason = {
                    "Missing terminal submit": "missing_terminal_submit",
                    "Submit before final observation": "submit_before_final_observation",
                    "Official rotate does not reproduce": "rotate_pose_mismatch",
                }
                code = next((value for prefix, value in reason.items() if detail.startswith(prefix)),
                            "invalid_trajectory_fields")
                reasons[code] = detail
            if reasons:
                rejected.append({"trajectory_id": trajectory, "scene_id": scene, "official_task_index": task,
                                 "annotation": annotation.relative_to(source).as_posix(), "reasons": reasons})
                continue
            crops = tuple(f"hos_sft_sharegpt/{scene}_{task}_{i}.png" for i in range(len(labels)))
            accepted.append((task, track, labels, crops if crops in official_crops else None))
        if accepted:
            scenes.append(dict(scene_id=scene, annotation=annotation.relative_to(source).as_posix(),
                               annotation_sha256=file_hash(annotation), panorama=panorama_info, tasks=accepted))
    require(scenes, "No renderable HOS trajectories")
    require(sum(len(scene["tasks"]) for scene in scenes) + len(rejected) == len(index),
            "Official panorama trajectory count differs from the ShareGPT index")
    return scenes, rejected, len(index)


def assign_splits(scenes, previous):
    # A decoded-pixel hash also groups identical images stored with different file metadata.
    groups = defaultdict(list)
    for scene in scenes:
        groups[scene["panorama"]["decoded_rgb_sha256"]].append(scene["scene_id"])
    if previous.is_file():
        old = {}
        for split, entry in json.loads(previous.read_bytes())["splits"].items():
            for scene in entry["scene_ids"]:
                require(old.setdefault(scene, split) == split, f"Previous split leaks scene {scene}")
        if all(all(scene in old for scene in group) and len({old[scene] for scene in group}) == 1
               for group in groups.values()) and {old[s["scene_id"]] for s in scenes} == set(SPLITS):
            return old, {"method": "existing_project_scene_split", "path": str(previous),
                         "sha256": file_hash(previous)}
    grouped = sorted(sorted(group) for group in groups.values())
    Random(42).shuffle(grouped)
    train_end = round(len(grouped) * .8)
    val_end = round(len(grouped) * .9)
    parts = (grouped[:train_end], grouped[train_end:val_end], grouped[val_end:])
    require(all(parts), "Too few panorama groups for three nonempty splits")
    return ({scene: split for split, part in zip(SPLITS, parts, strict=True) for group in part for scene in group},
            {"method": "panorama_group_split", "seed": 42, "ratios": [0.8, 0.1, 0.1]})


def render_scene(job):
    source, scene, split, outputs = job
    cv2.setNumThreads(1)
    with Image.open(source / scene["panorama"]["path"]) as image:
        panorama = np.asarray(image.convert("RGB"))
    require(pixel_hash(panorama) == scene["panorama"]["decoded_rgb_sha256"],
            f"Panorama changed during build: {scene['scene_id']}")
    rows, tracks, hashes = [], [], set()
    scene_id = scene["scene_id"]
    for task, track, labels, crops in scene["tasks"]:
        trajectory = f"hos_{scene_id}_{task}"
        steps = track["outputs"]
        memories = {name: EgoSphere(*ERP_SIZE, center_on_initial_pan=True) for name in CAMERAS}
        metadata = {
            "trajectory_id": trajectory, "scene_id": scene_id, "official_task_index": task,
            "split": split, "official_split": "train", "instruction": track["task"],
            "panorama": scene["panorama"], "annotation": scene["annotation"],
            "annotation_sha256": scene["annotation_sha256"], "initial_pose_deg": steps[0]["input_angles"],
            "steps": [],
        }
        history, previous = [], {}
        for index, (step, label) in enumerate(zip(steps, labels, strict=True)):
            pose = tuple(step["input_angles"])
            history.append(pose)
            row = sft_row(scene_id, trajectory, index, track["task"], pose, label, split)
            images, coverage = render_step(panorama, pose, row, history, memories, previous, outputs)
            crop = crops[index] if crops else None
            mae = None
            if crop and (source / crop).is_file():
                official = image_rgb(source / crop, CAMERAS["LargeFOV"][2])
                mae = float(np.abs(images["LargeFOV"][0].astype(np.int16) - official).mean())
            for name, pair in images.items():
                for kind, path, array in zip(("rgb", "egosphere"), row["images"], pair, strict=True):
                    reopened = image_rgb(outputs[name] / path, (array.shape[1], array.shape[0]))
                    require(np.array_equal(reopened, array), f"Saved PNG differs: {name}/{path}")
                    hashes.add((name, kind, pixel_hash(reopened)))
            metadata["steps"].append({
                "sample_id": row["sample_id"], "step": index, "official_pose_deg": pose,
                "official_action": step["action"], "official_content": step["content"],
                "action_label": label, "official_rgb": crop, "official_rgb_mean_absolute_error_0_255": mae,
                "images": row["images"], "views": coverage,
            })
            rows.append(row)
        tracks.append(metadata)
    return split, rows, tracks, hashes


def statistics(tracks):
    steps = [s for track in tracks for s in track["steps"]]
    actions = Counter(s["action_label"]["action"] for s in steps)
    count = len(steps)
    lengths = [len(t["steps"]) for t in tracks]
    views = {}
    for name in CAMERAS:
        adjacent = [s["views"][name]["overlap_with_previous_frame_pixels"] for s in steps if s["step"] > 0]
        disjoint = adjacent.count(0)
        views[name] = {
            "mean_step_cumulative_coverage": sum(s["views"][name]["coverage_fraction"] for s in steps) / count,
            "mean_final_cumulative_coverage": sum(t["steps"][-1]["views"][name]["coverage_fraction"]
                                                  for t in tracks) / len(tracks),
            "adjacent_observation_pairs": len(adjacent), "adjacent_disjoint_count": disjoint,
            "adjacent_disjoint_fraction": disjoint / len(adjacent) if adjacent else None,
        }
    scene_ids = sorted({t["scene_id"] for t in tracks})
    return {
        "scenes": len(scene_ids), "scene_ids": scene_ids,
        "unique_panoramas": len({t["panorama"]["decoded_rgb_sha256"] for t in tracks}),
        "trajectories": len(tracks), "samples": count, "move": actions["move"], "stop": actions["stop"],
        "mean_trajectory_steps": count / len(tracks), "max_trajectory_steps": max(lengths), "views": views,
    }


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def verify_pair(outputs):
    first, second = outputs.values()
    seen_samples, seen_tracks, seen_panos = set(), {}, {}
    for split in SPLITS:
        manifest = f"hos_{split}.jsonl"
        require((first / manifest).read_bytes() == (second / manifest).read_bytes(), f"Unpaired {split} manifest")
        rows = {row["sample_id"]: row for row in read_jsonl(first / manifest)}
        require(not (rows.keys() & seen_samples), f"Sample IDs repeat across splits: {split}")
        seen_samples.update(rows)
        metadata_name = f"trajectories/{split}.jsonl"
        require((first / metadata_name).read_bytes() == (second / metadata_name).read_bytes(),
                f"Unpaired {split} metadata")
        for track in read_jsonl(first / metadata_name):
            identity = track["panorama"]["decoded_rgb_sha256"]
            trajectory = track["trajectory_id"]
            require(seen_panos.setdefault(identity, split) == split and trajectory not in seen_tracks,
                    f"Leaked panorama or repeated trajectory: {trajectory}")
            seen_tracks[trajectory] = split
            for index, step in enumerate(track["steps"]):
                row = rows.pop(step["sample_id"])
                expected = sft_row(track["scene_id"], trajectory, index, track["instruction"],
                                   step["official_pose_deg"], step["action_label"], split)
                require(row == expected and parse_action(row["conversations"][1]["value"]) == step["action_label"],
                        f"Manifest disagrees with source metadata: {step['sample_id']}")
                for output in outputs.values():
                    require(all((output / path).is_file() for path in row["images"]), "Missing image")
        require(not rows, f"Rows without trajectory metadata: {split}")
    for directory in outputs.values():
        require(not any(p.is_symlink() for p in directory.rglob("*")), f"Symlink in {directory}")
        require(len(list((directory / "images").rglob("*.png"))) == 2 * len(seen_samples),
                f"Unexpected image inventory in {directory}")


def build(source, outputs, workers):
    scenes, rejected, total = plan(source)
    owners, split_source = assign_splits(scenes, ACTION_DIR / "split_report.json")
    print(f"Official trajectories: {total}; planned: {total - len(rejected)}; rejected: {len(rejected)}. "
          f"Split: {split_source['method']}. Rendering {len(scenes)} scene directories.", flush=True)
    rows, tracks = defaultdict(list), defaultdict(list)
    image_owners, image_crossings = {}, set()
    jobs = [(source, scene, owners[scene["scene_id"]], outputs) for scene in scenes]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, (split, samples, metadata, hashes) in enumerate(pool.map(render_scene, jobs), 1):
            rows[split].extend(samples)
            tracks[split].extend(metadata)
            for identity in hashes:
                if image_owners.setdefault(identity, split) != split:
                    image_crossings.add(identity)
            if index % 20 == 0 or index == len(scenes):
                print(f"Rendered and verified PNGs for {index}/{len(scenes)} scenes.", flush=True)
    totals = [t for split in SPLITS for t in tracks[split]]
    require(len(totals) + len(rejected) == total, "An official trajectory is unaccounted for")
    require(not image_crossings, f"Exact generated image overlap across splits: {len(image_crossings)}")
    maes = [s["official_rgb_mean_absolute_error_0_255"] for t in totals for s in t["steps"]
            if s["official_rgb_mean_absolute_error_0_255"] is not None]
    report = {
        "scope": "full paired HOS FOV", "official_release": OFFICIAL_RELEASE, "official_renderer": OFFICIAL_RENDERER,
        "source_root": str(source), "source_trajectories": total, "split_source": split_source,
        "totals": statistics(totals), "splits": {split: statistics(tracks[split]) for split in SPLITS},
        "rejected_trajectories": len(rejected),
        "rejection_reasons": Counter(reason for record in rejected for reason in record["reasons"]),
        "original_rgb_comparison": {"compared": len(maes), "median_rgb_mae": float(np.median(maes)) if maes else None,
                                    "max_rgb_mae": max(maes, default=None),
                                    "rgb_mae_over_8": sum(value > 8 for value in maes)},
        "integrity": {"cross_split_identical_generated_images": len(image_crossings)},
    }
    for output in outputs.values():
        (output / "trajectories").mkdir()
        registry = {}
        for split in SPLITS:
            name = f"hos_{split}"
            registry[name] = {"file_name": f"{name}.jsonl", "formatting": "sharegpt", "columns": COLUMNS}
            write_jsonl(output / f"{name}.jsonl", rows[split])
            write_jsonl(output / "trajectories" / f"{split}.jsonl", tracks[split])
        write_json(output / "dataset_info.json", registry)
        write_jsonl(output / "rejected_trajectories.jsonl", rejected)
    verify_pair(outputs)
    report["integrity"].update(paired_manifests_and_metadata=True, all_pngs_decoded_and_pixel_verified=True,
                               panorama_groups_isolated=True, symlinks=0)
    for name, output in outputs.items():
        hfov, vfov, size = CAMERAS[name]
        write_json(output / "statistics.json", {
            **report, "camera": {"hfov_deg": hfov, "vfov_deg": vfov, "rgb_size": size, "egosphere_size": ERP_SIZE,
                                 "egosphere_center": "initial_yaw", "egosphere_render": "Dog v2 overlay"},
            "payload_bytes_excluding_statistics": sum(p.stat().st_size for p in output.rglob("*") if p.is_file()),
        })


def pilot_inventory(parent):
    names = (*DATASETS.values(), REVIEW)
    existing = [parent / name for name in names if (parent / name).exists() or (parent / name).is_symlink()]
    if not existing:
        return {}
    require(len(existing) == len(names) and all(p.is_dir() and not p.is_symlink() for p in existing),
            "Expected all three original pilot directories or an empty destination")
    for name in DATASETS.values():
        statistics = json.loads((parent / name / "statistics.json").read_bytes())
        require(statistics["scope"] == "five-trajectory pilot" and statistics["samples"] == 20,
                f"Refusing to replace a non-pilot dataset: {parent / name}")
    require((parent / REVIEW / "pilot_report.json").is_file() and not (parent / ARCHIVE).exists()
            and not (parent / ARCHIVE).is_symlink(), "Expected the pilot review and an unused archive path")
    files = [p for directory in existing for p in directory.rglob("*")]
    require(not any(p.is_symlink() for p in files), "Unexpected symlink in pilot")
    return {p.relative_to(parent): file_hash(p) for p in files if p.is_file()}


def publish(parent, staging, inventory):
    require(inventory == pilot_inventory(parent), "Pilot or destinations changed during rendering")
    with ExitStack() as rollback:
        if inventory:
            archive = parent / ARCHIVE
            archive.mkdir()
            rollback.callback(archive.rmdir)
            for name in (*DATASETS.values(), REVIEW):
                trial, archived = parent / name, archive / name
                trial.rename(archived)
                rollback.callback(archived.rename, trial)
            require(all(file_hash(archive / path) == digest for path, digest in inventory.items()),
                    "Archived pilot bytes differ")
        for name in DATASETS.values():
            path = parent / name
            path.mkdir()
            rollback.callback(path.rmdir)
            for item in (staging / name).iterdir():
                destination = path / item.name
                item.rename(destination)
                rollback.callback(destination.rename, item)
        rollback.pop_all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=LEGACY_RAW_ROOT)
    parser.add_argument("--output-parent", type=Path, default=LEGACY_RAW_ROOT.parent)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    try:
        source, parent = args.source.resolve(strict=True), args.output_parent.resolve(strict=True)
        require(not parent.is_relative_to(source) and args.workers > 0, "Use an external output parent and positive workers")
        inventory = pilot_inventory(parent)
        with TemporaryDirectory(prefix=".hos-fov-full-", dir=parent) as temp:
            staging = Path(temp)
            outputs = {key: staging / name for key, name in DATASETS.items()}
            for output in outputs.values():
                output.mkdir()
            build(source, outputs, args.workers)
            publish(parent, staging, inventory)
        print("Published " + ", ".join(str(parent / name) for name in DATASETS.values()), flush=True)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
