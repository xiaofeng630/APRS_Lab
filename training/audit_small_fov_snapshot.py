"""Read-only snapshot, inheritance and task/panorama leakage audit for EXP013."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .runtime import load_config, setup_local_runtime


def audit(directory, baseline, official, holdouts):
    import pyarrow.parquet as pq

    from data_builder.aprs_small_fov_sft import (
        asset,
        holdout_index,
        holdout_matches,
        image_inventory,
        panorama_id,
        require,
        sha,
        statistics,
        task_signature,
    )

    from .exp001 import dataset_manifest

    def read(path):
        return json.loads(path.read_text())

    def rows(root):
        return [json.loads(line) for line in (root / "train.jsonl").read_text().splitlines()]

    manifest = dataset_manifest(directory, experiment_id="EXP013")
    dataset_manifest(baseline, experiment_id="EXP012")
    current, previous = rows(directory), rows(baseline)
    inventory = image_inventory(directory, current)
    require(inventory == read(directory / "metadata/image_sha256.json"), "Image inventory mismatch")
    old = {row["sample_id"]: row for row in previous}
    new = {row["sample_id"]: row for row in current}
    require(len(old) == len(previous) and len(new) == len(current), "Duplicate sample IDs")
    require(all(new.get(key) == value for key, value in old.items()), "V3 records changed or missing")
    for relative in {path for row in previous for path in row["images"]}:
        require(sha(asset(baseline, relative)) == inventory[relative], "V3 image changed")
    require((directory / "train.jsonl").read_bytes().startswith((baseline / "train.jsonl").read_bytes()),
            "V3 JSONL is not an unchanged prefix")
    official_rows = pq.read_table(official / "data/train.parquet").to_pylist()
    panoramas = read(directory / "metadata/panorama_manifest.json")
    for name, entry in panoramas.items():
        require(sha(asset(official, entry["official_path"])) == entry["sha256"],
                f"Panorama checksum mismatch: {name}")
    require(set(panoramas) == {row["scene_id"] for row in current}, "Panorama inventory mismatch")
    groups, protection = holdout_index(official, holdouts, task_level=True)
    tracks = defaultdict(list)
    for row in current:
        tracks[row["trajectory_id"]].append(row)
    categories = Counter()
    signatures = set()
    overlap = {name: {"same_task": 0, "panorama_id": 0, "panorama_sha256": 0} for name in groups}
    for identity, track in tracks.items():
        require(identity.startswith("train-"), f"Not official Train: {identity}")
        source = official_rows[int(identity.removeprefix("train-"))]
        scene = source["Filename"]
        digest = panoramas[scene]["sha256"]
        signature = task_signature(source)
        keys = {(panorama_id(scene), signature), (digest, signature)}
        require(not keys & signatures, f"Duplicate task: {identity}")
        signatures.update(keys)
        categories[source["Category"]] += 1
        steps = [row["step"] for row in track]
        require(steps == list(range(steps[0], steps[0] + len(steps))), f"Invalid steps: {identity}")
        actions = [json.loads(row["conversations"][1]["value"])["action"] for row in track]
        require(actions == ["move"] * (len(track) - 1) + ["stop"], f"Invalid terminal STOP: {identity}")
        require(all(row["scene_id"] == scene and row["category"] == source["Category"]
                    and row["conversations"][0]["value"].endswith(source["Description"]) for row in track),
                f"Official task mismatch: {identity}")
        matches = holdout_matches(groups, scene, digest, source, task_level=True)
        for name, (ids, hashes) in groups.items():
            overlap[name]["same_task"] += name in matches
            overlap[name]["panorama_id"] += panorama_id(scene) in {key[0] for key in ids}
            overlap[name]["panorama_sha256"] += digest in {key[0] for key in hashes}
    require(all(value["same_task"] == 0 for value in overlap.values()), "Test task leakage")
    meta = read(directory / "metadata.json")
    stats = statistics(current)
    require(categories == meta["categories"] and len(tracks) == meta["trajectories"]
            and {k: v["count"] for k, v in stats["actions"].items()} == meta["actions"],
            "Metadata counts mismatch")
    content = Counter(json.dumps({"system": row["system"], "conversations": row["conversations"],
                                 "images": [inventory[p] for p in row["images"]]}, sort_keys=True)
                      for row in current)
    duplicates = sum(count - 1 for count in content.values())
    require(duplicates == 0, "Duplicate training content")
    return {"status": "passed", "statistics": stats, "trajectory_categories": categories,
            "sample_categories": Counter(row["category"] for row in current),
            "v3_samples_preserved": len(previous), "v3_images_preserved": 2 * len(previous),
            "added": statistics([row for key, row in new.items() if key not in old]),
            "duplicate_sample_ids": 0, "duplicate_tasks": 0, "duplicate_training_content": duplicates,
            "decoded_images": len(inventory), "verified_source_panoramas": len(panoramas),
            "train_jsonl_sha256": manifest["splits"]["train"]["sha256"],
            "image_inventory_sha256": manifest["splits"]["train"]["images_sha256"],
            "holdout_policy": "task; shared panorama with different task allowed by frozen V4 policy",
            "holdouts": overlap, "protected_manifests": protection}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, action="append", required=True,
                        help="Test dataset root containing tasks/test.json and panoramas/")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    setup_local_runtime()
    directory = Path(load_config("aprs_small_fov_v4_lora")["dataset_dir"])
    report = audit(directory, args.baseline, args.official, [(root, "test") for root in args.holdout])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
