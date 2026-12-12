"""Publish APRS SmallFOV RL tasks from official Train after EXP008 scene exclusion."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from PIL import Image

from data_builder.aprs_small_fov_geometry import SAMPLES
from data_builder.aprs_small_fov_test import (
    CATEGORIES,
    copy_panorama,
    evaluate,
    jobs_for,
    sha,
    statistics,
    verify_sample_pose,
)
from tools.aprs_annotator.session import write_json
from tools.aprs_annotator.small_fov_catalog import CAMERA, DATASET, STEP, STOP_THRESHOLD

OUTPUT = DATASET.with_name("APRS_RL_SmallFOV")
EXP008 = DATASET.with_name("APRS_SFT_SmallFOV_Train_v1")
SEED = 42
VAL_SCENE_FRACTION = 0.1
SUBSETS = {"debug10": 10, "pilot50": 50, "train300": 300}
EXCLUSION_LABELS = {
    "invalid_annotation": "官方任务缺失有效姿态、目标框或全景",
    "below_visibility_threshold": "最佳 15° 合法姿态的目标框可见率低于 80%",
    "exp008_sft_task": "EXP008 冻结 SFT 训练任务",
    "exp008_sft_scene": "与 EXP008 冻结 SFT 共用全景",
    "official_test_scene": "与官方 Test 共用全景",
}


def task_id(index):
    # APRS Train has no standalone ID column. Use the same stable ID as EXP008.
    return f"train-{index:06d}"


def sft_index(root, train_digest, train_rows):
    metadata = json.loads((root / "metadata.json").read_text())
    manifest = root / "train.jsonl"
    if (metadata["official_split"] != "train" or metadata["official_train_sha256"] != train_digest
            or metadata["train_jsonl_sha256"] != sha(manifest)):
        raise ValueError("EXP008 冻结清单指纹与官方 Train 或 SFT 元数据不符")
    trajectories = {}
    counts = Counter()
    with manifest.open() as stream:
        for line in stream:
            sample = json.loads(line)
            identity, scene = sample["trajectory_id"], sample["scene_id"]
            counts[identity] += 1
            if trajectories.setdefault(identity, scene) != scene:
                raise ValueError(f"EXP008 任务对应多个场景：{identity}")
    expected = {item["task_id"]: (item["scene_id"], item["samples"]) for item in metadata["trajectory_index"]}
    official = {task_id(i): row["Filename"] for i, row in enumerate(train_rows)}
    if (not trajectories or expected != {key: (scene, counts[key]) for key, scene in trajectories.items()}
            or len(trajectories) != metadata["trajectories"]
            or sum(counts.values()) != metadata["samples"]
            or len(set(trajectories.values())) != metadata["panorama_scenes"]
            or any(official.get(key) != scene for key, scene in trajectories.items())):
        raise ValueError("EXP008 训练清单、轨迹索引与官方 Train 未能对齐")
    return trajectories


def panorama_hashes(dataset, split, rows):
    hashes = {}
    for row in rows:
        name = row["Filename"]
        if (not isinstance(name, str) or Path(name).name != name
                or row["image_path"] != f"{split}/{name}" or name in hashes):
            continue
        path = dataset / split / name
        if path.is_file():
            hashes[name] = sha(path)
    return hashes


def scene_split(selected, hashes):
    # Group byte-identical panorama aliases together before sampling scenes.
    scenes = sorted({task["official"]["Filename"] for task in selected})
    representatives = {}
    groups = {name: representatives.setdefault(hashes[name], name) for name in scenes}
    population = sorted(representatives.values())
    val = set(Random(SEED).sample(population, max(1, round(len(population) * VAL_SCENE_FRACTION))))
    return {name: "val" if group in val else "train" for name, group in groups.items()}


def fixed_subsets(train_ids):
    if len(train_ids) < SUBSETS["train300"]:
        raise ValueError(f"RL Train 仅有 {len(train_ids)} 条任务，无法生成 train300")
    sample = Random(SEED).sample(train_ids, SUBSETS["train300"])
    return {name: sample[:size] for name, size in SUBSETS.items()}


def task_input(item):
    row = item["official"]
    return {"id": item["id"], "description": row["Description"], "category": row["Category"],
            "panorama": item["panorama"],
            "initial_pose_deg": {"yaw_deg": row["Pt_Theta"], "pitch_deg": row["Pt_Phi"]}}


def verify_partition(stage, rows, stats, hashes, forbidden_names, forbidden_hashes):
    splits = {split: json.loads((stage / f"tasks/{split}.json").read_text()) for split in ("train", "val")}
    targets = json.loads((stage / "reward/targets.json").read_text())
    excluded = json.loads((stage / "audit/excluded.json").read_text())
    retained = splits["train"] + splits["val"]
    ids = [item["id"] for item in retained + excluded]
    if len(set(ids)) != len(rows) or len(ids) != len(rows) or set(ids) != {task_id(i) for i in range(len(rows))}:
        raise RuntimeError("入选与排除记录未完整覆盖官方 Train")
    if set(targets) != {item["id"] for item in retained}:
        raise RuntimeError("Reward 标注与入选任务未一一对应")
    scenes = {}
    for split, items in splits.items():
        scenes[split] = set()
        for item in items:
            target = targets[item["id"]]
            i = target["official_row_index"]
            original = rows[i]
            name = original["Filename"]
            if (target["official"] != original or item["id"] != task_id(i)
                    or item["panorama"] != f"panoramas/{name}" or item != task_input(target)
                    or name in forbidden_names or hashes[name] in forbidden_hashes
                    or not STOP_THRESHOLD <= target["max_visible_fraction"] <= 1):
                raise RuntimeError(f"入选任务的官方数据、隔离条件或阈值校验失败：{item['id']}")
            verify_sample_pose(target, split="train")
            scenes[split].add(name)
    if scenes["train"] & scenes["val"] or ({hashes[name] for name in scenes["train"]}
                                          & {hashes[name] for name in scenes["val"]}):
        raise RuntimeError("RL Train 和 Val 存在全景重叠")
    expected_splits = scene_split(list(targets.values()), hashes)
    if any(expected_splits[name] != split for split, names in scenes.items() for name in names):
        raise RuntimeError("场景划分与固定种子不符")
    expected = fixed_subsets([item["id"] for item in splits["train"]])
    for name, task_ids in expected.items():
        manifest = json.loads((stage / f"manifests/{name}.json").read_text())
        if manifest != {"split": "train", "seed": SEED, "task_ids": task_ids}:
            raise RuntimeError(f"固定清单与种子 42 的嵌套抽样不符：{name}")
    actual_paths = {path.name for path in (stage / "panoramas").iterdir()}
    if actual_paths != scenes["train"] | scenes["val"] or len(actual_paths) != stats["panoramas_retained"]:
        raise RuntimeError("全景副本与入选场景未一一对应")
    return {
        "status": "passed", "official_train_rows_accounted_for": len(rows),
        "verified_best_poses": len(retained), "verified_panorama_copies": len(actual_paths),
        "train_val_scene_overlap": 0, "retained_exp008_scene_overlap": 0,
        "retained_official_test_scene_overlap": 0, "scene_overlap_checks": ["filename", "sha256"],
        "nested_train_manifest_sizes": SUBSETS, "reward_targets_match_retained_tasks": True,
    }


def publish(dataset, output, rows, evaluated, hashes, forbidden_names, forbidden_hashes, provenance):
    selected = [item for item in evaluated if item["retained"]]
    assignments = scene_split(selected, hashes)
    splits = {split: [task_input(item) for item in selected
                      if assignments[item["official"]["Filename"]] == split] for split in ("train", "val")}
    manifests = fixed_subsets([item["id"] for item in splits["train"]])
    exclusions = [
        {"id": item["id"], "scene": item["official"]["Filename"], "reason": item["exclusion_reason"],
         **{key: item[key] for key in ("annotation_error", "max_visible_fraction")
            if item.get(key) is not None}}
        for item in evaluated if not item["retained"]
    ]
    with TemporaryDirectory(prefix=".aprs-small-fov-rl-", dir=output.parent) as temporary:
        stage = Path(temporary) / output.name
        for folder in ("panoramas", "tasks", "reward", "manifests", "audit"):
            (stage / folder).mkdir(parents=True)
        files = {}
        for scene in sorted(assignments):
            relative = f"panoramas/{scene}"
            files[relative] = copy_panorama(dataset / "train" / scene, stage / relative, hashes[scene])
            with Image.open(stage / relative) as image:
                image.load()
        stats = statistics(evaluated, rows, False, files)
        for key in ("prior_catalog_used", "prior_feasibility_transitions"):
            del stats[key]
        stats["exclusion_labels"] = EXCLUSION_LABELS
        stats["disk_usage"] = {"panorama_bytes": sum(file["bytes"] for file in files.values())}
        stats["splits"] = {}
        for split, items in splits.items():
            stats["splits"][split] = {
                "tasks": len(items), "panoramas": len({item["panorama"] for item in items}),
                "categories": dict(Counter(item["category"] for item in items)),
            }
            write_json(stage / f"tasks/{split}.json", items)
        write_json(stage / "reward/targets.json", {item["id"]: item for item in selected})
        write_json(stage / "audit/excluded.json", exclusions)
        write_json(stage / "statistics.json", stats)
        for name, task_ids in manifests.items():
            write_json(stage / f"manifests/{name}.json", {"split": "train", "seed": SEED, "task_ids": task_ids})

        report = verify_partition(stage, rows, stats, hashes, forbidden_names, forbidden_hashes)
        write_json(stage / "integrity.json", {**report, **provenance["source_overlap"]})
        digests = {path.relative_to(stage).as_posix(): sha(path) for path in stage.rglob("*.json")}
        digests.update({name: file["sha256"] for name, file in files.items()})
        dataset_sha256 = hashlib.sha256(json.dumps(digests, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        write_json(stage / "metadata.json", {
            "dataset": OUTPUT.name, "schema_version": 1, "official_split": "train",
            **provenance, "camera": CAMERA, "step_deg": STEP, "minimum_visibility": STOP_THRESHOLD,
            "samples_per_erp_box_axis": SAMPLES, "seed": SEED, "validation_scene_fraction": VAL_SCENE_FRACTION,
            "validation_sampling": "sample sorted unique-scene representatives by filename; round(scene_count * fraction)",
            "train_sampling": "sample tasks from tasks/train.json order without replacement; take nested prefixes",
            "dataset_sha256": dataset_sha256, "file_sha256": dict(sorted(digests.items())),
            "fingerprint_method": "SHA-256 of compact sorted JSON map of relative paths to digests, excluding metadata.json",
        })
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    print(json.dumps({"path": str(output), "dataset_sha256": dataset_sha256,
                      "splits": stats["splits"], "exclusions": stats["exclusions"],
                      "disk_usage": stats["disk_usage"]}, ensure_ascii=False, indent=2), flush=True)


def build(dataset, frozen, output, workers):
    if output.exists():
        raise FileExistsError(output)
    train, test = (dataset / f"data/{split}.parquet" for split in ("train", "test"))
    train_digest, test_digest = sha(train), sha(test)
    rows, test_rows = pq.read_table(train).to_pylist(), pq.read_table(test).to_pylist()
    trajectories = sft_index(frozen, train_digest, rows)
    sft_names = set(trajectories.values())
    test_names = {row["Filename"] for row in test_rows}
    train_hashes = panorama_hashes(dataset, "train", rows)
    test_inventory = panorama_hashes(dataset, "test", test_rows)
    if set(test_inventory) != test_names:
        raise ValueError("官方 Test 全景不齐全，无法完成场景查重")
    test_hashes = set(test_inventory.values())
    sft_hashes = {train_hashes[name] for name in sft_names}
    provenance = {
        "official_root": str(dataset), "official_train_sha256": train_digest, "official_test_sha256": test_digest,
        "exp008_frozen_root": str(frozen), "exp008_metadata_sha256": sha(frozen / "metadata.json"),
        "exp008_train_jsonl_sha256": sha(frozen / "train.jsonl"),
        "exp008_sft_tasks": len(trajectories), "exp008_sft_scenes": len(sft_names),
        "source_overlap": {"official_train_test_filename_overlap": len({row['Filename'] for row in rows} & test_names),
                           "official_train_test_sha256_overlap": len(set(train_hashes.values()) & test_hashes)},
    }
    print(json.dumps(provenance["source_overlap"]), flush=True)
    evaluated, pending = [], []
    for job in jobs_for(dataset, rows, {}, split="train"):
        i, row, _, _ = job
        identity, name = task_id(i), row["Filename"]
        digest = train_hashes.get(name)
        if identity in trajectories:
            reason = "exp008_sft_task"
        elif name in sft_names or digest in sft_hashes:
            reason = "exp008_sft_scene"
        elif name in test_names or digest in test_hashes:
            reason = "official_test_scene"
        else:
            pending.append(job)
            continue
        evaluated.append({"id": identity, "official": row, "retained": False,
                          "max_visible_fraction": None, "exclusion_reason": reason})
    with ProcessPoolExecutor(max_workers=workers) as pool:
        evaluate_train = partial(evaluate, split="train", diagnose_continuous=False)
        for i, item in enumerate(pool.map(evaluate_train, pending, chunksize=4), 1):
            evaluated.append(item)
            if i % 250 == 0:
                print(f"已核查 {i}/{len(pending)} 条候选任务", flush=True)
    evaluated.sort(key=lambda item: item["id"])
    publish(dataset, output, rows, evaluated, train_hashes, sft_names | test_names, sft_hashes | test_hashes, provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--exp008", type=Path, default=EXP008)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    dataset, frozen, output = (path.resolve() for path in (args.dataset, args.exp008, args.output))
    if (args.workers < 1
            or any(source.is_relative_to(output) or output.is_relative_to(source) for source in (dataset, frozen))):
        parser.error("输出目录必须与输入数据分离，且 workers 必须为正整数")
    build(dataset, frozen, output, args.workers)


if __name__ == "__main__":
    main()
