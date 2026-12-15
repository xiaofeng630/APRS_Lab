"""Extend frozen Test200 with a seed-42 test-only sample; never alter its source."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from random import Random

import pyarrow.parquet as pq
from PIL import Image

from data_builder.aprs_small_fov_sft import task_signature
from data_builder.aprs_small_fov_test import (
    CAMERA,
    CATEGORIES,
    SAMPLES,
    STEP,
    STOP_THRESHOLD,
    copy_panorama,
    jobs_for,
    sha,
    statistics,
    verify_sample_pose,
)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def inventory(root):
    return {str(p.relative_to(root)): {"sha256": sha(p), "bytes": p.stat().st_size}
            for p in sorted(root.rglob("*")) if p.is_file()}


def fingerprint(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build(original, source, output):
    if output.exists():
        raise FileExistsError(output)
    if any(output == p or output.is_relative_to(p) or p.is_relative_to(output) for p in (original, source)):
        raise ValueError("Output must be independent of both published sources")
    before = inventory(original)
    old, available = read(original / "tasks/test.json"), read(source / "tasks/test.json")
    om, sm = read(original / "metadata.json"), read(source / "metadata.json")
    expected = {"schema_version": 1, "official_split": "test", "camera": CAMERA,
                "step_deg": STEP, "minimum_visibility": STOP_THRESHOLD, "samples_per_erp_box_axis": SAMPLES}
    assert all(m[k] == v for m in (om, sm) for k, v in expected.items())
    assert len(old) == 200 and len(available) == 1448
    sampling = read(original / "sampling.json")
    assert sampling["task_ids"] == [t["id"] for t in old]
    assert Random(42).sample(available, 200) == old
    official = Path(sm["official_root"])
    test_parquet = official / "data/test.parquet"
    assert sha(test_parquet) == om["official_test_sha256"] == sm["official_test_sha256"]
    rows = pq.read_table(test_parquet).to_pylist()
    valid_jobs = {i: error for i, row, prior, error in jobs_for(official, rows, {})}
    byid = {t["id"]: t for t in available}
    for t in available:
        assert t["id"] == f"test-{t['official_row_index']:06d}"
        assert t["official"] == rows[t["official_row_index"]]
        assert valid_jobs[t["official_row_index"]] is None
        assert t["retained"] is True and STOP_THRESHOLD <= t["max_visible_fraction"] <= 1
    assert all(byid[t["id"]] == t for t in old)
    scene_hashes = {name: sha(source / name) for name in sm["panoramas"]}
    assert all(scene_hashes[k] == v["sha256"] for k, v in sm["panoramas"].items())

    def signature(t):
        # Existing SFT task_signature: distinct targets or initial poses remain distinct tasks.
        return (scene_hashes[t["panorama"]], *task_signature(t["official"]))

    old_ids = {t["id"] for t in old}
    seen = {signature(t) for t in old}
    assert len(old_ids) == len(seen) == 200
    pool, excluded = [], []
    for t in available:  # Preserve released tasks/test.json order, no category rebalancing.
        sig = signature(t)
        if t["id"] in old_ids or sig in seen:
            excluded.append(t["id"])
            continue
        seen.add(sig)
        pool.append(t)
    added = Random(42).sample(pool, 200)
    combined = old + added
    assert len({t["id"] for t in combined}) == len({signature(t) for t in combined}) == 400
    groups = {"original_200": old, "additional_200": added, "all_400": combined}
    # Check all published training versions using their actual frozen manifests and official Train rows.
    train_rows = pq.read_table(official / "data/train.parquet").to_pylist()
    train_checks, protected = {}, {}
    test_names = {t["official"]["Filename"] for t in combined}
    test_hashes = {scene_hashes[t["panorama"]] for t in combined}
    test_sigs = {signature(t) for t in combined}
    for version in range(1, 4):
        root = original.with_name(f"APRS_SFT_SmallFOV_Train_v{version}")
        meta = read(root / "metadata.json")
        manifest = root / "train.jsonl"
        assert sha(manifest) == meta["train_jsonl_sha256"]
        assert sha(official / "data/train.parquet") == meta["official_train_sha256"]
        actual = {}
        for line in manifest.read_text().splitlines():
            sample = json.loads(line)
            actual.setdefault(sample["trajectory_id"], sample["scene_id"])
            assert actual[sample["trajectory_id"]] == sample["scene_id"]
        assert actual == {t["task_id"]: t["scene_id"] for t in meta["trajectory_index"]}
        hashes = {n: sha(official / "train" / n) for n in set(actual.values())}
        train_sigs = set()
        for identity, scene in actual.items():
            assert identity.startswith("train-")
            row = train_rows[int(identity.split("-")[1])]
            assert row["Filename"] == scene
            train_sigs.add((hashes[scene], *task_signature(row)))
        check = {"trajectories": len(actual), "panoramas": len(hashes),
                 "task_id_overlap": sorted(set(actual) & {t["id"] for t in combined}),
                 "equivalent_task_overlap": len(test_sigs & train_sigs),
                 "scene_name_overlap": sorted(test_names & hashes.keys()),
                 "scene_stem_overlap": sorted({Path(n).stem.casefold() for n in test_names}
                                              & {Path(n).stem.casefold() for n in hashes}),
                 "scene_hash_overlap": sorted(test_hashes & set(hashes.values()))}
        assert not any(check[k] for k in check if k.endswith("overlap")), check
        train_checks[f"Train_v{version}"] = check
        protected[str(manifest)] = sha(manifest)
        protected[str(root / "metadata.json")] = sha(root / "metadata.json")
    # Independent byte copies of every original asset. Only destination manifests are extended.
    shutil.copytree(original, output, copy_function=shutil.copy2, symlinks=False)
    (output / "construction").mkdir()
    (output / "subsets").mkdir()
    copied_original = inventory(output)
    assert copied_original == before
    write(output / "construction/original_files_sha256.json", before)
    files = dict(om["panoramas"])
    for item in combined:
        verify_sample_pose(item)
        relative = item["panorama"]
        target = output / relative
        if relative not in files:
            record = sm["panoramas"][relative]
            files[relative] = copy_panorama(source / relative, target, record["sha256"])
        assert sha(target) == files[relative]["sha256"]
        if (original / relative).exists():
            assert not target.samefile(original / relative)
    for relative, record in files.items():
        with Image.open(output / relative) as image:
            image.load()
            dims = image.size
        assert all(dims == (t["official"]["Img_W"], t["official"]["Img_H"])
                   for t in combined if t["panorama"] == relative)
    write(output / "tasks/test.json", combined)
    write(output / "sampling.json", {
        "seed": 42, "method": "original_200 + random.Random(42).sample(candidate_pool, 200)",
        "source_order": "released source tasks/test.json order; first representative per equivalent task",
        "source_dataset": str(source), "source_count": len(available), "candidate_count": len(pool),
        "sample_size": 400, "task_ids": [t["id"] for t in combined],
        "source_tasks_sha256": sha(source / "tasks/test.json"),
        "source_metadata_sha256": sha(source / "metadata.json"),
        "equivalence": "panorama SHA256 + existing task_signature(description,category,Pt_Theta,Pt_Phi,Box_X,Box_Y,Box_W,Box_H)",
        "excluded_ids": excluded, "candidate_task_ids": [t["id"] for t in pool],
    })
    subset_stats = {}
    for name, tasks in groups.items():
        write(output / f"subsets/{name}.json", [t["id"] for t in tasks])
        counts = Counter(t["official"]["Category"] for t in tasks)
        subset_stats[name] = {"tasks": len(tasks), "panoramas": len({t["panorama"] for t in tasks}),
                              "categories": {k: {"count": counts[k], "fraction": counts[k] / len(tasks)}
                                             for k in CATEGORIES}}
    write(output / "task_sources.json", {t["id"]: {"subset": "original_200" if t["id"] in old_ids else "additional_200",
                                                "official_split": "test", "official_row_index": t["official_row_index"]}
                                        for t in combined})
    stats = statistics(combined, [t["official"] for t in combined], False, files)
    stats["subsets"] = subset_stats
    write(output / "statistics.json", stats)
    fingerprint_names = ["tasks/test.json", "tasks/excluded.json", "sampling.json"]
    fp = {p: sha(output / p) for p in fingerprint_names}
    fp.update({k: v["sha256"] for k, v in files.items()})
    metadata = {**om, "dataset": "APRS_Test_SmallFOV_400", "panoramas": files,
                "dataset_sha256": fingerprint(fp), "fingerprint_json_files": fingerprint_names,
                "integrity": {"verified_panorama_copies": len(files), "verified_best_poses": 400,
                              "partition_total": 400, "all_rows_preserved": True}}
    write(output / "metadata.json", metadata)
    from evaluation.aprs_test import load_full_selection
    catalog = load_full_selection(output)  # CPU file parser only; no model, server or rollout.
    assert list(catalog["tasks"]) == [t["id"] for t in combined]
    assert combined[:200] == old
    assert inventory(original) == before
    assert all(sha(Path(p)) == digest for p, digest in protected.items())
    overlap_names = sorted({t["panorama"] for t in old} & {t["panorama"] for t in added})
    overlap_hashes = sorted({scene_hashes[t["panorama"]] for t in old} & {scene_hashes[t["panorama"]] for t in added})
    report = {"subsets": subset_stats, "official_test_tasks": len(rows), "official_valid_annotations": sum(e is None for e in valid_jobs.values()),
              "released_small_fov_eligible": len(available), "candidate_pool": len(pool), "seed": 42,
              "scene_overlap_original_additional_names": overlap_names,
              "scene_overlap_original_additional_hashes": overlap_hashes, "training_overlap": train_checks,
              "missing_images": 0, "missing_annotations": 0, "duplicate_tasks": 0,
              "original_tasks_full_record_equal": True, "original_dataset_before_after_equal": True,
              "copied_original_assets_verified_before_extension": True, "independent_copies": True,
              "original_dataset_file_count": len(before), "compatibility_loader_tasks": len(catalog["tasks"]),
              "original_source": str(original), "official_test_sha256": sha(test_parquet),
              "dataset_sha256": metadata["dataset_sha256"], "protected_training_manifests": protected}
    write(output / "construction/validation.json", report)
    lines = ["# APRS SmallFOV Test400 构建报告", "", "仅构建数据与CPU完整性验证；未运行模型、推理、闭环或GPU。", "",
             f"官方 Test：{len(rows)}条；现存几何筛选合格：{len(available)}条；排除原任务与等价重复后候选：{len(pool)}条。",
             "沿源 tasks/test.json 顺序去除原200个ID及等价任务，固定 random.Random(42).sample(pool,200)，不调整类别、不读取模型成败结果。",
             "等价定义复用项目 task_signature，加全景内容SHA256；不同目标或不同官方初始姿态视为不同任务。", ""]
    for name, st in subset_stats.items():
        lines += [f"## {name}", f"{st['tasks']}条任务；{st['panoramas']}张独立全景（按文件名）。"]
        lines += [f"- {cat}：{v['count']}条（{v['fraction']:.1%}）。" for cat, v in st["categories"].items()]
    lines += ["", f"新旧子集同名场景重叠{len(overlap_names)}张、同内容场景重叠{len(overlap_hashes)}个。允许同一全景不同任务，未按场景排除或重采样。",
              "Train_v1/v2/v3 任务ID、等价任务、全景文件名/主干与原始图像SHA256重叠均为0；详见 construction/validation.json。",
              "原200条完整记录逐项相等；源目录所有文件操作前后SHA256及字节数一致。原始文件已全部独立复制（非硬链接），只在新目录扩充清单和元数据。",
              "沿用官方 Pt_Theta/Pt_Phi，不生成随机初始朝向；15°动作格点；FOV 52.76°×31.18°；RGB 1920×1080；EgoSphere 1920×960；256²目标框采样，可见率阈值0.8。",
              "复用现有筛选发布清单，核实与当前官方Test行及全景哈希一致；对400条重验合法最佳姿态与可见率，对所有新图解码并验证标注尺寸。",
              "原目录 metadata/statistics/sampling 在新目录对应文件中扩充；原始文件SHA256存于 construction/original_files_sha256.json；其余复制资产保持原字节。",
              "评测器 load_full_selection(Test400) 实际读取400条成功。后续用 benchmark --dataset <Test400> --task-list <Test400>/subsets/all_400.json；两个200子集亦可分别传入。此处未运行评测。",
              "task_sources.json 标记来源；subsets/*.json 为评测器可直接读取的ID数组。SHA256SUMS.json覆盖数据与报告（校验文件自身除外）；metadata.dataset_sha256沿用原发布指纹口径。"]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    size = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    with (output / "REPORT.md").open("a") as f:
        f.write(f"\n写入最终校验清单前文件逻辑大小：{size:,}字节。最终精确大小见终端统计（包括校验清单）。\n")
    write(output / "SHA256SUMS.json", inventory(output))
    final_size = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    print(json.dumps({**report, "final_logical_bytes": final_size}, ensure_ascii=False, indent=2))
    print(output / "REPORT.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path("/home/xiaofeng/datasets/APRS")
    parser.add_argument("--original", type=Path, default=base / "APRS_Test_SmallFOV_200")
    parser.add_argument("--source", type=Path, default=base / "APRS_Test_SmallFOV")
    parser.add_argument("--output", type=Path, default=base / "APRS_Test_SmallFOV_400")
    args = parser.parse_args()
    build(args.original.resolve(), args.source.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
