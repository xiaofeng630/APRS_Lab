"""Archive legacy APRS failures and reserve them for manual annotation."""

import argparse
import json
import shutil
from contextlib import ExitStack
from hashlib import file_digest
from pathlib import Path
from tempfile import mkdtemp

import pyarrow.parquet as pq

from data_builder.aprs_manual_queue import (
    BUCKETS,
    PROGRESS_FILE,
    QUEUE_FILE,
    SPLITS,
    read_queue,
)

from .session import DATASET, output_lock, write_json

TRAJECTORIES = Path("/home/xiaofeng/datasets/APRS_Trajectories")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inventory(root):
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            value = ["symlink", str(path.readlink())]
        elif path.is_dir():
            value = ["directory"]
        elif path.is_file():
            value = ["file", path.stat().st_size, digest(path)]
        else:
            raise ValueError(f"Unsupported archive entry: {path}")
        result[str(path.relative_to(root))] = value
    return result


def task_rows(directory, split, bucket, count):
    rows = set()
    for path in sorted(directory.glob("row-*")):
        index = int(path.name.removeprefix("row-"))
        if (path.is_symlink() or not path.is_dir() or not 0 <= index < count
                or path.name != f"row-{index:06d}"):
            raise ValueError(f"Invalid task directory: {path}")
        marker = json.loads((path / "task.json").read_text(encoding="utf-8"))
        expected = (f"{split}:{index}", split, index, bucket)
        if tuple(marker[key] for key in ("id", "split", "parquet_row_index", "status")) != expected:
            raise ValueError(f"Task identity or status disagrees with its directory: {path}")
        rows.add(index)
    return rows


def prepare(root, dataset):
    root, dataset = root.resolve(strict=True), dataset.resolve(strict=True)
    if root.is_relative_to(dataset) or dataset.is_relative_to(root):
        raise ValueError("Trajectory output and the source dataset must be separate")
    splits = [split for split in SPLITS if (root / split).is_dir()]
    if not splits:
        raise ValueError(f"No APRS split directories in {root}")
    with ExitStack() as locks:
        for split in splits:
            split_dir = root / split
            if split_dir.is_symlink() or any((split_dir / name).is_symlink()
                                             for name in (*BUCKETS, "success", "progress.json", "source.json", ".lock")):
                raise ValueError(f"Refusing a symlinked split or bucket: {split_dir}")
            locks.enter_context(output_lock(split_dir))
        if read_queue(root) is not None:
            raise ValueError("A manual-review queue already exists; its data will not be archived again")

        sources, tasks, before, checksums = {}, [], {}, {}
        for split in splits:
            split_dir = root / split
            parquet = dataset / "data" / f"{split}.parquet"
            source = {"parquet": str(parquet), "sha256": digest(parquet), "rows": pq.ParquetFile(parquet).metadata.num_rows}
            if json.loads((split_dir / "source.json").read_text()) != source:
                raise ValueError(f"Source Parquet does not match {split_dir / 'source.json'}")
            sources[split] = source
            rows = {bucket: task_rows(split_dir / bucket, split, bucket, source["rows"])
                    for bucket in ("success", *BUCKETS)}
            both = rows["failed"] & rows["timed_out"]
            excluded = (rows["failed"] | rows["timed_out"]) & rows["success"]
            for index in sorted((rows["failed"] | rows["timed_out"]) - excluded):
                buckets = [bucket for bucket in BUCKETS if index in rows[bucket]]
                tasks.append({"id": f"{split}:{index}", "split": split, "parquet_row_index": index,
                              "bucket": buckets[0], "original_buckets": buckets})
            before[split] = {**{bucket: len(indices) for bucket, indices in rows.items()},
                             "cross_bucket_duplicates": len(both), "excluded_success": len(excluded)}
            checksums[split] = {bucket: inventory(split_dir / bucket) for bucket in ("success", *BUCKETS)}
            checksums[split]["progress.json"] = digest(split_dir / "progress.json")

        archive = Path(mkdtemp(prefix="manual-review-archive-", dir=root))
        for split in splits:
            original, copy = root / split, archive / split
            copy.mkdir()
            for bucket in BUCKETS:
                shutil.copytree(original / bucket, copy / bucket, symlinks=True)
                if inventory(copy / bucket) != checksums[split][bucket]:
                    raise OSError(f"Archive verification failed: {copy / bucket}")
            for name in ("progress.json", "source.json"):
                shutil.copy2(original / name, copy / name)
                if digest(copy / name) != digest(original / name):
                    raise OSError(f"Archive verification failed: {copy / name}")
        write_json(archive / "checksums.json", checksums)

        # Reserve the rows before removing anything from their old buckets.
        queue = {"schema_version": 1, "ready": False, "archive": str(archive), "sources": sources, "tasks": tasks}
        write_json(root / QUEUE_FILE, queue)
        displaced = archive / ".displaced"
        displaced.mkdir()
        for split in splits:
            holding = displaced / split
            holding.mkdir()
            for bucket in BUCKETS:
                original = root / split / bucket
                original.rename(holding / bucket)
                original.mkdir()
        for split in splits:
            original = root / split
            if inventory(original / "success") != checksums[split]["success"]:
                raise OSError(f"Success integrity check failed: {original / 'success'}")
            if digest(original / "progress.json") != checksums[split]["progress.json"]:
                raise OSError(f"Teacher progress changed unexpectedly: {original / 'progress.json'}")
            if any(any((original / bucket).iterdir()) for bucket in BUCKETS):
                raise OSError(f"Expected empty retry directories: {original}")
        shutil.rmtree(displaced)

        after = {split: {"success": counts["success"], "failed": 0, "timed_out": 0,
                         "queued": sum(task["split"] == split for task in tasks)}
                 for split, counts in before.items()}
        summary = {"archive": str(archive), "before": before, "after": after,
                   "verified_success_files": sum(sum(item[0] == "file" for item in split["success"].values())
                                                 for split in checksums.values())}
        write_json(archive / "summary.json", summary)
        write_json(root / PROGRESS_FILE, {
            "total": len(tasks), "annotated": 0, "remaining": len(tasks), "superseded": 0,
            "tasks": {task["id"]: {"status": "remaining", "bucket": task["bucket"],
                                  "directory": f'{task["split"]}/{task["bucket"]}/row-{task["parquet_row_index"]:06d}'}
                      for task in tasks},
        })
        queue["ready"] = True
        write_json(archive / QUEUE_FILE, queue)
        write_json(root / QUEUE_FILE, queue)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", type=Path, default=TRAJECTORIES)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    args = parser.parse_args()
    print(json.dumps(prepare(args.trajectories, args.dataset), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
