"""Read the shared APRS manual-review reservation without loading a model."""

import json

QUEUE_FILE = "manual-review-queue.json"
PROGRESS_FILE = "manual-review-progress.json"
BUCKETS = ("failed", "timed_out")
SPLITS = ("train", "test")


def read_queue(root):
    path = root / QUEUE_FILE
    if not path.exists():
        return None
    queue = json.loads(path.read_text(encoding="utf-8"))
    if queue["schema_version"] != 1 or type(queue["ready"]) is not bool:
        raise ValueError(f"Unsupported manual review queue: {path}")
    seen = set()
    for task in queue["tasks"]:
        split, row, bucket = task["split"], task["parquet_row_index"], task["bucket"]
        if (split not in SPLITS or split not in queue["sources"] or type(row) is not int or row < 0
                or row >= queue["sources"][split]["rows"] or bucket not in BUCKETS
                or task["id"] != f"{split}:{row}" or task["id"] in seen):
            raise ValueError(f"Invalid manual review task: {task}")
        seen.add(task["id"])
    return queue
