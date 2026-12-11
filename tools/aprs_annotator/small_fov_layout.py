"""Migrate legacy SmallFOV records to per-task directories under the output lock."""

import json
from pathlib import Path

from .session import write_json

IMAGE_NAMES = {"rgb": "rgb", "raw": "egosphere_raw", "egosphere": "egosphere_numbered"}
LEGACY_IMAGES = {"rgb": "observations", "raw": "egosphere_raw", "egosphere": "egosphere_numbered"}


def frame_path(task_id, frame_id, kind):
    return Path("tasks") / task_id / "frames" / f"{frame_id}_{IMAGE_NAMES[kind]}.png"


def record_path(task_id):
    return Path("tasks") / task_id / "trajectory.json"


def record_tracks(record):
    return [record["track"], *record["history"], *([record["published"]] if record["published"] else [])]


def migrate_layout(output):
    legacy = output / "trajectories"
    if not legacy.is_dir():
        return
    backup = output / "metadata/layout-v1-backup"
    backup.mkdir(exist_ok=True)
    record_paths = {}
    for path in sorted(legacy.glob("train-*.json")):
        task_id = path.stem
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["task_id"] != task_id:
            raise ValueError(f"旧轨迹 ID 与文件名不一致：{path}")
        for track in record_tracks(record):
            for frame in track["frames"]:
                for kind, value in frame["images"].items():
                    old = Path(value)
                    if old.parts != (LEGACY_IMAGES[kind], task_id, old.name) or old.suffix != ".png":
                        raise ValueError(f"旧轨迹图像路径无效：{value}")
                    source = output / old
                    if not source.exists():
                        source = backup / old
                    relative = frame_path(task_id, old.stem, kind)
                    destination = output / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.exists():
                        if not destination.samefile(source):
                            raise ValueError(f"迁移目标已存在且指向不同图像：{destination}")
                    else:
                        destination.hardlink_to(source)
                    frame["images"][kind] = relative.as_posix()
        relative = record_path(task_id)
        write_json(output / relative, record)
        record_paths[task_id] = relative.as_posix()

    index = output / "metadata/annotation_index.json"
    if index.is_file():
        snapshot = json.loads(index.read_text(encoding="utf-8"))
        for row in snapshot["annotated_tasks"]:
            if row["task_id"] in record_paths:
                row["record"] = record_paths[row["task_id"]]
        write_json(index, snapshot)

    # Move the old record directory last, so a retry can use it to rebuild
    # references even if one or more image directories have already moved.
    for directory in (*LEGACY_IMAGES.values(), "trajectories"):
        source = output / directory
        if source.exists():
            source.rename(backup / directory)
