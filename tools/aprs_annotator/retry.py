"""Human-only annotation and teacher-compatible export for reserved APRS rows."""

import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from PIL import Image

from data_builder.aprs_manual_queue import PROGRESS_FILE
from data_builder.aprs_search import (
    HEIGHT,
    HFOV,
    MEMORY_SIZE,
    PITCH_DELTAS,
    STOP_VISIBLE_FRACTION,
    VFOV,
    WIDTH,
    YAW_DELTAS,
)

from .geometry import move_to
from .prepare_retry import digest
from .session import Session, write_json


class RetrySession(Session):
    retry = True
    camera = (HFOV, VFOV, (WIDTH, HEIGHT))

    def __init__(self, dataset, root, queue, translations=None):
        self.dataset, self.output = dataset.resolve(), root.resolve()
        if not queue or not queue["ready"]:
            raise ValueError("专项待标注清单尚未完成归档和校验")
        self.translations = translations or {}
        self.rows = {}
        self.tasks = [(item["split"], item["parquet_row_index"], item["bucket"]) for item in queue["tasks"]]
        for split in {task[0] for task in self.tasks}:
            parquet = self.dataset / "data" / f"{split}.parquet"
            origin = queue["sources"][split]
            if digest(parquet) != origin["sha256"]:
                raise ValueError(f"专项待标注清单的 Parquet 校验不匹配：{parquet}")
            self.rows[split] = pq.read_table(parquet).to_pylist()
            if len(self.rows[split]) != origin["rows"]:
                raise ValueError(f"专项待标注清单的 Parquet 行数不匹配：{parquet}")
        self.index = 0
        self.refresh_progress()
        for split in self.rows:
            (self.output / ".manual-review-drafts" / split).mkdir(parents=True, exist_ok=True)
        self.advance()

    def task_directory(self, split, row):
        return self.output / ".manual-review-drafts" / split / f"row-{row:06d}"

    def result_directory(self, split, row, bucket):
        return self.output / split / bucket / f"row-{row:06d}"

    def task_status(self, split, row, bucket):
        if self.result_directory(split, row, "success").exists():
            return "superseded_by_success"
        destination = self.result_directory(split, row, bucket)
        if destination.exists():
            marker = json.loads((destination / "task.json").read_text(encoding="utf-8"))
            if (marker.get("id"), marker.get("status"), marker.get("action_source")) != (
                    f"{split}:{row}", "pending_review", "human"):
                raise ValueError(f"任务目录已存在，无法确认是本次人工结果：{destination}")
            return "pending_review"
        return "remaining"

    def is_finished(self, split, row, bucket):
        return self.task_status(split, row, bucket) != "remaining"

    def refresh_progress(self):
        tasks = {}
        counts = Counter()
        for split, row, bucket in self.tasks:
            status = self.task_status(split, row, bucket)
            counts[status] += 1
            tasks[f"{split}:{row}"] = {"status": status, "bucket": bucket,
                                     "directory": f"{split}/{bucket}/row-{row:06d}"}
        self.review_progress = {"total": len(self.tasks), "annotated": counts["pending_review"],
                                "remaining": counts["remaining"], "superseded": counts["superseded_by_success"]}
        write_json(self.output / PROGRESS_FILE, {**self.review_progress, "tasks": tasks})

    def state(self):
        result = super().state()
        result.update(self.review_progress, threshold=STOP_VISIBLE_FRACTION)
        if self.doc is not None:
            result["bucket"] = self.tasks[self.index][2]
        return result

    def observation_metrics(self, orientation):
        return self.scene.metrics

    def memory_image(self):
        return self.scene.memory.render()

    def click_move(self, current, u, v):
        return move_to(current, u, v, action_space=(YAW_DELTAS, PITCH_DELTAS))

    def finish(self, operation):
        if operation != "save" or not self.stopped:
            raise ValueError("专项标注须由人工确认 STOP 后保存")
        split, row, bucket = self.tasks[self.index]
        if self.task_status(split, row, bucket) == "remaining":
            self.export(split, row, bucket)
        self.refresh_progress()

    def export(self, split, row, bucket):
        destination = self.result_directory(split, row, bucket)
        doc = self.doc
        annotation = doc["annotation"]
        task_id = f"{split}:{row}"
        identity = {"id": task_id, "split": split, "parquet_row_index": row, "status": "pending_review",
                    "review_status": "pending_review", "action_source": "human", "original_bucket": bucket,
                    "outcome": "stopped", "error": None, "failure_kind": None, "moves": len(doc["steps"]) - 1,
                    "api_seconds": 0.0, "models": [],
                    "usage": {"requests": 0, "responses_with_usage": 0, "requests_without_usage": 0},
                    "max_visible_fraction": max(obs["box_visible_fraction"] for obs in doc["observations"])}
        with TemporaryDirectory(prefix=".human-", dir=destination.parent) as temporary:
            # Publish a fully written folder as one rename.
            staging = Path(temporary) / destination.name
            staging.mkdir()
            write_json(staging / "metadata.json", annotation)
            source = self.dataset / annotation["image_path"]
            with Image.open(source) as panorama:
                if panorama.format == "JPEG":
                    shutil.copyfile(source, staging / "panorama.jpg")
                else:
                    panorama.convert("RGB").save(staging / "panorama.jpg", quality=95)
            write_json(staging / "configuration.json", {
                "action_source": "human", "camera": {"hfov_deg": HFOV, "vfov_deg": VFOV,
                                                     "width": WIDTH, "height": HEIGHT},
                "egosphere": {"width": MEMORY_SIZE[0], "height": MEMORY_SIZE[1]},
                "action_space": {"delta_theta": YAW_DELTAS, "delta_phi": PITCH_DELTAS},
                "stop_visible_fraction": STOP_VISIBLE_FRACTION, "max_moves": None,
            })
            steps = []
            for step in doc["steps"]:
                observation = doc["observations"][step["observation_index"]]
                number = step["index"] + 1
                folder = staging / f"step-{number:02d}"
                folder.mkdir()
                for kind in ("rgb", "egosphere"):
                    shutil.copyfile(self.directory / observation[kind], folder / f"{kind}.png")
                state = {key: value for key, value in observation.items()
                         if key not in ("rgb", "egosphere", "index", "orientation", "coverage")}
                state.update(step=number, **step["before"], action=step["action"], action_source="human",
                             commanded_yaw_pitch_deg=[step["after"]["yaw_deg"], step["after"]["pitch_deg"]],
                             api=None, observation=None, reasoning=None, reasoning_content=None)
                if "requested_center" in step:
                    state["requested_center"] = step["requested_center"]
                steps.append(state)
                write_json(folder / "state.json", state)
                write_json(folder / "action.json", step["action"])
            write_json(staging / "trajectory.json", {
                **identity, "task": row + 1, "category": annotation["Category"], "instruction": doc["instruction"],
                "directory": destination.name, "initial_orientation": doc["initial_orientation"],
                "target_orientation": doc["target_orientation"], "steps": steps,
                "assistance_first_enabled_at_step": doc["assistance_first_enabled_at_step"],
            })
            write_json(staging / "task.json", identity)
            staging.rename(destination)
