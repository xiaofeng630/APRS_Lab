"""Persistent human-only SmallFOV annotation sessions and ShareGPT export."""

import json
import random
from collections import Counter
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import cv2

from .geometry import Scene, box_visibility
from .session import StaleView, atomic_write, png, write_json
from .small_fov_catalog import (
    CAMERA,
    DIRECTORIES,
    STEP,
    STOP_THRESHOLD,
    camera_move,
    catalog,
    fov_outline,
    initial_pose,
    target_pose,
)
from .small_fov_layout import frame_path, migrate_layout, record_path, record_tracks

SEARCH_INTENTS = ("spatial", "semantic", "explore", "refine", "stop")


def system_prompt(step, *, numbered=True):
    return (
        "You are a panoramic visual search agent using a small-FOV camera. "
        f"Given the current RGB and {'numbered ' if numbered else ''}EgoSphere, return one JSON action. "
        'Use {"action":"move","delta_theta":<yaw>,"delta_phi":<pitch>} for relative '
        f'angles in degrees, both multiples of {step}, or '
        '{"action":"stop"} when the target is in view. '
        "Positive yaw turns right; positive pitch turns up."
    )


SYSTEM = system_prompt(STEP)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def status(record):
    return record["track"]["status"] if record else "pending"


def frame_paths(record):
    return {path for track in record_tracks(record) for frame in track["frames"] for path in frame["images"].values()}


class SmallFOVSession:
    def __init__(self, dataset, output, *, resume=True, manifest=None, translations=None):
        self.dataset, self.output = dataset, output
        self.translations = translations or {}
        if manifest is None:
            manifest = catalog(dataset, output)
        self.configuration = manifest["configuration"]
        self.step = self.configuration["action_step_deg"]
        if self.step == STEP:
            migrate_layout(output)
        self.statistics = manifest["statistics"]
        self.tasks = {t["id"]: t["official"] for t in manifest["tasks"] if t["eligibility"] == "candidate"}
        self.order = list(self.tasks)
        random.Random(self.configuration["scheduling_seed"]).shuffle(self.order)
        self.records = {p.parent.name: read_json(p) for p in (output / "tasks").glob("train-*/trajectory.json")
                        if p.parent.name in self.tasks}
        if any(record.get("action_step_deg", STEP) != self.step for record in self.records.values()):
            raise ValueError("已有轨迹的步长与当前标注协议不一致")
        referenced = set().union(*(frame_paths(record) for record in self.records.values()))
        task_dirs = [output / "tasks" / task_id for task_id in self.tasks
                     if (output / "tasks" / task_id).is_dir()]
        for task_dir in task_dirs:
            for path in (task_dir / "frames").glob("*.png"):
                if path.relative_to(output).as_posix() not in referenced:
                    path.unlink()
        for directory in (output, *(output / name for name in DIRECTORIES), *task_dirs,
                          *(task_dir / "frames" for task_dir in task_dirs)):
            for path in directory.glob(".pending-*"):
                path.unlink()
        self.task_id = self.scene = None
        self.assistance = False
        self.free_browse = False
        self.filters = {"category": "", "scene": "", "status": "pending", "page": 0}
        self.revision = uuid4().hex
        self.notice = ""
        self.cursor = output / "metadata/session.json"
        if not resume:
            return
        export_metadata = output / "metadata/export.json"
        if export_metadata.is_file() and read_json(export_metadata).get("image_paths_relative_to") != "sft":
            self.export()
        if self.cursor.exists():
            cursor = read_json(self.cursor)
            self.filters = cursor["filters"]
            if cursor["active"] in self.tasks:
                self.open(cursor["active"])
        else:
            self.next_task()

    @property
    def record(self):
        return self.records[self.task_id]

    @property
    def track(self):
        return self.record["track"]

    def save_cursor(self, task_id, filters=None):
        write_json(self.cursor, {"active": task_id, "filters": self.filters if filters is None else filters})

    def commit(self, task_id, record):
        previous = self.records.get(task_id)
        write_json(self.output / record_path(task_id), record)
        self.records[task_id] = record
        if previous:
            for path in frame_paths(previous) - frame_paths(record):
                (self.output / path).unlink(missing_ok=True)

    def save_frame(self, task_id, scene, orientation, index):
        rgb = scene.observe(orientation, index)
        frame_id = uuid4().hex
        images = {}
        for kind, pixels in (("rgb", rgb), ("raw", scene.memory.rgb),
                             ("egosphere", scene.memory.render_numbered())):
            relative = frame_path(task_id, frame_id, kind)
            path = self.output / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(path, png(pixels))
            images[kind] = relative.as_posix()
        return {"pose": orientation, "images": images, "action": None}

    def replay(self, scene, frames):
        scene.clear()
        for index, frame in enumerate(frames, 1):
            rgb = cv2.imread(str(self.output / frame["images"]["rgb"]), cv2.IMREAD_COLOR)
            if rgb is None:
                raise OSError("无法恢复已保存的 RGB")
            scene.observe(frame["pose"], index, rgb=cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))

    def open(self, task_id):
        if task_id == self.task_id:
            self.assistance, self.free_browse = True, False
            return
        row = self.tasks[task_id]
        relative = f"panoramas/{row['Filename']}"
        destination = self.output / relative
        if not destination.exists():
            atomic_write(destination, (self.dataset / row["image_path"]).read_bytes())
        scene = Scene(self.output, {**row, "image_path": relative})
        if task_id not in self.records:
            frame = self.save_frame(task_id, scene, initial_pose(row), 1)
            record = {"task_id": task_id, "panorama": relative, "assisted": False,
                      "track": {"status": "draft", "frames": [frame]}, "history": [], "published": None}
            if self.step != STEP:
                record["action_step_deg"] = self.step
            self.commit(task_id, record)
        else:
            record = self.records[task_id]
            self.replay(scene, record["track"]["frames"])
        self.save_cursor(task_id)
        self.task_id, self.scene = task_id, scene
        self.assistance, self.free_browse = True, False

    def matching(self, task_id):
        row = self.tasks[task_id]
        return (not self.filters["category"] or row["Category"] == self.filters["category"]) and (
            self.filters["scene"].casefold() in row["Filename"].casefold())

    def next_task(self):
        previous = self.tasks[self.task_id]["Filename"] if self.task_id else None
        options = [key for key in self.order if key not in self.records and self.matching(key)]
        loads = Counter(self.tasks[key]["Filename"] for key in self.records)
        if options:
            self.open(min(options, key=lambda key: (
                self.tasks[key]["Filename"] == previous, loads[self.tasks[key]["Filename"]])))
        else:
            self.notice = "当前筛选下的待标注任务已完成。可在任务列表中查看草稿或已保存轨迹。"

    def state(self):
        filtered = [key for key in self.order if self.matching(key)
                    and self.filters["status"] in ("", status(self.records.get(key)))]
        first = self.filters["page"] * 50
        counts = dict(Counter(status(record) for record in self.records.values()))
        counts["pending"] = len(self.tasks) - len(self.records)
        state = {"revision": self.revision, "notice": self.notice, "progress": counts, "camera": CAMERA,
                 "action_step_deg": self.step,
                 "total": len(self.tasks), "filters": self.filters, "match_count": len(filtered),
                 "categories": sorted(self.statistics["candidates"]["categories"]),
                 "tasks": [{"id": key, "scene": self.tasks[key]["Filename"],
                            "category": self.tasks[key]["Category"], "status": status(self.records.get(key))}
                           for key in filtered[first:first + 50]], "active": None}
        if self.task_id:
            row, track = self.tasks[self.task_id], self.track
            stop = track["frames"][-1].get("stop")
            state["active"] = {"id": self.task_id, "description": row["Description"], "category": row["Category"],
                               "description_zh": self.translations.get(row["Description"]),
                               "status": track["status"], "assisted": self.record["assisted"],
                               "assistance": self.assistance, "free_browse": self.free_browse,
                               "pose": track["frames"][-1]["pose"],
                               "steps": len(track["frames"]) - 1, "stop": stop,
                               "timeline": [{"pose": frame["pose"], "action": frame["action"],
                                             "search_intent": frame.get("search_intent")}
                                            for frame in track["frames"]]}
        return state

    def preview_move(self, body):
        if not self.task_id or self.track["status"] != "draft":
            raise ValueError("当前轨迹状态不支持旋转预览")
        first, current = self.track["frames"][0], self.track["frames"][-1]
        initial_yaw = first["pose"]["yaw_deg"]
        action, after = camera_move(current["pose"], body, initial_yaw, step=self.step)
        return {"action": action, "pose": after, "outline": fov_outline(after, initial_yaw)}

    def image(self, kind, revision, step=None):
        if revision != self.revision:
            raise StaleView("画面已更新")
        if not self.task_id:
            raise ValueError("请先打开任务")
        if kind == "source_panorama":
            if not self.free_browse:
                raise ValueError("请先开启自由浏览")
            return (self.output / self.record["panorama"]).read_bytes()
        if kind in ("rgb", "egosphere", "raw"):
            frames = self.track["frames"]
            index = len(frames) - 1 if step is None else int(step)
            if not 0 <= index < len(frames):
                raise ValueError("所选观测不存在")
            return (self.output / frames[index]["images"][kind]).read_bytes()
        if not self.assistance:
            raise ValueError("请先进入辅助标注模式")
        self.mark_assisted()
        if kind == "target_view":
            return png(self.scene.render_rgb(target_pose(self.tasks[self.task_id])))
        return png(self.scene.preview(self.track["frames"][-1]["pose"], [],
                                      {"panorama": True, "target": True, "grid_trail": False}))

    def mark_assisted(self):
        if not self.record["assisted"]:
            self.commit(self.task_id, {**self.record, "assisted": True})

    def edit(self, operation, body):
        record = deepcopy(self.record)
        track = record["track"]
        frames = track["frames"]
        last = frames[-1]
        orientation = last["pose"]
        current = track["status"]
        intent = body.get("search_intent") if operation in ("move", "stop") else None
        if intent not in (None, "", *SEARCH_INTENTS):
            raise ValueError("无效的搜索意图")
        if operation in ("assistance", "free_browse"):
            if type(body.get("enabled")) is not bool:
                raise ValueError("辅助模式状态无效")
            if body["enabled"]:
                self.mark_assisted()
            if operation == "free_browse":
                self.free_browse = body["enabled"]
            else:
                self.assistance = body["enabled"]
            return
        if operation == "edit":
            if current not in ("completed", "skipped", "failed"):
                raise ValueError("当前轨迹可以直接编辑")
            if current in ("skipped", "failed"):
                record["history"].append({**deepcopy(track), "assisted": record["assisted"]})
            track["status"] = "draft"
            last.pop("stop", None)
            last.pop("search_intent", None)
            last["action"] = None
        elif current in ("completed", "skipped"):
            raise ValueError("请先打开编辑")
        elif operation == "move" and current == "draft":
            action, after = camera_move(orientation, body, frames[0]["pose"]["yaw_deg"], step=self.step)
            if action["delta_theta"] == action["delta_phi"] == 0:
                self.notice = "点击吸附到当前朝向，步数保持原值。"
                return
            last["action"] = action
            frames.append(self.save_frame(self.task_id, self.scene, after, len(frames) + 1))
        elif operation == "stop" and current == "draft":
            fraction = box_visibility(self.tasks[self.task_id],
                orientation["yaw_deg"], orientation["pitch_deg"])
            passed = fraction >= STOP_THRESHOLD
            last.update(action={"action": "stop"}, stop={"visible_fraction": fraction, "passed": passed})
            track["status"] = "ready" if passed else "failed"
        elif operation in ("undo", "restart"):
            if current == "failed":
                record["history"].append({**deepcopy(track), "assisted": record["assisted"]})
            if operation == "restart":
                del frames[1:]
            elif last["action"] is None and len(frames) > 1:
                frames.pop()
            frames[-1].pop("stop", None)
            frames[-1].pop("search_intent", None)
            frames[-1]["action"] = None
            track["status"] = "draft"
            self.replay(self.scene, frames)
        elif operation == "skip":
            if current == "failed":
                record["history"].append({**deepcopy(track), "assisted": record["assisted"]})
            track["status"] = "skipped"
        elif operation == "save" and current in ("ready", "failed"):
            if current == "ready":
                track["status"] = "completed"
                if record["published"]:
                    record["history"].append(record["published"])
                record["published"] = {**deepcopy(track), "assisted": record["assisted"]}
        else:
            raise ValueError("当前轨迹状态不支持此操作")
        if intent:
            last["search_intent"] = intent
        self.commit(self.task_id, record)
        if operation == "restart":
            self.assistance, self.free_browse = True, False
        if operation in ("skip", "save"):
            self.notice = "轨迹已保存。" if operation == "save" else "已记录跳过。"
            self.next_task()

    def apply(self, body):
        if body.get("revision") != self.revision:
            raise StaleView("标注进度已更新，请重试")
        operation = body.get("operation")
        immersive = body.get("surface") == "vr"
        if immersive and self.free_browse and operation in ("preview", "move", "stop"):
            raise ValueError("退出自由浏览后再记录动作")
        if operation == "preview":
            return self.preview_move(body)
        self.notice = ""
        try:
            if operation == "filter":
                filters = {key: body.get(key) for key in self.filters}
                if (filters["category"] not in ["", *self.statistics["candidates"]["categories"]]
                        or not isinstance(filters["scene"], str) or len(filters["scene"]) > 128
                        or filters["status"] not in ("", "pending", "draft", "ready", "failed", "completed", "skipped")
                        or type(filters["page"]) is not int or not 0 <= filters["page"] <= len(self.tasks) // 50):
                    raise ValueError("筛选参数无效")
                self.save_cursor(self.task_id, filters)
                self.filters = filters
            elif operation == "open":
                task_id = body.get("id")
                if not isinstance(task_id, str) or task_id not in self.tasks:
                    raise ValueError("任务不存在")
                self.open(task_id)
            elif operation == "next":
                self.next_task()
            elif operation == "export":
                counts = self.export()
                self.notice = f"SFT 导出完成。盲搜 {counts['blind']} 步，辅助 {counts['assisted']} 步。"
            elif self.task_id:
                self.edit(operation, body)
            else:
                raise ValueError("请先打开任务")
        except OSError:
            if self.task_id:
                self.replay(self.scene, self.track["frames"])
            self.revision = uuid4().hex
            raise
        self.revision = uuid4().hex
        return self.state()

    def export(self):
        rows = {"blind": [], "assisted": []}
        prompt = system_prompt(self.step)
        for key, record in sorted(self.records.items()):
            track = record["published"]
            if track is None:
                continue
            row = self.tasks[key]
            bucket = "assisted" if track["assisted"] else "blind"
            for index, frame in enumerate(track["frames"], 1):
                rows[bucket].append({
                    "sample_id": f"{key}-{index:04d}", "scene_id": row["Filename"], "trajectory_id": key,
                    "step": index, "orientation_deg": list(frame["pose"].values()), "assisted": track["assisted"],
                    "images": [(Path("..") / frame["images"][kind]).as_posix() for kind in ("rgb", "egosphere")],
                    "system": prompt, "conversations": [
                        {"from": "human", "value": "Current observation: <image>\nEgoSphere: <image>\n"
                                                   f"Referring instruction: {row['Description']}"},
                        {"from": "gpt", "value": json.dumps(frame["action"], separators=(",", ":"))},
                    ],
                })
        info = {}
        registry = "aprs_small_fov" if self.step == STEP else f"aprs_small_fov_{self.step}deg"
        for bucket, examples in rows.items():
            filename = f"{bucket}.jsonl"
            payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in examples)
            atomic_write(self.output / "sft" / filename, payload.encode())
            info[f"{registry}_{bucket}"] = {
                "file_name": filename, "formatting": "sharegpt",
                "columns": {"messages": "conversations", "system": "system", "images": "images"}}
        write_json(self.output / "sft/dataset_info.json", info)
        counts = {key: len(examples) for key, examples in rows.items()}
        write_json(self.output / "metadata/export.json",
                   {"samples": counts, "camera": CAMERA, "image_paths_relative_to": "sft",
                    "action_step_deg": self.step})
        return counts
