"""Autosaved, single-writer annotation sessions."""

import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import cv2
import pyarrow.parquet as pq

from data_builder.aprs_rows import indexed_rows

from .geometry import (
    ERP_SIZE,
    HFOV,
    RGB_SIZE,
    VFOV,
    Scene,
    box_visibility,
    move_to,
    pose,
)

DATASET = Path("/home/xiaofeng/datasets/APRS_dataset")
OUTPUT = Path(__file__).resolve().parents[2] / "datasets/manual_annotations/aprs"
CACHE = Path(__file__).resolve().parents[2] / ".cache/aprs_annotator"
TRANSLATIONS = CACHE / "descriptions.zh-CN.json"
ASSISTANCE_OPTIONS = ("panorama", "target", "visibility", "target_view")
DISPLAY_OPTIONS = (*ASSISTANCE_OPTIONS, "grid_trail")


@contextmanager
def output_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit(f"已有标注服务在使用 {output}") from error
        yield


def atomic_write(path, payload):
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
            temp = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def write_json(path, doc):
    atomic_write(path, (json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode())


def load_translations(path):
    if not path.exists():
        return {}
    translations = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(translations, dict) or any(not isinstance(value, str) for value in translations.values()):
        raise ValueError(f"中文译文缓存必须是英文原文到中文译文的 JSON 对象：{path}")
    return translations


def png(rgb):
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise OSError("PNG 编码失败")
    return encoded.tobytes()


class StaleView(ValueError):
    pass


class Session:
    camera = (HFOV, VFOV, RGB_SIZE)
    retry = False
    stop_threshold = None

    def __init__(self, dataset, output, translations=None):
        self.dataset, self.output = dataset.resolve(), output.resolve()
        self.translations = translations or {}
        # Keep output independent even when paths are customized via the CLI.
        if self.output.is_relative_to(self.dataset):
            raise SystemExit("标注目录必须位于原始数据集之外")
        parquet = self.dataset / "data/train.parquet"
        source = {"dataset": str(self.dataset), "parquet": "data/train.parquet",
                  "parquet_sha256": sha256(parquet.read_bytes()).hexdigest()}
        source_path = self.output / "source.json"
        if source_path.exists():
            if json.loads(source_path.read_text()) != source:
                raise SystemExit("输出目录已关联到另一份 APRS 数据集")
        else:
            write_json(source_path, source)
        self.rows = {"train": dict(indexed_rows(pq.read_table(parquet).to_pylist()))}
        self.tasks = [("train", index, None) for index in self.rows["train"]]
        self.index = 0
        self.advance()

    def task_directory(self, split, row):
        return self.output / f"{split}_{row:06d}"

    def is_finished(self, split, row, bucket):
        return False

    def advance(self):
        self.doc = None
        self.scene = None
        self.target_preview = None
        self.problem = None
        self.display = dict.fromkeys(DISPLAY_OPTIONS, False)
        self.display["visibility"] = self.retry or self.stop_threshold is not None
        self.revision = uuid4().hex
        while self.index < len(self.tasks):
            split, index, bucket = self.tasks[self.index]
            if self.is_finished(split, index, bucket):
                self.index += 1
                continue
            self.directory = self.task_directory(split, index)
            path = self.directory / "trajectory.json"
            if not path.exists():
                row = self.rows[split][index]
                hfov, vfov, rgb_size = self.camera
                self.doc = {
                    "schema_version": 1, "split": split, "parquet_row_index": index,
                    "status": "draft", "annotation": row, "instruction": row["Description"],
                    "initial_orientation": pose(row["Pt_Theta"], row["Pt_Phi"]),
                    "target_orientation": pose(row["Box_Theta"], row["Box_Phi"]),
                    "camera": {"hfov_deg": hfov, "vfov_deg": vfov, "rgb_size": rgb_size,
                               "egosphere_size": ERP_SIZE, "egosphere_center": "initial_yaw",
                               "pitch_bounds_deg": [-90, 90]},
                    "assistance_first_enabled_at_step": dict.fromkeys(ASSISTANCE_OPTIONS),
                    "observations": [], "steps": [],
                }
                return
            doc = json.loads(path.read_text())
            self.clean_frames(doc)
            if doc["status"] == "draft":
                doc["assistance_first_enabled_at_step"].setdefault("target_view", None)
                self.doc = doc
                return
            self.index += 1

    @property
    def stopped(self):
        return bool(self.doc["steps"] and self.doc["steps"][-1]["action"]["action"] == "stop")

    def clean_frames(self, doc):
        keep = {item[key] for item in doc["observations"] for key in ("rgb", "egosphere")}
        for path in (self.directory / "frames").glob("*.png"):
            if str(path.relative_to(self.directory)) not in keep:
                path.unlink()
        for directory in (self.directory, self.directory / "frames"):
            for path in directory.glob(".pending-*"):
                path.unlink()

    def persist(self, doc):
        self.directory.mkdir(exist_ok=True)
        write_json(self.directory / "trajectory.json", doc)
        self.doc = doc
        self.revision = uuid4().hex

    def observation_metrics(self, orientation):
        return {"box_visible_fraction": box_visibility(
            self.scene.row, orientation["yaw_deg"], orientation["pitch_deg"])}

    def memory_image(self):
        return self.scene.memory.rgb

    def observe(self, orientation, index):
        return self.scene.observe(orientation, index)

    def capture(self, doc, orientation):
        index = len(doc["observations"])
        rgb = self.observe(orientation, index)
        images = {
            "rgb": f"frames/{index:06d}_rgb.png",
            "egosphere": f"frames/{index:06d}_egosphere.png",
        }
        self.directory.mkdir(exist_ok=True)
        (self.directory / "frames").mkdir(exist_ok=True)
        for kind, pixels in (("rgb", rgb), ("egosphere", self.memory_image())):
            atomic_write(self.directory / images[kind], png(pixels))
        doc["observations"].append({
            "index": index, "orientation": orientation, **images,
            "coverage": self.scene.memory.coverage,
            **self.observation_metrics(orientation),
        })

    def ensure_scene(self):
        if self.doc is None or self.problem or self.scene is not None:
            return
        try:
            scene = Scene(self.dataset, self.doc["annotation"], self.camera, self.retry)
        except (OSError, ValueError) as error:
            self.problem = str(error)
            return
        self.scene = scene
        try:
            observations = self.doc["observations"]
            if observations:
                for item in observations:
                    if not all((self.directory / item[key]).is_file() for key in ("rgb", "egosphere")):
                        raise OSError("已保存的观测图像缺失，请检查标注目录")
                    self.observe(item["orientation"], item["index"])
            else:
                self.clean_frames(self.doc)
                doc = deepcopy(self.doc)
                self.capture(doc, doc["initial_orientation"])
                self.persist(doc)
        except Exception:
            self.scene = None
            raise

    def state(self):
        self.ensure_scene()
        result = {"revision": self.revision, "total": len(self.tasks), "done": self.doc is None,
                  "retry": self.retry}
        if self.doc is None:
            return result
        doc = self.doc
        current = doc["observations"][-1] if doc["observations"] else None
        result.update(row=doc["parquet_row_index"], split=doc["split"], instruction=doc["instruction"], initial=doc["initial_orientation"],
                      instruction_zh=self.translations.get(doc["instruction"]),
                      current=current["orientation"] if current else None, stopped=self.stopped,
                      moves=max(0, len(doc["observations"]) - 1), actions=len(doc["steps"]),
                      coverage=current["coverage"] if current else None, display=self.display.copy(),
                      box_visibility=current["box_visible_fraction"] if current and self.display["visibility"] else None,
                      problem=self.problem)
        return result

    def image(self, kind, revision):
        if revision != self.revision:
            raise StaleView("画面已更新")
        if self.scene is None:
            raise ValueError("当前没有可显示观测")
        doc = self.doc
        current = doc["observations"][-1]
        if kind == "panorama":
            return png(self.scene.preview(current["orientation"], doc["steps"], self.display))
        if kind == "target_view":
            if not self.display["target_view"]:
                raise ValueError("请先打开目标参考视角")
            if self.target_preview is None:
                self.target_preview = png(self.scene.render_rgb(doc["target_orientation"]))
            return self.target_preview
        return (self.directory / current[kind]).read_bytes()

    def finish(self, operation):
        if operation == "save" and not self.doc["steps"]:
            raise ValueError("请先标注至少一个动作")
        doc = deepcopy(self.doc)
        doc["status"] = "saved" if operation == "save" else "skipped"
        if self.problem:
            doc["skip_reason"] = self.problem
        self.persist(doc)

    def click_move(self, current, u, v):
        return move_to(current, u, v)

    def requested_move(self, current, request):
        return self.click_move(current, request.get("u"), request.get("v"))

    def apply(self, request):
        self.ensure_scene()
        if request.get("revision") != self.revision:
            raise StaleView("标注进度已更新，已同步当前任务")
        if self.doc is None:
            raise ValueError("全部任务已处理")
        operation = request.get("operation")
        if operation in ("skip", "save"):
            self.finish(operation)
            self.index += 1
            self.advance()
            return self.state()
        if self.problem:
            raise ValueError(self.problem)

        doc = deepcopy(self.doc)
        observations, steps = doc["observations"], doc["steps"]
        current = observations[-1]
        before = current["orientation"]
        if operation == "display":
            name, enabled = request.get("name"), request.get("enabled")
            if name not in DISPLAY_OPTIONS or type(enabled) is not bool:
                raise ValueError("无效的显示选项")
            first = doc["assistance_first_enabled_at_step"]
            if enabled and name in first and first[name] is None:
                first[name] = current["index"]
                self.persist(doc)
            self.display[name] = enabled
            self.revision = uuid4().hex
        elif operation in ("move", "stop"):
            if self.stopped:
                raise ValueError("已经确认 STOP，可撤销或保存")
            if (operation == "stop" and self.stop_threshold is not None
                    and current["box_visible_fraction"] < self.stop_threshold):
                raise ValueError(f"目标框可见比例达到 {self.stop_threshold:.0%} 后才能确认 STOP")
            after = before
            action = {"action": "stop"}
            step = {"index": len(steps), "observation_index": current["index"], "before": before}
            if operation == "move":
                desired, action, after = self.requested_move(before, request)
                if action["delta_theta"] == action["delta_phi"] == 0:
                    raise ValueError("点击位置不足以产生有效移动")
                step["requested_center"] = desired
            try:
                if operation == "move":
                    self.capture(doc, after)
                steps.append({**step, "action": action, "after": after,
                              "result_observation_index": observations[-1]["index"]})
                self.persist(doc)
            except Exception:
                self.scene = None
                raise
        elif operation in ("undo", "reset"):
            if operation == "reset":
                steps.clear()
                del observations[1:]
            elif steps:
                removed = steps.pop()
                if removed["action"]["action"] == "move":
                    observations.pop()
            self.persist(doc)
            self.scene = None
            self.clean_frames(doc)
            if operation == "reset":
                self.display = dict.fromkeys(DISPLAY_OPTIONS, False)
                self.display["visibility"] = self.retry or self.stop_threshold is not None
        else:
            raise ValueError("无效的标注操作")
        return self.state()
