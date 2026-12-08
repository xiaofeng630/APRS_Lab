"""Annotate search trajectories for the flat self-captured sample dataset."""

import ctypes
import json
import os
import re
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .geometry import HFOV, RGB_SIZE, VFOV, move_to, pose
from .session import Session, StaleView

DEFAULT_SAMPLES = "/home/xiaofeng/datasets/dog_dataset/samples"
SAMPLE_NAME = re.compile(r"sample_\d{6,}")
PENDING_INITIAL_VIEW = ".initial-view-pending"
TRAJECTORY_NAME = re.compile(r"trajectory_(\d{3,})")


def sample_annotation(sample, *, allow_pending=False):
    pending = sample / PENDING_INITIAL_VIEW
    if not allow_pending and (pending.exists() or pending.is_symlink()):
        raise ValueError("初始视角更新尚未完成，请先续跑原计划")
    meta = json.loads((sample / "meta.json").read_text(encoding="utf-8"))
    instruction = (sample / "prompt.txt").read_text(encoding="utf-8").strip()
    if (meta["sample_id"] != sample.name or not instruction or instruction != meta["description"]
            or "<image>" in instruction or "<|" in instruction):
        raise ValueError("样本编号或目标描述与 meta.json 不一致")
    width, height = meta["panorama_size"]
    if (width, height) != (6080, 3040) or (meta["hfov_deg"], meta["vfov_deg"], meta["rgb_size"]) != (
            HFOV, VFOV, list(RGB_SIZE)):
        raise ValueError("样本的全景尺寸或透视配置不符合自采标注参数")
    x0, y0, x1, y1 = meta["bbox_xyxy"]
    for key in ("initial", "final"):
        yaw, pitch = meta[f"{key}_yaw_deg"], meta[f"{key}_pitch_deg"]
        if not (type(yaw) in (float, int) and -180 <= yaw <= 180
                and type(pitch) in (float, int) and -90 <= pitch <= 90):
            raise ValueError("样本的初始或最终 PT 无效")
    if not (0 <= x0 < width and 0 < x1 - x0 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("目标框超出全景图范围")
    scene = meta["source_sha256"]
    if not isinstance(scene, str) or not re.fullmatch(r"[a-f0-9]{64}", scene):
        raise ValueError("缺少有效的原始全景图指纹")
    return {
        "sample_id": sample.name, "source_sha256": scene, "image_path": f"{sample.name}/panorama.png",
        **({"scene_id": meta["scene_id"]} if meta.get("annotation_source") == "human" and meta.get("scene_id") else {}),
        "Img_W": width, "Img_H": height, "Description": instruction,
        "Pt_Theta": meta["initial_yaw_deg"], "Pt_Phi": meta["initial_pitch_deg"],
        "Box_X": x0, "Box_Y": y0, "Box_W": x1 - x0, "Box_H": y1 - y0,
        "Box_Theta": meta["final_yaw_deg"], "Box_Phi": meta["final_pitch_deg"],
    }


TRAJECTORY = "trajectory"
DRAFT = ".trajectory-draft"


def trajectory_file(directory):
    return directory / "trajectory.json"


def read_trajectory(directory):
    path = trajectory_file(directory)
    if directory.is_symlink() or path.is_symlink():
        raise ValueError(f"轨迹文件不能是符号链接（{path}）")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def exchange_directories(first, second):
    """Atomically exchange a validated replacement and the published trajectory on Linux."""
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    if rename is None:
        raise OSError("当前系统不支持原子替换轨迹目录")
    at_fdcwd, rename_exchange = -100, 2
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(at_fdcwd, os.fsencode(first), at_fdcwd, os.fsencode(second), rename_exchange) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(second))


def publish_trajectory(sample):
    draft, final = sample / DRAFT, sample / TRAJECTORY
    replacement = read_trajectory(draft)
    if replacement is None or replacement["status"] != "saved":
        return
    published = read_trajectory(final)
    if published is None and not final.exists() and not replacement.get("replaces_sha256"):
        draft.rename(final)
        return
    if published is None or published["status"] != "saved":
        raise ValueError("无法确认现有正式轨迹，保留待确认草稿")
    if published.get("replaces_sha256") != file_digest(trajectory_file(draft)):
        if replacement.get("replaces_sha256") != file_digest(trajectory_file(final)):
            raise ValueError("正式轨迹已变化，保留原件及替换草稿")
        exchange_directories(draft, final)
    # The old directory is detached only after a successful, atomic publication.
    with TemporaryDirectory(prefix=".trajectory-cleanup-", dir=sample) as temporary:
        draft.rename(Path(temporary) / "previous")


class SampleSession(Session):
    stop_threshold = .80

    def __init__(self, dataset):
        self.dataset = dataset.resolve(strict=True)
        self.translations = {}
        self.samples = {p.name: p for p in sorted(self.dataset.iterdir())
                        if SAMPLE_NAME.fullmatch(p.name) and p.is_dir() and not p.is_symlink()
                        and all((p / name).is_file() for name in
                                ("meta.json", "panorama.png", "prompt.txt", "initial_rgb.jpg", "final_rgb.jpg"))}
        if not self.samples:
            raise ValueError(f"目录中没有完整的自采样本（{self.dataset}）")
        self.history = {name: self.scan(name) for name in self.samples}
        self.select(self.next_sample() or next(iter(self.samples)))

    def scan(self, name):
        sample = self.samples[name]
        try:
            publish_trajectory(sample)
            final, draft = (read_trajectory(sample / folder) for folder in (TRAJECTORY, DRAFT))
            if final is not None and (final["status"] != "saved" or not final["steps"]):
                raise ValueError("正式轨迹的状态或动作无效")
            if draft is not None and draft["status"] != "draft":
                raise ValueError("草稿状态无效")
            legacy = not (final or draft) and (
                (sample / "trajectories").is_symlink()
                or any((sample / "trajectories").glob("trajectory_*/trajectory.json")))
            return {"saved": final is not None, "draft": draft is not None, "legacy": legacy, "problem": None,
                    "updated_ns": trajectory_file(sample / DRAFT).stat().st_mtime_ns if draft is not None else 0}
        except (OSError, ValueError, TypeError, KeyError) as error:
            return {"saved": False, "draft": False, "legacy": False, "problem": str(error), "updated_ns": 0}

    def next_sample(self):
        drafts = [(info["updated_ns"], name) for name, info in self.history.items()
                  if info["draft"] and not info["saved"]]
        if drafts:
            return max(drafts)[1]
        return next((name for name, info in self.history.items()
                     if not (info["saved"] or info["legacy"] or info["problem"])), None)

    def task_directory(self, split, row):
        return self.samples[self.selected] / DRAFT

    def select(self, name, *, redo=False):
        self.selected = name
        self.history[name] = info = self.scan(name)
        self.tasks = []
        self.index = 0
        self.advance()
        self.details = None
        if info["legacy"]:
            self.problem = "发现旧格式轨迹，请按 README 检查或迁移。原目录已保留。"
            return
        if info["problem"]:
            self.problem = info["problem"]
            return
        try:
            sample = self.samples[name]
            self.details = sample_annotation(sample)
            if info["saved"] and not (info["draft"] or redo):
                return
            number = int(name.removeprefix("sample_"))
            self.rows = {"train": {number: self.details}}
            self.tasks = [("train", number, None)]
            self.advance()
            if info["draft"]:
                if (self.doc["annotation"] != self.details or self.doc["initial_orientation"] !=
                        pose(self.details["Pt_Theta"], self.details["Pt_Phi"])):
                    raise ValueError("草稿的样本或初始 PT 与当前元数据不一致")
            else:
                self.doc.update(sample_id=name, trajectory_id=f"local_{name}",
                                scene_id=self.details.get("scene_id", self.details["source_sha256"]), initial_mode="default",
                                stop_visible_fraction=self.stop_threshold)
                if redo:
                    self.doc["replaces_sha256"] = file_digest(trajectory_file(sample / TRAJECTORY))
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.problem = f"样本无法加载（{error}）"

    def state(self):
        try:
            state = super().state()
        except (OSError, ValueError) as error:
            self.problem = str(error)
            state = super().state()
        info = self.history[self.selected]
        state.update(local=True, sample_mode=True, done=False, sample_setup=self.doc is None,
                     filename=self.selected, threshold=self.stop_threshold, problem=self.problem,
                     can_redo=info["saved"] and self.doc is None and not self.problem,
                     reannotating=info["saved"] and self.doc is not None,
                     completed=sum(row["saved"] for row in self.history.values()),
                     total=len(self.samples), legacy_count=sum(row["legacy"] for row in self.history.values()),
                     samples=[{"id": name, "saved": row["saved"], "draft": row["draft"] or (
                         name == self.selected and self.doc is not None), "legacy": row["legacy"]}
                              for name, row in self.history.items()])
        if self.details:
            state.update(final=pose(self.details["Box_Theta"], self.details["Box_Phi"]))
            state.setdefault("initial", pose(self.details["Pt_Theta"], self.details["Pt_Phi"]))
            state.setdefault("instruction", self.details["Description"])
        if self.doc is not None:
            state["can_stop"] = bool(self.doc["observations"]
                                     and self.doc["observations"][-1]["visibility_threshold_met"])
        return state

    def observe(self, orientation, index):
        if index:
            return super().observe(orientation, index)
        sample = self.samples[self.selected]
        meta = json.loads((sample / "meta.json").read_text(encoding="utf-8"))
        payload = (sample / "initial_rgb.jpg").read_bytes()
        expected = meta.get("initial_view", {}).get("jpeg_sha256")
        if expected and sha256(payload).hexdigest() != expected:
            raise ValueError("初始 RGB 与样本元数据校验不一致")
        with Image.open(BytesIO(payload)) as image:
            if image.format != "JPEG" or image.size != RGB_SIZE:
                raise ValueError("样本初始 RGB 格式或尺寸无效")
            return self.scene.observe(orientation, index, rgb=np.asarray(image.convert("RGB")))

    def observation_metrics(self, orientation):
        metrics = super().observation_metrics(orientation)
        metrics["visibility_threshold_met"] = metrics["box_visible_fraction"] >= self.stop_threshold
        return metrics

    def image(self, kind, revision):
        if kind != "target_view":
            return super().image(kind, revision)
        if revision != self.revision:
            raise StaleView("画面已更新")
        if self.scene is None or not self.display["target_view"]:
            raise ValueError("请先打开目标参考视角")
        return (self.samples[self.selected] / "final_rgb.jpg").read_bytes()

    def requested_move(self, current, request):
        if request.get("fine") is True:
            return move_to(current, request.get("u"), request.get("v"), fine=True)
        return super().requested_move(current, request)

    def apply(self, request):
        if request.get("revision") != self.revision:
            raise StaleView("标注进度已更新，已同步当前任务")
        operation = request.get("operation")
        if operation == "select_sample":
            name = request.get("filename")
            if not isinstance(name, str) or name not in self.samples:
                raise ValueError("请选择列表中的样本")
            self.history[self.selected] = self.scan(self.selected)
            self.select(name)
            return self.state()
        if operation == "redo_sample":
            if request.get("confirmed") is not True or not self.state()["can_redo"]:
                raise ValueError("重新标注已完成样本需要人工确认")
            self.select(self.selected, redo=True)
            return self.state()
        if self.doc is not None and self.doc["status"] == "saved" and operation != "save":
            raise ValueError("待发布轨迹已冻结，请重试保存")
        if operation == "sample_mode":
            enabled = request.get("expert")
            if type(enabled) is not bool or self.doc is None or self.problem:
                raise ValueError("当前无法切换搜索模式")
            self.ensure_scene()
            if self.problem:
                raise ValueError(self.problem)
            doc = deepcopy(self.doc)
            for key in ("panorama", "target", "target_view"):
                if enabled and doc["assistance_first_enabled_at_step"][key] is None:
                    doc["assistance_first_enabled_at_step"][key] = doc["observations"][-1]["index"]
                self.display[key] = enabled
            self.persist(doc)
            return self.state()
        if operation == "skip":
            raise ValueError("请用样本列表切换，当前草稿会自动保留")
        if operation == "save":
            if self.doc is None or self.problem:
                raise ValueError(self.problem or "当前没有待保存的轨迹")
            if self.doc["status"] == "draft":
                self.finish(operation)
            sample = self.samples[self.selected]
            publish_trajectory(sample)
            self.history[self.selected] = self.scan(self.selected)
            self.select(self.next_sample() or self.selected)
            return self.state()
        return super().apply(request)
