"""Annotate search trajectories for the flat self-captured sample dataset."""

import json
import math
import random
import re

from .geometry import HFOV, RGB_SIZE, VFOV, pose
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
        "Img_W": width, "Img_H": height, "Description": instruction,
        "Pt_Theta": meta["initial_yaw_deg"], "Pt_Phi": meta["initial_pitch_deg"],
        "Box_X": x0, "Box_Y": y0, "Box_W": x1 - x0, "Box_H": y1 - y0,
        "Box_Theta": meta["final_yaw_deg"], "Box_Phi": meta["final_pitch_deg"],
    }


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
        drafts = [(info["drafts"][-1][0], name) for name, info in self.history.items() if info["drafts"]]
        todo = next((name for name, info in self.history.items() if not info["saved"]), next(iter(self.samples)))
        self.select(max(drafts)[1] if drafts else todo)

    def trajectory_root(self, name):
        root = self.samples[name] / "trajectories"
        if root.is_symlink():
            raise ValueError(f"轨迹目录不能是符号链接（{name}）")
        return root

    def scan(self, name):
        info = {"saved": 0, "drafts": [], "next": 1}
        for folder in self.trajectory_root(name).glob("trajectory_*"):
            match = TRAJECTORY_NAME.fullmatch(folder.name)
            if not match or folder.is_symlink() or not folder.is_dir():
                continue
            number = int(match[1])
            info["next"] = max(info["next"], number + 1)
            path = folder / "trajectory.json"
            if path.is_file():
                doc = json.loads(path.read_text(encoding="utf-8"))
                if doc["status"] == "saved":
                    info["saved"] += 1
                elif doc["status"] == "draft":
                    info["drafts"].append((path.stat().st_mtime_ns, number))
        info["drafts"].sort()
        return info

    def task_directory(self, split, row):
        return self.trajectory_root(self.selected) / f"trajectory_{row:03d}"

    def select(self, name):
        self.selected = name
        self.history[name] = info = self.scan(name)
        self.tasks = [("train", number, None) for _, number in reversed(info["drafts"])]
        self.index = 0
        self.advance()
        self.details = None
        try:
            self.details = sample_annotation(self.samples[name])
            if self.doc is not None and self.doc["annotation"]["sample_id"] != name:
                raise ValueError("草稿与当前样本编号不一致")
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.problem = f"样本无法加载（{error}）"

    def state(self):
        state = super().state()
        state.update(local=True, sample_mode=True, done=False, sample_setup=self.doc is None,
                     filename=self.selected, threshold=self.stop_threshold, problem=self.problem,
                     samples=[{"id": name, "saved": info["saved"], "drafts": len(info["drafts"])}
                              for name, info in self.history.items()])
        if self.details:
            state.update(default_initial=pose(self.details["Pt_Theta"], self.details["Pt_Phi"]),
                         final=pose(self.details["Box_Theta"], self.details["Box_Phi"]))
            state.setdefault("instruction", self.details["Description"])
        if self.doc is not None:
            state.update(trajectory=self.directory.name, can_stop=bool(
                self.doc["observations"]
                and self.doc["observations"][-1]["box_visible_fraction"] >= self.stop_threshold))
        return state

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

    def apply(self, request):
        if request.get("revision") != self.revision:
            raise StaleView("标注进度已更新，已同步当前任务")
        operation = request.get("operation")
        if operation == "select_sample":
            name = request.get("filename")
            if not isinstance(name, str) or name not in self.samples:
                raise ValueError("请选择列表中的样本")
            self.select(name)
            return self.state()
        if operation == "start_sample":
            if self.doc is not None or self.problem:
                raise ValueError(self.problem or "请先完成当前草稿")
            row = dict(self.details)
            mode = request.get("initial_mode", "default")
            if mode == "random":
                row["Pt_Theta"] = random.uniform(-180, 180)
                row["Pt_Phi"] = math.degrees(math.asin(random.uniform(-1, 1)))
            elif mode == "manual":
                yaw, pitch = request.get("yaw"), request.get("pitch")
                if not (type(yaw) in (int, float) and -180 <= yaw <= 180
                        and type(pitch) in (int, float) and -90 <= pitch <= 90):
                    raise ValueError("初始 yaw 必须在 ±180° 内，pitch 必须在 ±90° 内")
                row.update(Pt_Theta=yaw, Pt_Phi=pitch)
            elif mode != "default":
                raise ValueError("无效的初始视角模式")
            number = self.history[self.selected]["next"]
            root = self.trajectory_root(self.selected)
            root.mkdir(exist_ok=True)
            self.task_directory("train", number).mkdir(exist_ok=False)
            self.rows = {"train": {number: row}}
            self.tasks = [("train", number, None)]
            self.index = 0
            self.advance()
            self.doc.update(sample_id=self.selected, trajectory_id=f"local_{self.selected}_{self.directory.name}",
                            scene_id=row["source_sha256"], initial_mode=mode, stop_visible_fraction=self.stop_threshold)
            self.persist(self.doc)
            self.history[self.selected] = self.scan(self.selected)
            return self.state()
        if operation == "skip":
            raise ValueError("请用样本列表切换，当前草稿会自动保留")
        if operation == "save":
            if self.doc is None or self.problem:
                raise ValueError(self.problem or "当前没有待保存的轨迹")
            self.finish(operation)
            self.select(self.selected)
            return self.state()
        return super().apply(request)
