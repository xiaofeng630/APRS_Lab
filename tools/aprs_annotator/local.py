"""Create human search tasks directly from local ERP JPEGs."""

import json
import math
import random
import re

from PIL import Image

from .session import Session, StaleView, write_json


class LocalSession(Session):
    stop_threshold = 0.80

    def __init__(self, dataset, output):
        self.dataset, self.output = dataset, output
        self.images = {}
        for path in sorted(dataset.iterdir()):
            if (path.suffix.lower() not in {".jpg", ".jpeg"} or not path.is_file()
                    or path.resolve().parent != dataset):
                continue
            with Image.open(path) as image:
                width, height = image.size
                if image.format != "JPEG" or width != 2 * height:
                    raise ValueError(f"需要宽高比为 2:1 的 ERP JPEG：{path.name}")
                self.images[path.name] = image.size
        if not self.images:
            raise ValueError(f"目录中没有 ERP JPEG：{dataset}")

        source = {"dataset": str(dataset), "mode": "local_erp"}
        source_path = output / "source.json"
        if source_path.exists():
            if json.loads(source_path.read_text()) != source:
                raise ValueError("输出目录已关联到其他标注数据")
        elif any(path.name != ".lock" for path in output.iterdir()):
            raise ValueError("请选择空的自采标注目录")
        else:
            write_json(source_path, source)

        self.translations = {}
        self.selected = next(iter(self.images))
        self.rows = {"train": {}}
        existing = sorted(int(path.name.removeprefix("train_")) for path in output.iterdir()
                          if path.is_dir() and re.fullmatch(r"train_\d{6,}", path.name))
        self.next_id = existing[-1] + 1 if existing else 0
        self.tasks = [("train", number, None) for number in existing
                      if (self.task_directory("train", number) / "trajectory.json").is_file()]
        self.index = 0
        self.advance()
        if self.doc:
            self.selected = self.doc["annotation"]["image_path"]

    def state(self):
        result = super().state()
        result.update(local=True, setup=self.doc is None, done=False, filename=self.selected,
                      threshold=self.stop_threshold)
        if self.doc is None:
            result["images"] = list(self.images)
        else:
            result["can_stop"] = bool(self.doc["observations"]
                                      and self.doc["observations"][-1]["visibility_threshold_met"])
        return result

    def source_image(self, revision):
        if revision != self.revision:
            raise StaleView("画面已更新")
        if self.doc is not None:
            raise ValueError("当前已进入轨迹标注")
        return (self.dataset / self.selected).read_bytes()

    def observation_metrics(self, orientation):
        metrics = super().observation_metrics(orientation)
        metrics["visibility_threshold_met"] = metrics["box_visible_fraction"] >= self.stop_threshold
        return metrics

    def apply(self, request):
        if self.doc is not None:
            return super().apply(request)
        if request.get("revision") != self.revision:
            raise StaleView("标注进度已更新，已同步当前任务")
        operation = request.get("operation")
        if operation == "select_image":
            filename = request.get("filename")
            if not isinstance(filename, str) or filename not in self.images:
                raise ValueError("请选择列表中的全景图")
            self.selected = filename
            self.advance()
        elif operation == "start":
            row = self.create_annotation(request)
            number = self.next_id
            self.next_id += 1
            self.rows["train"][number] = row
            self.tasks.append(("train", number, None))
            self.advance()
            self.doc["stop_visible_fraction"] = self.stop_threshold
        else:
            raise ValueError("请先创建标注任务")
        return self.state()

    def create_annotation(self, request):
        description = request.get("description")
        if (not isinstance(description, str) or not description.strip() or len(description) > 500
                or "<image>" in description or "<|" in description):
            raise ValueError("请输入有效的目标描述（最多 500 字符，不能包含模型占位符）")
        box = request.get("box")
        if (not isinstance(box, list) or len(box) != 4
                or not all(type(value) in (int, float) and 0 <= value <= 1 for value in box)):
            raise ValueError("请在全景图上拖动绘制目标框")
        left, top, right, bottom = box
        width, height = self.images[self.selected]
        # Quantize at source pixel boundaries. The right edge may wrap across the seam.
        x0, x1 = round(left * width), round(right * width)
        y0, y1 = round(top * height), round(bottom * height)
        box_width = x1 - x0 if x1 >= x0 else width - x0 + x1
        if box_width == 0 or y1 <= y0:
            raise ValueError("目标框至少需要覆盖一个原图像素")

        if request.get("random") is True:
            yaw = random.uniform(-180, 180)
            pitch = math.degrees(math.asin(random.uniform(-1, 1)))
        else:
            yaw, pitch = request.get("yaw"), request.get("pitch")
        if not (type(yaw) in (int, float) and -180 <= yaw <= 180
                and type(pitch) in (int, float) and -90 <= pitch <= 90):
            raise ValueError("初始 yaw 必须在 ±180° 内，pitch 必须在 ±90° 内")
        return {
            "image_path": self.selected, "Img_W": width, "Img_H": height, "Description": description.strip(),
            "Pt_Theta": -180 if yaw == 180 else yaw, "Pt_Phi": pitch,
            "Box_X": x0 % width, "Box_Y": y0, "Box_W": box_width, "Box_H": y1 - y0,
            "Box_Theta": ((x0 + box_width / 2) % width) * 360 / width - 180,
            "Box_Phi": 90 - (y0 + y1) * 90 / height,
        }
