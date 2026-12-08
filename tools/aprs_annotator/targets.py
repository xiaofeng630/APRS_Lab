"""Manually annotate ERP objects and export flat APRS search samples."""

import argparse
import base64
from contextlib import ExitStack
from errno import EXDEV
from functools import lru_cache
from hashlib import sha256
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock
import traceback
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image

from . import build_dataset as base
from .__main__ import Handler
from .initial_views import CAMERA, VERSION, apply_assignment, digest, make_plan, read_json
from .samples import DEFAULT_SAMPLES, SAMPLE_NAME, file_digest, sample_annotation
from .session import StaleView, output_lock, write_json

DATASET_ROOT = Path(DEFAULT_SAMPLES).parent
ERP_SIZE = (6080, 3040)
THRESHOLD = base.MIN_VISIBLE_RATIO
DEFAULT_CATEGORY = "未分类"
STATUSES = ("todo", "done", "skipped")
STATIC = {"/": ("targets.html", "text/html"), "/targets.js": ("targets.js", "text/javascript"),
          "/targets.css": ("targets.css", "text/css")}
TARGET_ID = re.compile(r"[a-f0-9]{32}")


def parse_box(box):
    w, h = ERP_SIZE
    if (not isinstance(box, list) or len(box) != 4 or any(type(n) is not int for n in box)
            or not (0 <= box[0] < w and 0 < box[2] - box[0] <= w and 0 <= box[1] < box[3] <= h)):
        raise ValueError("请在全景图上绘制一个有效的目标框")
    return tuple(box)


@lru_cache(maxsize=2048)
def geometry(box):
    w, h = ERP_SIZE
    x0, y0, x1, y1 = box
    wraps = x1 > w
    target = {**base.pixel_box_geometry(list(box), w, h), "bbox_wraps_seam": wraps,
              "bbox_norm_xyxy": [x0 * 1000 / w, y0 * 1000 / h,
                                (x1 - w * wraps) * 1000 / w, y1 * 1000 / h]}
    box_only = {"id": "", "category": "", **target}
    retained, filtered = base.filter_targets({"targets": [box_only]}, w, h, CAMERA, THRESHOLD)
    ratio = retained[0][1] if retained else filtered[0]["visible_ratio_at_final"]
    return {**target, "visible_ratio_at_final": ratio, "eligible": bool(retained)}


def clean_text(value, label, limit, *, optional=False):
    if not isinstance(value, str) or len(value.strip()) > limit or (not optional and not value.strip()):
        raise ValueError(f"{label}需要填写有效文字（最多 {limit} 字）")
    return value.strip()


def clean_draft(body):
    status = body.get("status")
    targets = body.get("targets")
    if status not in STATUSES or not isinstance(targets, list):
        raise ValueError("图片状态或目标列表无效")
    cleaned, ids = [], set()
    for target in targets:
        if not isinstance(target, dict):
            raise ValueError("目标格式无效")
        key = target.get("id")
        if not isinstance(key, str) or not TARGET_ID.fullmatch(key) or key in ids:
            raise ValueError("目标编号无效或重复")
        ids.add(key)
        description = clean_text(target.get("description", ""), "目标描述", 1200, optional=True)
        if "<image>" in description or "<|" in description:
            raise ValueError("目标描述含有保留标记")
        category = clean_text(target.get("category", ""), "类别", 120, optional=True)
        entry = {"id": key, "category": category or DEFAULT_CATEGORY,
                 "description": description, "bbox_xyxy": list(parse_box(target.get("bbox_xyxy")))}
        if description and target.get("description_model"):
            entry.update(description_model=clean_text(target["description_model"], "描述模型", 120),
                         description_reviewed=target.get("description_reviewed") is True)
        if target.get("bbox_model"):
            entry["bbox_model"] = clean_text(target["bbox_model"], "目标框模型", 120)
        cleaned.append(entry)
    return {"status": status, "targets": cleaned,
            **{key: clean_text(body.get(key, ""), label, 120, optional=True)
               for key, label in (("floor", "楼层"), ("room", "房间"), ("scene_id", "场景 ID"))}}


def saved_categories(doc):
    return (set(doc.get("category_history", []))
            | {target["category"] for target in doc.get("targets", [])}) - {DEFAULT_CATEGORY}


def check_panorama(image, path):
    if image.size != ERP_SIZE or image.format != "PNG" or image.getexif().get(274, 1) != 1:
        raise ValueError(f"需要方向正常的 6080×3040 ERP PNG（{path.name}）")


def load_pixels(path):
    with Image.open(path) as image:
        check_panorama(image, path)
        return np.asarray(image.convert("RGB"))


class TargetStore:
    def __init__(self, dataset, annotations, image=None):
        self.annotations = annotations
        paths = [dataset / image] if image else sorted(dataset.iterdir())
        self.paths = {p.name: p for p in paths
                      if p.parent == dataset and p.suffix.lower() == ".png" and p.is_file() and not p.is_symlink()}
        if not self.paths:
            raise ValueError(f"未找到全景 PNG（{dataset}）")
        self.docs = {}
        self.preview_source = None
        self.preview_pixels = None
        for name, path in self.paths.items():
            with Image.open(path) as image:
                check_panorama(image, path)
            record = self.record_path(name)
            if record.is_file():
                doc = read_json(record)
                if (doc["schema_version"] != 1 or doc["annotation_source"] != "human"
                        or doc["image"] != name or doc["source_sha256"] != file_digest(path)):
                    raise ValueError(f"标注记录与当前全景图不匹配（{name}）")
                self.docs[name] = {**doc, **clean_draft(doc)}
        progress = annotations / "progress.json"
        last = read_json(progress).get("image") if progress.exists() else None
        self.last = last if last in self.paths else next(iter(self.paths))

    def record_path(self, name):
        return self.annotations / f"{name}.json"

    def require_image(self, name):
        if not isinstance(name, str) or name not in self.paths:
            raise ValueError("找不到所选全景图")
        return self.paths[name]

    def state(self, name):
        self.require_image(name)
        catalog = []
        for image in self.paths:
            doc = self.docs.get(image, {})
            targets = doc.get("targets", [])
            catalog.append({"name": image, "status": doc.get("status", "todo"), "targets": len(targets),
                            "eligible": sum(bool(target["description"]) and geometry(tuple(target["bbox_xyxy"]))["eligible"]
                                            for target in targets)})
        doc = self.docs.get(name, {"revision": 0, "status": "todo", "targets": [],
                                   "floor": "", "room": "", "scene_id": ""})
        categories = sorted(set().union(*(saved_categories(record) for record in self.docs.values())))
        return {**doc, "image": name, "images": catalog, "size": ERP_SIZE, "min_visible_ratio": THRESHOLD,
                "category_suggestions": categories, "default_category": DEFAULT_CATEGORY,
                "targets": [{**target, **geometry(tuple(target["bbox_xyxy"]))} for target in doc["targets"]]}

    def select(self, name):
        self.require_image(name)
        if name != self.last:
            write_json(self.annotations / "progress.json", {"image": name})
            self.last = name
        return self.state(name)

    def save(self, body):
        name = body.get("image")
        path = self.require_image(name)
        current = self.docs.get(name, {})
        if body.get("revision") != current.get("revision", 0):
            raise StaleView("该图已在其他页面修改，请重新加载后再保存")
        draft = clean_draft(body)
        fingerprint = file_digest(path)
        if current and current["source_sha256"] != fingerprint:
            raise ValueError("全景图已变更，无法保存旧标注")
        new = {**draft, "schema_version": 1, "annotation_source": "human", "image": name,
               "source_sha256": fingerprint, "revision": current.get("revision", 0) + 1,
               "category_history": sorted(saved_categories(current) | saved_categories(draft))}
        write_json(self.record_path(name), new)
        self.docs[name] = new
        return self.state(name)

    def preview(self, name, box):
        path = self.require_image(name)
        info = geometry(parse_box(box))
        stat = path.stat()
        key = (path, stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if self.preview_source != key:
            existing = self.docs.get(name)
            if existing and existing["source_sha256"] != file_digest(path):
                raise ValueError("全景图已变更，无法预览旧标注")
            self.preview_pixels = load_pixels(path)
            self.preview_source = key
        pt = info["center"]
        jpeg = base.rgb_jpeg(self.preview_pixels, pt["yaw_deg"], pt["pitch_deg"], CAMERA)
        return {**info, "jpeg": base64.b64encode(jpeg).decode("ascii")}


class TargetHandler(Handler):
    def dispatch(self, post=False):
        host = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != host or (post and self.headers.get("Origin") != f"http://{host}"):
            return self.reply_json(403, {"error": "请使用启动时显示的本地地址"})
        url = urlsplit(self.path)
        store = self.server.store
        try:
            if not post and url.path in STATIC:
                name, mime = STATIC[url.path]
                return self.reply(200, mime + "; charset=utf-8", Path(__file__).with_name(name).read_bytes())
            if not post and url.path == "/panorama":
                name = parse_qs(url.query).get("image", [None])[0]
                return self.reply(200, "image/png", store.require_image(name).read_bytes())
            if not post and url.path == "/api/state":
                with self.server.session_lock:
                    state = store.state(store.last)
                return self.reply_json(200, state)
            if post and url.path in ("/api/select", "/api/save", "/api/preview"):
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 2_000_000 or self.headers.get_content_type() != "application/json":
                    raise ValueError("无效的 JSON 请求")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("无效的请求内容")
                if url.path == "/api/preview":
                    with self.server.preview_lock:
                        result = store.preview(body.get("image"), body.get("bbox_xyxy"))
                else:
                    with self.server.session_lock:
                        result = store.save(body) if url.path == "/api/save" else store.select(body.get("image"))
                return self.reply_json(200, result)
            self.reply_json(404, {"error": "页面不存在"})
        except StaleView as error:
            self.reply_json(409, {"error": str(error)})
        except ValueError as error:
            self.reply_json(400, {"error": str(error)})
        except (BrokenPipeError, ConnectionResetError):
            return
        except OSError:
            traceback.print_exc()
            self.reply_json(500, {"error": "无法读取或保存，请检查启动终端"})


def export_samples(store, samples, seed):
    existing = {}
    highest = 0
    if samples.name == "samples":
        # The INSP builder reserves IDs in its export manifests before rendering samples.
        for manifest in (samples.parent / "panoramas").glob("*/export.json"):
            for row in read_json(manifest)["retained"]:
                name = row["sample_id"]
                if SAMPLE_NAME.fullmatch(name):
                    highest = max(highest, int(name.removeprefix("sample_")))
    for path in samples.iterdir():
        if not SAMPLE_NAME.fullmatch(path.name):
            continue
        highest = max(highest, int(path.name.removeprefix("sample_")))
        if not path.is_symlink() and (path / "meta.json").is_file():
            meta = read_json(path / "meta.json")
            if meta.get("annotation_source") == "human" and meta.get("annotation_target_id"):
                existing[meta["annotation_target_id"]] = (path.name, meta["annotation_sha256"])

    results, pending = [], {}
    settings = {"version": VERSION, "dataset": str(samples), "seed": seed,
                "pitch_bounds_deg": [-90, 90], "stop_fraction": .05}
    # Complete both RGBs and validate the trajectory reader in a private tree before publishing.
    with TemporaryDirectory(prefix=".human-export-", dir=samples) as temporary:
        root = Path(temporary)
        for image, source in store.paths.items():
            doc = store.docs.get(image)
            if not doc or doc["status"] != "done":
                continue
            scene = {key: doc[key] for key in ("scene_id", "floor", "room")}
            pixels = None
            for index, raw in enumerate(doc["targets"], 1):
                info = geometry(tuple(raw["bbox_xyxy"]))
                identity = raw["id"]
                content = {key: raw[key] for key in ("id", "category", "description", "bbox_xyxy")}
                fingerprint = sha256(json.dumps([doc["source_sha256"], content, scene], sort_keys=True).encode()).hexdigest()
                row = {"image": image, "target_id": identity, "visible_ratio_at_final": info["visible_ratio_at_final"]}
                results.append(row)
                if not raw["description"]:
                    row.update(status="missing_description")
                    continue
                if identity in existing:
                    sample_id, old_fingerprint = existing[identity]
                    row.update(sample_id=sample_id, status=("existing" if old_fingerprint == fingerprint
                                                           else "changed_since_export"))
                    continue
                if not info["eligible"]:
                    row.update(status="below_visibility_threshold")
                    continue
                if pixels is None:
                    pixels = load_pixels(source)
                highest += 1
                sample_id = f"sample_{highest:06d}"
                folder = root / sample_id
                folder.mkdir()
                try:
                    os.link(source, folder / "panorama.png")
                except OSError as error:
                    if error.errno == EXDEV:
                        raise ValueError("全景图与样本目录须位于支持硬链接的同一文件系统") from error
                    raise
                target = {**raw, "id": index, **{key: value for key, value in info.items()
                                     if key not in ("eligible", "visible_ratio_at_final")}}
                metadata = {**scene, "scene_id": scene["scene_id"] or doc["source_sha256"],
                            "sample_id": sample_id, "source_image": str(source), "image_name": image,
                            "source_sha256": doc["source_sha256"], "panorama_path": str(source),
                            "annotation_source": "human", "annotation_target_id": identity,
                            "annotation_sha256": fingerprint, "min_visible_ratio": THRESHOLD}
                # The initial-view planner replaces this staged placeholder before publication.
                base.write_view_pair(folder, pixels, target, info["visible_ratio_at_final"], CAMERA, b"", metadata)
                row.update(sample_id=sample_id, status="pending")
                pending[sample_id] = (folder, row)
        plan = make_plan({name: folder for name, (folder, _) in pending.items()}, settings)
        plan_id = digest(json.dumps(plan, sort_keys=True).encode())
        for name, (folder, row) in pending.items():
            if name in plan["skipped"]:
                row.update(status="initial_view_skipped", reason=plan["skipped"][name])
                continue
            apply_assignment(folder, plan["assignments"][name], plan_id, settings)
            sample_annotation(folder)
        for name, (folder, row) in pending.items():
            if row["status"] == "pending":
                destination = samples / name
                if destination.exists() or destination.is_symlink():
                    raise FileExistsError(destination)
                folder.rename(destination)
                row["status"] = "exported"
    return {"samples_dir": str(samples), "initial_view_seed": seed, "rows": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["annotate", "export"])
    parser.add_argument("--dataset", type=Path, default=DATASET_ROOT / "panoramas_new")
    parser.add_argument("--annotations", type=Path, default=DATASET_ROOT / "human_annotations")
    parser.add_argument("--image", help="仅加载一张输入图片，填写文件名")
    parser.add_argument("--samples", type=Path, default=Path(DEFAULT_SAMPLES))
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        dataset = args.dataset.resolve(strict=True)
        annotations = args.annotations.resolve()
        samples = args.samples.resolve()
        if any(a.is_relative_to(b) for a, b in ((annotations, dataset), (dataset, annotations),
                                                (samples, dataset), (dataset, samples),
                                                (samples, annotations), (annotations, samples))):
            raise ValueError("全景、标注和样本须使用相互独立的目录")
        with ExitStack() as stack:
            stack.enter_context(output_lock(annotations))
            store = TargetStore(dataset, annotations, args.image)
            if args.mode == "export":
                stack.enter_context(output_lock(samples.parent))
                stack.enter_context(output_lock(samples))
                report = export_samples(store, samples, args.seed)
                report_path = annotations / "export_summary.json"
                write_json(report_path, report)
                for status in sorted({row["status"] for row in report["rows"]}):
                    print(f"{status}: {sum(row['status'] == status for row in report['rows'])}")
                print(report_path)
                return int(any(row["status"] in ("initial_view_skipped", "changed_since_export")
                               for row in report["rows"]))

            server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", args.port), TargetHandler))
            server.store = store
            server.session_lock = Lock()
            server.preview_lock = Lock()
            print(f"全景目标标注 http://127.0.0.1:{server.server_port} · {len(store.paths)} 张", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
