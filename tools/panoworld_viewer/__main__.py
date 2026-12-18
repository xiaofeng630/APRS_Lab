"""Local visual inspection of PanoWorld annotations."""

import argparse
import json
import math
import sqlite3
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from memory.projection import erp_to_perspective
from .archive import OUTDOOR_SHARDS, OutdoorSample
from .prepare_train import HFOV, TRAIN_FILES, VFOV

DEFAULT_DATASET = Path("/home/xiaofeng/datasets/PanoWorld_sample")
DEFAULT_REVIEWS = Path("outputs/panoworld_viewer/reviews.sqlite3")
TASK = "referring_grounding_bfov"
FOVS = {"camera": (HFOV, VFOV), "hos": (100.0, 83.58)}
VERDICTS = {"accurate", "inaccurate", "uncertain"}
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
    "/train.js": ("train.js", "text/javascript"),
}
IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


def load_rows(dataset):
    with (dataset / "test.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    for row in rows:
        if row["task_id"] != TASK:
            continue
        bfov = row["metadata"]["target_bfov"]
        yaw, pitch, hfov, vfov = bfov
        if not (-180 <= yaw <= 180 and -90 <= pitch <= 90 and
                0 < hfov < 180 and 0 < vfov < 180):
            raise ValueError(f"Invalid PanoWorld BFOV for {row['item_id']}: {bfov}")
    return rows


def target_rows(rows):
    return [row for row in rows if row["task_id"] == TASK]


def erp_boundary(bfov):
    """Return the original angular edges, clipped to the ERP and split at the seam."""
    yaw, pitch, hfov, vfov = bfov
    x = (yaw + 180) % 360
    left, right = x - hfov / 2, x + hfov / 2
    top = max(0, 90 - pitch - vfov / 2)
    bottom = min(180, 90 - pitch + vfov / 2)
    # PanoWorld Appendix B.1 uses bounds on longitude and latitude. Clip each
    # original edge separately so the ERP seam never becomes a vertical box edge.
    segments = []
    for shift in (-360, 0, 360):
        start, end = left + shift, right + shift
        a, b = max(0, start), min(360, end)
        if a < b:
            segments.extend(((a, top, b, top), (a, bottom, b, bottom)))
        for edge in (start, end):
            if 0 <= edge <= 360:
                segments.append((edge, top, edge, bottom))
    return {"center": (x, 90 - pitch), "segments": segments, "crosses_seam": left < 0 or right > 360}


def summarize(rows, grounding):
    def unique_counts(subset):
        return {key: len({row[key] for row in subset if row.get(key)})
                for key in ("image_path", "scene_id", "original_image_path")}

    sizes = np.array([row["metadata"]["target_bfov"][2:] for row in grounding])
    stats = {
        "rows": len(rows),
        "task_counts": dict(sorted(Counter(row["task_id"] for row in rows).items())),
        "grounding_rows": len(grounding),
        "all_panoramas": unique_counts(rows),
        "grounding_panoramas": unique_counts(grounding),
        "crosses_seam": sum(erp_boundary(row["metadata"]["target_bfov"])["crosses_seam"]
                            for row in grounding),
    }
    if not len(sizes):
        return stats
    bins = [0, 15, 30, 45, 60, 75, 90, 180]
    quantiles = {"min": 0, "p10": 10, "p25": 25, "p50": 50, "p75": 75, "p90": 90, "max": 100}
    stats["size_distribution"] = {
        axis: {
            "quantiles_deg": dict(zip(quantiles, np.percentile(values, list(quantiles.values())).tolist())),
            "histogram": np.histogram(values, bins=bins)[0].tolist(),
        }
        for axis, values in zip(("x_fov", "y_fov"), sizes.T)
    }
    stats["bins_deg"] = bins
    stats["exceeds_fov"] = {
        key: int(np.any(sizes > fov, axis=1).sum()) for key, fov in FOVS.items()
    }
    return stats


def match_samples(dataset, grounding):
    samples, paths = [], []
    for row in grounding:
        path = (dataset / row["image_path"]).resolve()
        if (not path.is_relative_to(dataset) or path.suffix.lower() not in IMAGE_TYPES or
                not path.is_file()):
            continue
        metadata = row["metadata"]
        samples.append({
            **{key: row[key] for key in ("item_id", "image_path", "difficulty", "quality_score")},
            "target_ref": metadata["target_ref"],
            "target_bfov": metadata["target_bfov"],
            "boundary": erp_boundary(metadata["target_bfov"]),
        })
        paths.append(path)
    return samples, paths


def render(path, bfov, mode):
    # Section 3.1, Eq. (1), and real sample inspection confirm that PanoWorld centers
    # already use the erp_to_perspective yaw and pitch convention.
    yaw, pitch, hfov, vfov = bfov
    hfov, vfov = FOVS.get(mode, (hfov, vfov))
    aspect = math.tan(math.radians(hfov / 2)) / math.tan(math.radians(vfov / 2))
    width, height = (960, max(1, round(960 / aspect))) if aspect >= 1 else (max(1, round(960 * aspect)), 960)
    panorama = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if panorama is None or panorama.shape[1] != 2 * panorama.shape[0]:
        raise ValueError(f"Could not read a 2:1 ERP image: {path.name}")
    # Remapping preserves channel order, so OpenCV can decode and encode in BGR.
    view, _, _ = erp_to_perspective(panorama, yaw, pitch, width, height, hfov, vfov)
    ok, jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise ValueError(f"Could not encode preview: {path.name}")
    return jpeg.tobytes()


class Viewer(ThreadingHTTPServer):
    def __init__(self, port, dataset, reviews, rows, grounding):
        self.dataset = str(dataset)
        self.reviews = reviews
        self.samples, self.paths = match_samples(dataset, grounding)
        self.stats = summarize(rows, grounding)
        reviews.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(reviews) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS reviews (
                    dataset TEXT, item_id TEXT, verdict TEXT, note TEXT,
                    PRIMARY KEY (dataset, item_id)
                )
            """)
        super().__init__(("127.0.0.1", port), Handler)



class TrainViewer(ThreadingHTTPServer):
    def __init__(self, port, dataset):
        output = dataset / TRAIN_FILES
        self.stats = json.loads((output / "stats.json").read_text(encoding="utf-8"))
        self.scenes = json.loads((output / "images.json").read_text(encoding="utf-8"))
        self.paths = []
        self.targets = {}
        by_path = {}
        for i, scene in enumerate(self.scenes):
            path = (dataset / scene["image_path"]).resolve(strict=True)
            if not path.is_relative_to(dataset) or path.suffix.lower() not in IMAGE_TYPES:
                raise ValueError(f"Invalid training panorama: {path}")
            self.paths.append(path)
            by_path[scene["image_path"]] = i
            scene.pop("quality_stats", None)
            scene["filters"] = []
        with (output / "browser.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                i = by_path[row["image_path"]]
                self.targets[i] = row["entities"]
                scene = self.scenes[i]
                for target in row["entities"]:
                    target["target_bfov"] = [target["bfov"][key] for key in (
                        "yaw_deg", "pitch_deg", "x_fov_deg", "y_fov_deg")]
                    target["boundary"] = erp_boundary(target["target_bfov"])
                    scene["filters"].append([
                        target["category"], max(target["target_bfov"][2:]),
                        target["eligible"], target["reground_passed"], target["consistency_iou"],
                        target["semantic_confidence"],
                    ])
        self.catalog = json.dumps({
            "training": True, "scenes": self.scenes, "stats": self.stats, "fovs": FOVS,
        }, ensure_ascii=False, separators=(",", ":")).encode()
        super().__init__(("127.0.0.1", port), Handler)


class OutdoorViewer(ThreadingHTTPServer):
    def __init__(self, port, samples, catalog):
        self.samples = samples
        self.catalog = catalog
        super().__init__(("127.0.0.1", port), Handler)


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, mime, body, headers=()):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # The browser can cancel an outdated preview.

    def reply_json(self, value, status=200):
        self.reply(status, "application/json; charset=utf-8",
                   json.dumps(value, ensure_ascii=False).encode("utf-8"))

    def trusted(self, post=False):
        host = f"127.0.0.1:{self.server.server_port}"
        return self.headers.get("Host") == host and (
            not post or self.headers.get("Origin") == f"http://{host}"
        )

    def do_GET(self):
        if not self.trusted():
            return self.reply_json({"error": "请使用启动时打印的本地地址。"}, 403)
        url = urlsplit(self.path)
        route = url.path
        if isinstance(self.server, OutdoorViewer):
            return self.outdoor_get(route, url.query)
        if route in ASSETS:
            name, mime = ASSETS[route]
            return self.reply(200, f"{mime}; charset=utf-8", Path(__file__).with_name(name).read_bytes())
        if isinstance(self.server, TrainViewer):
            return self.training_get(route)
        if route == "/api/data":
            with sqlite3.connect(self.server.reviews) as db:
                reviews = {item_id: {"verdict": verdict, "note": note} for item_id, verdict, note in
                           db.execute("SELECT item_id, verdict, note FROM reviews WHERE dataset = ?",
                                      (self.server.dataset,))}
            return self.reply_json({
                "samples": self.server.samples, "reviews": reviews, "stats": self.server.stats,
                "fovs": FOVS,
            })
        parts = route.strip("/").split("/")
        if len(parts) == 3 and parts[0] == "image" and parts[1].isascii() and parts[1].isdecimal():
            index, mode = int(parts[1]), parts[2]
            if index < len(self.server.paths):
                path = self.server.paths[index]
                try:
                    if mode == "erp":
                        return self.reply(200, IMAGE_TYPES[path.suffix.lower()], path.read_bytes())
                    if mode in ("target", *FOVS):
                        jpeg = render(path, self.server.samples[index]["target_bfov"], mode)
                        return self.reply(200, "image/jpeg", jpeg)
                except (OSError, ValueError, cv2.error) as error:
                    return self.reply_json({"error": str(error)}, 422)
        return self.reply_json({"error": "找不到资源。"}, 404)

    def outdoor_get(self, route, query):
        if route in ("/", "/outdoor.js", "/outdoor.css", "/style.css"):
            name, mime = {"/": ("outdoor.html", "text/html"),
                          "/outdoor.js": ("outdoor.js", "text/javascript"),
                          "/outdoor.css": ("outdoor.css", "text/css"),
                          "/style.css": ASSETS["/style.css"]}[route]
            return self.reply(200, f"{mime}; charset=utf-8", Path(__file__).with_name(name).read_bytes())
        if route == "/api/data":
            return self.reply_json(self.server.catalog)
        params = parse_qs(query, keep_blank_values=True)
        shard = params.get("shard", [self.server.catalog["default_shard"]])[0]
        sample = self.server.samples.get(shard)
        parts = route.strip("/").split("/")
        if (sample is not None and len(parts) == 3 and parts[0] == "scene"
                and parts[1].isascii() and parts[1].isdecimal() and len(parts[1]) <= 3):
            index, action = int(parts[1]), parts[2]
            if index < len(sample.scenes):
                try:
                    if action == "targets":
                        return self.reply_json(sample.targets[index])
                    if action == "annotations":
                        return self.reply_json(sample.rows[index])
                    if action == "erp":
                        return self.reply(200, "image/jpeg", sample.jpeg(index))
                    if action == "view":
                        try:
                            pan, tilt = (float(params[key][0]) for key in ("pan", "tilt"))
                            target = int(params["target"][0]) if "target" in params else None
                            if (not (-180 <= pan <= 180 and -90 <= tilt <= 90)
                                    or target is not None and not 0 <= target < len(sample.targets[index])):
                                raise ValueError
                        except (KeyError, ValueError):
                            return self.reply_json({"error": "无效的 Pan、Tilt 或目标编号。"}, 400)
                        jpeg, fraction = sample.render(index, target, pan, tilt)
                        headers = () if fraction is None else (("X-Visible-Fraction", str(fraction)),)
                        return self.reply(200, "image/jpeg", jpeg, headers)
                except (OSError, ValueError, cv2.error) as error:
                    return self.reply_json({"error": str(error)}, 422)
        return self.reply_json({"error": "找不到资源。"}, 404)


    def training_get(self, route):
        if route == "/api/data":
            return self.reply(200, "application/json; charset=utf-8", self.server.catalog)
        if route == "/api/stats":
            return self.reply_json(self.server.stats)
        parts = route.strip("/").split("/")
        if len(parts) >= 3 and parts[:2] == ["api", "train"] and parts[2].isascii() and parts[2].isdecimal():
            index = int(parts[2])
            if index < len(self.server.paths):
                targets = self.server.targets.get(index, [])
                path = self.server.paths[index]
                try:
                    if len(parts) == 3:
                        return self.reply_json(targets)
                    if len(parts) == 4 and parts[3] == "erp":
                        return self.reply(200, IMAGE_TYPES[path.suffix.lower()], path.read_bytes())
                    if len(parts) == 5 and parts[3].isascii() and parts[3].isdecimal() and parts[4] in FOVS:
                        target_index, mode = int(parts[3]), parts[4]
                        if target_index < len(targets):
                            target = targets[target_index]
                            bfov = target["target_bfov"]
                            if mode == "camera" and target["small_view"]:
                                view = target["small_view"]
                                bfov = [view["yaw_deg"], view["pitch_deg"], *bfov[2:]]
                            return self.reply(200, "image/jpeg", render(path, bfov, mode))
                except (OSError, ValueError, cv2.error) as error:
                    return self.reply_json({"error": str(error)}, 422)
        return self.reply_json({"error": "找不到资源。"}, 404)

    def do_POST(self):
        if not self.trusted(post=True):
            return self.reply_json({"error": "请使用启动时打印的本地地址。"}, 403)
        if not isinstance(self.server, Viewer) or self.path != "/api/review":
            return self.reply_json({"error": "找不到资源。"}, 404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < length <= 16384:
                raise ValueError
            review = json.loads(self.rfile.read(length))
            index, verdict, note = review["index"], review["verdict"], review["note"]
            if (type(index) is not int or not 0 <= index < len(self.server.samples) or
                    not isinstance(verdict, str) or (verdict and verdict not in VERDICTS) or
                    not isinstance(note, str) or len(note) > 2000 or (not verdict and note)):
                raise ValueError
        except (ValueError, TypeError, KeyError):
            return self.reply_json({"error": "检查复核状态和备注格式。"}, 400)

        item_id = self.server.samples[index]["item_id"]
        with sqlite3.connect(self.server.reviews) as db:
            if verdict:
                db.execute("INSERT OR REPLACE INTO reviews VALUES (?, ?, ?, ?)",
                           (self.server.dataset, item_id, verdict, note))
            else:
                db.execute("DELETE FROM reviews WHERE dataset = ? AND item_id = ?",
                           (self.server.dataset, item_id))
        return self.reply_json({"verdict": verdict, "note": note})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--port", type=int, default=8776)
    parser.add_argument("--review-db", type=Path, default=DEFAULT_REVIEWS)
    parser.add_argument("--stats", action="store_true", help="Print stats and exit")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true", help="Browse prepared training panoramas")
    mode.add_argument("--outdoor-sample", action="store_true", help="Browse 100 matched outdoor panoramas per shard")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for --outdoor-sample")
    args = parser.parse_args()
    default = Path.home() / "datasets/PanoWorld" if args.outdoor_sample else DEFAULT_DATASET
    dataset = (args.dataset or default).expanduser().resolve()
    if args.outdoor_sample:
        samples = {}
        shards = {}
        for shard, metadata in OUTDOOR_SHARDS.items():
            images = dataset / f"images/outdoor-{shard}.tar"
            labels = dataset / f"metadata/outdoor-{metadata}.jsonl.gz"
            if not images.exists() and not labels.exists():
                continue
            sample = OutdoorSample(images, labels, args.seed)
            samples[shard] = sample
            shards[shard] = {"scenes": sample.scenes, "matched": sample.matched, "sources": sample.sources,
                             "image_archive": images.name, "metadata_archive": labels.name}
        if not shards:
            parser.error(f"No supported outdoor shards found under {dataset}")
        default_shard = "000250" if "000250" in shards else next(iter(shards))
        catalog = {"shards": shards, "default_shard": default_shard, "seed": args.seed, "fov": FOVS["camera"],
                   "scenes": shards[default_shard]["scenes"], "matched": shards[default_shard]["matched"]}
        if args.stats:
            print(json.dumps(catalog, indent=2, ensure_ascii=False))
            return
        with OutdoorViewer(args.port, samples, catalog) as server:
            summary = " · ".join(f"{shard}: {len(sample.scenes)}/{sample.matched}" for shard, sample in samples.items())
            serve(server, f"{summary} matched panoramas · seed {args.seed}")
        return
    if args.train:
        if args.stats:
            print((dataset / TRAIN_FILES / "stats.json").read_text(encoding="utf-8"), end="")
            return
        with TrainViewer(args.port, dataset) as server:
            serve(server, f"{len(server.scenes)} training panoramas")
        return
    rows = load_rows(dataset)
    grounding = target_rows(rows)
    if args.stats:
        print(json.dumps(summarize(rows, grounding), indent=2, ensure_ascii=False))
        return
    reviews = args.review_db.resolve()
    if reviews.is_relative_to(dataset):
        parser.error("--review-db must be outside the dataset directory")
    with Viewer(args.port, dataset, reviews, rows, grounding) as server:
        serve(server, f"{len(server.samples)} samples · {reviews}")


def serve(server, label):
    print(f"http://127.0.0.1:{server.server_port} · {label}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
