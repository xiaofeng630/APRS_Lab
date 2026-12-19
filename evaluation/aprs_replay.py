"""Read-only CPU replay server, historical image regression and subset statistics."""

import argparse
import json
import re
import subprocess
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np
from PIL import Image

from configs.paths import ROOT
from data_builder.aprs_rows import indexed_rows
from data_builder.hos_fov_pilot import file_hash
from evaluation.replay_frames import Frames, pixel_hash
from memory.projection import erp_to_perspective
from tools.aprs_annotator.session import png


def read(path):
    return json.loads(path.read_text())


def rendering_config(step=15):
    import PIL

    from tools.aprs_annotator.small_fov_catalog import action_space

    yaw_offsets, pitch_offsets = action_space(step)

    return {
        "schema_version": 1,
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "pillow": PIL.__version__,
        "source_sha256": {
            n: file_hash(ROOT / n)
            for n in (
                "memory/projection.py",
                "memory/egosphere.py",
                "evaluation/replay_frames.py",
                "evaluation/hos_rollout.py",
                "evaluation/aprs_test.py",
                "models/inference.py",
                "models/client.py",
            )
        },
        "projection": "ERP pixel centers; cv2.INTER_LINEAR; horizontal BORDER_WRAP; clipped latitude",
        "egosphere": "black RGB and empty mask; center_on_initial_pan=True; latest valid pixels overwrite; numbered",
        "observation_order": "capture initial, then capture after every executed MOVE; STOP/error adds no observation",
        "action_space": {"yaw": list(yaw_offsets), "pitch": list(pitch_offsets)},
        "image_encoding": "original in-memory uint8 RGB; existing inference resize/PNG unchanged",
    }


class Replay:
    """One task's current frame only; rewinds rebuild memory from initial observation."""

    def __init__(self, directory):
        self.root = directory.resolve()
        self.plan = read(self.root / "manifest.json")
        self.key = None
        self.index = -1
        self.lock = Lock()

    def source(self, filename):
        if Path(filename).name != filename:
            raise ValueError("Invalid panorama name")
        expected = self.plan["scene_sha256"][filename]
        paths = [self.root / "panoramas" / filename]
        if "dataset" in self.plan:
            dataset = Path(self.plan["dataset"])
            paths += [dataset / "panoramas" / filename, dataset / "test" / filename]
        for p in paths:
            if p.is_file() and file_hash(p) == expected:
                return p
        raise ValueError(f"Original panorama missing or changed: {filename}")

    def official(self, name):
        dataset = Path(self.plan["dataset"])
        if (dataset / "tasks/test.json").is_file():
            return next(
                t["official"]
                for t in read(dataset / "tasks/test.json")
                if t["id"] == name
            )
        import pyarrow.parquet as pq

        return dict(indexed_rows(pq.read_table(dataset / "data/test.parquet").to_pylist()))[
            int(name.split("-")[1])
        ]

    def filename(self, doc):
        if "source" in doc:
            return doc["source"]["panorama_id"]
        if "task" in doc and "review_image" in doc["task"]:
            return Path(doc["task"]["review_image"]).name
        return self.official(doc["task_id"])["Filename"]

    def frame(self, trajectory, index):
        with self.lock:
            key = (str(trajectory), trajectory.stat().st_mtime_ns)
            doc = read(trajectory)
            if not 0 <= index < len(doc["observations"]):
                raise ValueError("Observation outside trajectory")
            if key != self.key or index < self.index:
                with Image.open(self.source(self.filename(doc))) as image:
                    panorama = np.asarray(image.convert("RGB"))
                self.frames = Frames(
                    panorama, self.plan["camera"], self.plan["egosphere_size"], True
                )
                self.index, self.key = -1, key
            while self.index < index:
                self.index += 1
                obs = doc["observations"][self.index]
                rgb, ego, state = self.frames.capture(obs["yaw"], obs["pitch"])
                for field in ("coverage", "view_pixels", "repeat_pixels"):
                    if field in obs and state[field] != obs[field]:
                        self.key, self.index = None, -1
                        raise ValueError(f"Replay memory state mismatch: {field}")
                for kind, pixels in (("rgb", rgb), ("egosphere", ego)):
                    if (
                        kind + "_sha256" in obs
                        and pixel_hash(pixels) != obs[kind + "_sha256"]
                    ):
                        self.key, self.index = None, -1
                        raise ValueError(f"Replay pixel identity mismatch: {kind}")
                self.pixels = (rgb, ego)
            return self.pixels


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, replay, **kwargs):
        self.replay = replay
        super().__init__(*args, directory=str(replay.root), **kwargs)

    def do_GET(self):
        relative = unquote(urlsplit(self.path).path).lstrip("/")
        target = (self.replay.root / relative).resolve()
        if not target.is_relative_to(self.replay.root):
            self.send_error(403)
            return
        try:
            match = re.fullmatch(r"(.*)/(\d+)_(rgb|egosphere)\.png", relative)
            if match and not target.is_file():
                trajectory = target.parent / "trajectory.json"
                if not trajectory.is_file():
                    trajectory = target.parent / "partial_trajectory.json"
                pixels = self.replay.frame(trajectory, int(match[2]))[
                    match[3] == "egosphere"
                ]
                return self.respond(png(pixels), "image/png")
            if relative.startswith("panoramas/") and not target.is_file():
                return self.respond(
                    self.replay.source(Path(relative).name).read_bytes(),
                    "image/jpeg" if target.suffix == ".jpg" else "image/png",
                )
            if relative.startswith("target_views/") and not target.is_file():
                name = target.stem
                row = self.replay.official(name)
                with Image.open(self.replay.source(row["Filename"])) as image:
                    panorama = np.asarray(image.convert("RGB"))
                h, v, size = self.replay.plan["camera"]
                rgb, _, _ = erp_to_perspective(
                    panorama, row["Box_Theta"], row["Box_Phi"], *size, h, v
                )
                return self.respond(png(rgb), "image/png")
            if relative in ("", "index.html"):
                # Upgrade historical HTML in memory; never rewrite the experiment directory.
                old = (self.replay.root / "index.html").read_text()
                data = re.search(
                    r'<script id="trajectory-data" type="application/json">(.*?)</script>',
                    old,
                    re.DOTALL,
                )
                if data:
                    template = Path(__file__).with_name("hos_rollout.html").read_text()
                    title = re.search(r"<title>(.*?)</title>", old).group(1)
                    return self.respond(
                        template.replace("__PAGE_TITLE__", title)
                        .replace("__TRAJECTORY_DATA__", data[1])
                        .encode(),
                        "text/html; charset=utf-8",
                    )
            return super().do_GET()
        except (ValueError, KeyError, OSError, StopIteration) as error:
            self.send_error(422, str(error))

    def respond(self, body, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)


def regression(directory, limit):
    replay = Replay(directory)
    paths = sorted(p for p in directory.glob("*/*/trajectory.json"))
    docs = {p: read(p) for p in paths}
    if limit and limit < len(paths):
        # Deterministic boundary coverage: longest, shortest, most poleward, seam crossing, each ending.
        chosen = [
            max(paths, key=lambda p: len(docs[p]["observations"])),
            min(paths, key=lambda p: len(docs[p]["observations"])),
            max(
                paths,
                key=lambda p: max(abs(o["pitch"]) for o in docs[p]["observations"]),
            ),
        ]
        for ending in sorted({d["end_reason"] for d in docs.values()}):
            chosen.append(next(p for p in paths if docs[p]["end_reason"] == ending))
        seam = [
            p
            for p in paths
            if any(
                abs(a["yaw"] - b["yaw"]) > 180
                for a, b in zip(docs[p]["observations"], docs[p]["observations"][1:])
            )
        ]
        chosen += seam[:1] + paths
        paths = list(dict.fromkeys(chosen))[:limit]
    records, mismatches, compared = [], [], 0
    for path in paths:
        doc = docs[path]
        for i, obs in enumerate(doc["observations"]):
            rgb, ego = replay.frame(path, i)
            for kind, pixels in (("rgb", rgb), ("egosphere", ego)):
                saved = directory / obs[kind]
                if not saved.is_file():
                    continue
                with Image.open(saved) as image:
                    original = np.asarray(image.convert("RGB"))
                equal = np.array_equal(original, pixels)
                compared += 1
                if not equal:
                    mismatches.append({"path": str(saved), "frame": i, "kind": kind})
        from copy import deepcopy

        from evaluation.aprs_test import score_track

        row = next(
            t["official"]
            for t in read(Path(replay.plan["dataset"]) / "tasks/test.json")
            if t["id"] == doc["task_id"]
        )
        scored = score_track(deepcopy(doc), row, True)
        if scored != doc["metrics"]:
            mismatches.append({"path": str(path), "kind": "metrics"})
        records.append(
            {
                "trajectory": str(path),
                "observations": len(doc["observations"]),
                "ending": doc["end_reason"],
            }
        )
    return {
        "directory": str(directory),
        "tasks": records,
        "compared_images": compared,
        "mismatches": mismatches,
    }


def subsets(directory, dataset):
    from evaluation.aprs_test import summarize

    plan = read(directory / "manifest.json")
    paths = list(directory.glob("*/*/trajectory.json"))
    tracks = {read(p)["task_id"]: read(p) for p in paths}
    result = {}
    subsets = ("from_test265", "additional_135", "all_400") if (
        dataset / "subsets/from_test265.json"
    ).is_file() else ("original_200", "additional_200", "all_400")
    for subset in subsets:
        names = read(dataset / f"subsets/{subset}.json")
        docs = {n: tracks[n] for n in names if n in tracks}
        result[subset] = summarize(docs, len(names))
        result[subset]["pending_or_failed"] = len(names) - len(docs)
    return {"adapter_sha256": plan.get("adapter_sha256"), "subsets": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--directory", type=Path, required=True)
    serve.add_argument("--port", type=int, default=8780)
    serve.add_argument("--host", default="127.0.0.1")
    test = sub.add_parser("validate")
    test.add_argument("--directories", type=Path, nargs="+", required=True)
    test.add_argument("--limit", type=int, default=6, help="每个实验任务数；0为全部")
    test.add_argument("--report", type=Path, required=True)
    stats = sub.add_parser("stats")
    stats.add_argument("--directory", type=Path, required=True)
    stats.add_argument(
        "--dataset",
        type=Path,
        default=Path("/home/xiaofeng/datasets/APRS/APRS_Test_SmallFOV_400"),
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.command == "serve":
        server = ThreadingHTTPServer(
            (args.host, args.port), partial(Handler, replay=Replay(args.directory))
        )
        print(f"CPU回放：http://{args.host}:{args.port}", flush=True)
        server.serve_forever()
    elif args.command == "validate":
        result = [regression(d, args.limit) for d in args.directories]
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if any(r["mismatches"] or not r["compared_images"] for r in result):
            raise SystemExit(1)
    else:
        print(
            json.dumps(
                subsets(args.directory, args.dataset), ensure_ascii=False, indent=2
            )
        )


if __name__ == "__main__":
    main()
