"""Serve the APRS SmallFOV dataset inspection page on loopback, without model inference."""

import argparse
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlsplit

import cv2
import numpy as np
from PIL import Image

from data_builder.aprs_small_fov_test import OUTPUT
from memory.projection import erp_to_perspective


class Viewer(BaseHTTPRequestHandler):
    static: ClassVar = {"/": "aprs_test_viewer.html"}

    def send_content(self, payload, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, data):
        self.send_content(json.dumps(data, ensure_ascii=False, allow_nan=False).encode(),
                          "application/json; charset=utf-8")

    def do_GET(self):
        port = self.server.server_port
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return self.send_error(403)
        path = urlsplit(self.path).path
        try:
            if path in self.static:
                html = Path(__file__).with_name(self.static[path]).read_bytes()
                return self.send_content(html, "text/html; charset=utf-8")
            if path == "/api/catalog":
                return self.send_json(self.server.catalog)
            if path == "/statistics.json":
                return self.send_json(self.server.catalog["statistics"])
            parts = path.strip("/").split("/")
            if len(parts) == 3 and parts[0] == "api":
                task = self.server.tasks.get(parts[1])
                if task is not None:
                    if parts[2] == "task":
                        return self.send_json(task)
                    if parts[2] in ("panorama", "initial", "best"):
                        return self.show_image(task, parts[2])
            self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            return
        except (OSError, ValueError) as error:
            self.send_error(422, explain=str(error))

    def show_image(self, task, kind):
        row = task["official"]
        name = row["Filename"]
        if not isinstance(name, str) or Path(name).name != name or row["image_path"] != f"test/{name}":
            return self.send_error(404)
        # Selected tasks always use the self-contained physical copy. Excluded
        # tasks with a shared copy reuse it; other exclusions are reviewed in read-only mode.
        panorama = self.server.root / "panoramas" / name
        if not panorama.is_file() and not task["retained"]:
            panorama = self.server.source / "test" / name
        if not panorama.is_file():
            return self.send_error(404)
        if kind == "panorama":
            mime = mimetypes.guess_type(panorama.name)[0] or "application/octet-stream"
            return self.send_content(panorama.read_bytes(), mime)
        if kind == "initial":
            angles = row["Pt_Theta"], row["Pt_Phi"]
            if any(value is None for value in angles):
                return self.send_error(404)
        else:
            best = task["best_pose_deg"]
            if best is None:
                return self.send_error(404)
            angles = best["yaw_deg"], best["pitch_deg"]
        with Image.open(panorama) as image:
            rgb = np.asarray(image.convert("RGB"))
        camera = self.server.camera
        view, _, _ = erp_to_perspective(rgb, *angles, *camera["rgb_size"], camera["hfov_deg"], camera["vfov_deg"])
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(view, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise ValueError("无法编码预览")
        return self.send_content(encoded.tobytes(), "image/jpeg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=OUTPUT, type=Path)
    parser.add_argument("--port", default=8781, type=int)
    args = parser.parse_args()
    root = args.dataset.resolve()
    metadata = json.loads((root / "metadata.json").read_text())
    stats = json.loads((root / "statistics.json").read_text())
    tasks = {}
    for name in ("test", "excluded"):
        tasks.update({item["id"]: item for item in json.loads((root / f"tasks/{name}.json").read_text())})
    entries = [{"id": task["id"], "category": task["official"]["Category"], "retained": task["retained"],
                "description": task["official"]["Description"], "reason": task["exclusion_reason"]}
               for task in sorted(tasks.values(), key=lambda task: task["id"])]
    cv2.setNumThreads(1)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Viewer) as server:
        server.root, server.source = root, Path(metadata["official_root"])
        server.tasks, server.camera = tasks, metadata["camera"]
        server.catalog = {"tasks": entries, "statistics": stats}
        print(f"APRS SmallFOV Test 浏览器 http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
