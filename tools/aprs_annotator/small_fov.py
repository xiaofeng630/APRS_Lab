"""Serve the official APRS Train human SmallFOV annotator on loopback."""

import argparse
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import ClassVar

from .__main__ import Handler
from .session import TRANSLATIONS, load_translations, output_lock, write_json
from .small_fov_catalog import DATASET, FINE_OUTPUT, FINE_STEP, OUTPUT, STEP, catalog
from .small_fov_session import SmallFOVSession


class SmallFOVHandler(Handler):
    static: ClassVar = {
        "/": ("small_fov.html", "text/html; charset=utf-8"),
        "/vr": ("small_fov.html", "text/html; charset=utf-8"),
        "/vr/": ("small_fov.html", "text/html; charset=utf-8"),
        "/app.js": ("small_fov.js", "text/javascript; charset=utf-8"),
        "/navigation.js": ("small_fov_navigation.js", "text/javascript; charset=utf-8"),
        "/immersive.js": ("small_fov_immersive.js", "text/javascript; charset=utf-8"),
        "/panorama-sphere.js": ("small_fov_panorama_sphere.js", "text/javascript; charset=utf-8"),
        "/vendor/three/three.module.min.js": ("vendor/three/three.module.min.js", "text/javascript; charset=utf-8"),
        "/vendor/three/three.core.min.js": ("vendor/three/three.core.min.js", "text/javascript; charset=utf-8"),
        "/style.css": ("style.css", "text/css; charset=utf-8"),
    }
    images: ClassVar = {**Handler.images, "/view/source_panorama": "source_panorama",
                        "/view/egosphere_raw": "raw"}
    image_types: ClassVar = {"/view/source_panorama": "image/jpeg"}

    def view_image(self, kind, query):
        return self.server.session.image(kind, query.get("rev", [""])[0], query.get("step", [None])[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, help="标注数据目录，默认按步长选择独立目录")
    parser.add_argument("--step-deg", type=int, choices=(FINE_STEP, STEP), default=FINE_STEP,
                        help="旋转步长，默认 5°")
    parser.add_argument("--translations", type=Path, help="覆盖数据集 metadata 中的中文译文 JSON")
    parser.add_argument("--port", type=int, default=8877)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="建立候选任务清单并打印统计")
    mode.add_argument("--export", action="store_true", help="导出已保存的 ShareGPT 轨迹")
    args = parser.parse_args()
    default_output = FINE_OUTPUT if args.step_deg == FINE_STEP else OUTPUT
    dataset, output = args.dataset.resolve(), (args.output or default_output).resolve()
    if dataset.is_relative_to(output) or output.is_relative_to(dataset):
        parser.error("标注目录必须与原始数据集目录独立")
    with output_lock(output):
        manifest = catalog(dataset, output, step=args.step_deg)
        write_json(output / "metadata/dataset.json",
                   {key: manifest[key] for key in ("configuration", "statistics")})
        if args.prepare:
            print(json.dumps(manifest["statistics"], ensure_ascii=False, indent=2))
            return
        if args.export:
            session = SmallFOVSession(dataset, output, resume=False, manifest=manifest)
            print(json.dumps(session.export(), ensure_ascii=False))
            return
        translation_path = output / "metadata/descriptions.zh-CN.json"
        translations = load_translations(args.translations or (
            translation_path if translation_path.exists() else TRANSLATIONS))
        with ThreadingHTTPServer(("127.0.0.1", args.port), SmallFOVHandler) as server:
            server.session = SmallFOVSession(dataset, output, manifest=manifest, translations=translations)
            server.session_lock = Lock()
            print(f"APRS 小 FOV 人工标注 http://127.0.0.1:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
