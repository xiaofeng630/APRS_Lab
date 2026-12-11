"""Run the loopback-only APRS annotation web server."""

import argparse
import json
import traceback
from contextlib import ExitStack
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from data_builder.aprs_manual_queue import read_queue

from .local import LocalSession
from .prepare_retry import TRAJECTORIES
from .preview import PreviewSession
from .retry import RetrySession
from .samples import DEFAULT_SAMPLES, SampleSession
from .session import (
    DATASET,
    OUTPUT,
    TRANSLATIONS,
    Session,
    StaleView,
    load_translations,
    output_lock,
)

STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
IMAGES = {f"/view/{kind}": kind for kind in ("panorama", "rgb", "egosphere", "target_view")}


class Handler(BaseHTTPRequestHandler):
    static = STATIC
    images = IMAGES
    image_types = None

    def reply(self, status, content_type, payload):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def reply_json(self, status, doc):
        self.reply(status, "application/json; charset=utf-8", json.dumps(doc, ensure_ascii=False).encode())

    def view_image(self, kind, query):
        return self.server.session.image(kind, query.get("rev", [""])[0])

    def dispatch(self, post=False):
        host = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != host or (post and self.headers.get("Origin") != f"http://{host}"):
            return self.reply_json(HTTPStatus.FORBIDDEN, {"error": "请通过服务启动时打印的本地地址访问"})
        url = urlsplit(self.path)
        session = self.server.session
        try:
            if not post and url.path in self.static:
                name, mime = self.static[url.path]
                return self.reply(HTTPStatus.OK, mime, (Path(__file__).parent / name).read_bytes())
            if not post and url.path == "/view/source.jpg" and isinstance(session, LocalSession):
                revision = parse_qs(url.query).get("rev", [""])[0]
                with self.server.session_lock:
                    data = session.source_image(revision)
                return self.reply(HTTPStatus.OK, "image/jpeg", data)
            if not post and url.path in self.images:
                with self.server.session_lock:
                    data = self.view_image(self.images[url.path], parse_qs(url.query))
                mime = ("image/jpeg" if isinstance(session, SampleSession) and url.path == "/view/target_view"
                        else (self.image_types or {}).get(url.path, "image/png"))
                return self.reply(HTTPStatus.OK, mime, data)
            if not post and url.path == "/view/preview.zip" and isinstance(session, PreviewSession):
                revision = parse_qs(url.query).get("rev", [""])[0]
                with self.server.session_lock:
                    data = session.snapshot(revision)
                return self.reply(HTTPStatus.OK, "application/zip", data)
            if not post and url.path == "/api/state":
                with self.server.session_lock:
                    state = session.state()
                return self.reply_json(HTTPStatus.OK, state)
            if post and url.path == "/api/operation":
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096 or self.headers.get_content_type() != "application/json":
                    raise ValueError("请求格式无效")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("请求必须为 JSON 对象")
                with self.server.session_lock:
                    state = session.apply(body)
                return self.reply_json(HTTPStatus.OK, state)
            self.reply_json(HTTPStatus.NOT_FOUND, {"error": "页面不存在"})
        except StaleView as error:
            self.reply_json(HTTPStatus.CONFLICT, {"error": str(error)})
        except ValueError as error:
            self.reply_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception:  # noqa: BLE001 - Report unexpected failures at the HTTP boundary.
            traceback.print_exc()
            self.reply_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "读取或写入失败，请检查启动终端"})

    def do_GET(self):
        self.dispatch()

    def do_POST(self):
        self.dispatch(post=True)

    def log_request(self, code="-", size="-"):
        if isinstance(code, int) and code >= 400:
            super().log_request(code, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--translations", type=Path, default=TRANSLATIONS, help="本地中文译文 JSON")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--retry", action="store_true", help="专项标注 failed / timed_out 待审核任务")
    mode.add_argument("--local", action="store_true", help="从目录中的 ERP JPEG 手工创建任务")
    mode.add_argument("--samples", action="store_true", help="标注自采样本目录中的搜索轨迹")
    mode.add_argument("--preview", action="store_true", help="交互调整 ERP 投影的朝向和视野")
    parser.add_argument("--panorama", type=Path, help="预览模式使用指定的 ERP 图片")
    parser.add_argument("--trajectories", type=Path, default=TRAJECTORIES)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.panorama is not None and (not args.preview or args.dataset is not None):
        parser.error("--panorama 仅用于预览，且不能与 --dataset 同时使用")
    if args.dataset is None and (args.local or (args.preview and args.panorama is None)):
        parser.error("自采模式需要 --dataset，预览模式需要 --dataset 或 --panorama")
    if args.samples and args.output is not None:
        parser.error("自采样本轨迹直接保存到各样本的 trajectories 目录")
    dataset = (args.dataset or (Path(DEFAULT_SAMPLES) if args.samples else DATASET)).resolve()
    if args.samples and not dataset.is_dir():
        parser.error(f"样本目录不存在（{dataset}）")
    default_output = dataset / "annotations" if args.local else OUTPUT
    output = (args.trajectories if args.retry else args.output or default_output).resolve()
    if not (args.preview or args.samples) and (dataset.is_relative_to(output) or (
            output.is_relative_to(dataset) and (not args.local or output != dataset / "annotations"))):
        parser.error("标注目录必须位于原始数据集之外")
    translations = {} if (args.local or args.preview or args.samples) else load_translations(args.translations)
    if not (args.local or args.preview or args.samples or translations):
        print(f"未找到中文译文。可按 README 生成缓存：{args.translations}", flush=True)
    with ExitStack() as context:
        if args.preview:
            try:
                session = PreviewSession(dataset, args.panorama.resolve() if args.panorama else None)
            except (OSError, ValueError) as error:
                parser.error(str(error))
            print(f"预览原图 {session.source}", flush=True)
        elif args.samples:
            context.enter_context(output_lock(dataset))
            try:
                session = SampleSession(dataset)
            except (OSError, ValueError, KeyError) as error:
                parser.error(str(error))
        elif args.retry:
            queue = read_queue(output)
            if not queue or not queue["ready"]:
                parser.error("专项待标注清单尚未完成归档和校验")
            for split in sorted(queue["sources"]):
                context.enter_context(output_lock(output / split))
            session = RetrySession(dataset, output, read_queue(output), translations)
        else:
            context.enter_context(output_lock(output))
            if args.local:
                try:
                    session = LocalSession(dataset, output)
                except (OSError, ValueError) as error:
                    parser.error(str(error))
            else:
                session = Session(dataset, output, translations)
        server = context.enter_context(ThreadingHTTPServer(("127.0.0.1", args.port), Handler))
        server.session = session
        server.session_lock = Lock()
        print(f"APRS 标注工具 http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
