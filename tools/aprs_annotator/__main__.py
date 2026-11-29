"""Run the loopback-only APRS annotation web server."""

import argparse
import json
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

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

    def dispatch(self, post=False):
        host = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != host or (post and self.headers.get("Origin") != f"http://{host}"):
            return self.reply_json(HTTPStatus.FORBIDDEN, {"error": "请通过服务启动时打印的本地地址访问"})
        url = urlsplit(self.path)
        session = self.server.session
        try:
            if not post and url.path in STATIC:
                name, mime = STATIC[url.path]
                return self.reply(HTTPStatus.OK, mime, Path(__file__).with_name(name).read_bytes())
            if not post and url.path in IMAGES:
                revision = parse_qs(url.query).get("rev", [""])[0]
                with self.server.session_lock:
                    data = session.image(IMAGES[url.path], revision)
                return self.reply(HTTPStatus.OK, "image/png", data)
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
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--translations", type=Path, default=TRANSLATIONS, help="本地中文译文 JSON")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.dataset.resolve()):
        parser.error("标注目录必须位于原始数据集之外")
    translations = load_translations(args.translations)
    if not translations:
        print(f"未找到中文译文。可按 README 生成缓存：{args.translations}", flush=True)
    with output_lock(args.output), ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.session = Session(args.dataset, args.output, translations)
        server.session_lock = Lock()
        print(f"APRS 标注工具 http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
