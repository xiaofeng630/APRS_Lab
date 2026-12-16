"""Local inspection of paired action-reasoning inputs and offline scores."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from data_builder.action_reasoning_smoke import OUTPUT


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            u = urlparse(self.path)
            if u.path == '/':
                data, mime = Path(__file__).with_name('index.html').read_bytes(), 'text/html; charset=utf-8'
            elif u.path == '/api/index':
                data, mime = json.dumps(self.server.items).encode(), 'application/json'
            elif u.path == '/api/sample':
                index = int(parse_qs(u.query)['index'][0])
                if not 0 <= index < len(self.server.items):
                    raise ValueError('Invalid index')
                data = (self.server.root / self.server.items[index]['metadata']).read_bytes()
                mime = 'application/json'
            elif u.path.startswith('/file/'):
                path = (self.server.root / u.path.removeprefix('/file/')).resolve()
                if not path.is_relative_to(self.server.root) or path.suffix != '.png':
                    raise ValueError('Only dataset PNGs may be served')
                data, mime = path.read_bytes(), 'image/png'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)
        except (KeyError, ValueError, IndexError, OSError) as exc:
            self.send_error(400, str(exc))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=OUTPUT)
    p.add_argument('--port', type=int, default=8768)
    a = p.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', a.port), Handler)
    server.root = a.dataset.resolve()
    server.items = json.loads((server.root / 'manifest.json').read_text())['samples']
    print(f'http://127.0.0.1:{a.port}/', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == '__main__':
    main()
