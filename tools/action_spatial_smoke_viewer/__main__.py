"""Local viewer; model inputs and offline label overlays are kept separate."""
import argparse
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image

from data_builder.action_spatial_smoke import OUTPUT, TASKS
from data_builder.spatial_smoke_geometry import view_mask


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            u = urlparse(self.path)
            q = parse_qs(u.query)
            content = 'application/json'
            if u.path == '/':
                data = Path(__file__).with_name('index.html').read_bytes()
                content = 'text/html; charset=utf-8'
            elif u.path == '/api/index':
                data = json.dumps(self.server.manifest['samples']).encode()
            else:
                item = self.server.by_id[q['id'][0]]
                meta = json.loads((self.server.root / item['metadata']).read_text())
                if u.path == '/api/sample':
                    data = json.dumps({'metadata': meta, 'row': self.server.rows[item['task']][item['row']]}).encode()
                elif u.path == '/api/image':
                    kind = q['kind'][0]
                    if kind in ('current_rgb', 'egosphere'):
                        path = (self.server.root / meta[kind]).resolve()
                        if not path.is_relative_to(self.server.root):
                            raise ValueError('Unsafe path')
                        data = path.read_bytes()
                        content = 'image/png' if path.suffix == '.png' else 'image/jpeg'
                    elif kind == 'overlay':
                        c = meta['candidates'][int(q.get('candidate', ['0'])[0])]
                        with Image.open(self.server.root / meta['egosphere']) as im:
                            rgb = np.array(im.convert('RGB'))
                        with Image.open(self.server.root / meta['history_mask']) as im:
                            history = np.array(im) > 0
                        with Image.open(self.server.root / c['mask']) as im:
                            future = np.array(im) > 0
                        current = view_mask(*meta['current_pose'], meta['initial_yaw'], *meta['mask_size'])
                        layer = np.zeros((*future.shape, 3), np.uint8)
                        layer[future & ~history] = (255, 60, 50)
                        layer = cv2.resize(layer, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
                        visible = layer.any(axis=2)
                        rgb[visible] = ((rgb[visible].astype(np.uint16) + layer[visible]) // 2).astype(np.uint8)
                        for mask, color in ((current, (0, 255, 255)), (future, (255, 230, 0))):
                            edge = mask.astype(np.uint8) - cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
                            edge = cv2.resize(edge, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
                            rgb[edge > 0] = color
                        buf = io.BytesIO()
                        Image.fromarray(rgb).save(buf, format='PNG')
                        data, content = buf.getvalue(), 'image/png'
                    else:
                        raise ValueError('Unknown image')
                else:
                    self.send_error(404)
                    return
            self.send_response(200)
            self.send_header('Content-Type', content)
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)
        except (KeyError, ValueError, IndexError, OSError) as exc:
            self.send_error(400, str(exc))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=OUTPUT)
    p.add_argument('--port', type=int, default=8766)
    a = p.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', a.port), Handler)
    server.root = a.dataset.resolve()
    server.manifest = json.loads((server.root / 'manifest.json').read_text())
    server.by_id = {x['id']: x for x in server.manifest['samples']}
    server.rows = {t: [json.loads(x) for x in (server.root / f'{t}.jsonl').read_text().splitlines()] for t in TASKS}
    print(f'http://127.0.0.1:{a.port}/', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == '__main__':
    main()
