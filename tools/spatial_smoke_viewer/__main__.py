"""Local-only inspector for APRS spatial smoke datasets."""
import argparse
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image

from data_builder.spatial_smoke_geometry import view_mask
from memory.projection import erp_to_perspective


class Handler(BaseHTTPRequestHandler):
    def respond(self, data, content_type='application/json'):
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        try:
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == '/':
                return self.respond(Path(__file__).with_name('index.html').read_bytes(), 'text/html; charset=utf-8')
            if u.path == '/api/index':
                return self.respond(json.dumps(self.server.manifest['samples']).encode())
            if u.path == '/api/sample':
                item = self.server.by_id[q['id'][0]]
                meta = json.loads((self.server.root / item['metadata']).read_text())
                rows = self.server.rows[item['task']]
                return self.respond(json.dumps({'item': item, 'metadata': meta, 'training': rows[item['row']]}).encode())
            if u.path == '/api/image':
                item = self.server.by_id[q['id'][0]]
                meta = json.loads((self.server.root / item['metadata']).read_text())
                kind = q['kind'][0]
                if kind == 'erp':
                    path = Path(meta['source']['path'])
                    return self.respond(path.read_bytes(), 'image/jpeg' if path.suffix.lower() in ('.jpg', '.jpeg') else 'image/png')
                if kind in ('egosphere', 'current_rgb', 'reference', 'mask'):
                    path = (self.server.root / meta[kind]).resolve()
                    if not path.is_relative_to(self.server.root):
                        raise ValueError('Unsafe asset path')
                    return self.respond(path.read_bytes(), 'image/png' if path.suffix == '.png' else 'image/jpeg')
                if kind in ('future', 'overlay'):
                    if kind == 'future' and meta['task'] != 'spatial_memory':
                        raise ValueError('No candidate image')
                    if meta['task'] == 'spatial_memory':
                        candidate = meta['candidates'][int(q['candidate'][0])]
                        pose = (candidate['yaw'], candidate['pitch'])
                    else:
                        pose = meta['reference_pose']
                    if kind == 'future':
                        with Image.open(meta['source']['path']) as im:
                            pano = np.asarray(im.convert('RGB'))
                        rgb, _, _ = erp_to_perspective(pano, *pose, 1920, 1080, meta['hfov'], meta['vfov'])
                    else:
                        with Image.open(self.server.root / meta['egosphere']) as im:
                            rgb = np.asarray(im.convert('RGB')).copy()
                        with Image.open(self.server.root / meta['mask']) as im:
                            hist = np.asarray(im) > 0
                        m = view_mask(*pose, meta['initial_yaw'], *meta['mask_size'])
                        # Green = already seen portion of selected view; red = new portion.
                        layer = np.zeros((*m.shape, 3), np.uint8)
                        layer[m & hist] = (30, 220, 90)
                        layer[m & ~hist] = (245, 50, 40)
                        layer = cv2.resize(layer, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
                        covered = layer.any(axis=2)
                        rgb[covered] = ((rgb[covered].astype(np.uint16) + layer[covered]) // 2).astype(np.uint8)
                    buf = io.BytesIO()
                    Image.fromarray(rgb).save(buf, format='JPEG', quality=88)
                    return self.respond(buf.getvalue(), 'image/jpeg')
            self.send_error(404)
        except (KeyError, ValueError, IndexError, OSError) as exc:
            self.send_error(400, str(exc))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=Path('datasets/APRS_Spatial_Smoke_v1'))
    p.add_argument('--port', type=int, default=8765)
    args = p.parse_args()
    root = args.dataset.resolve()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    server.root = root
    server.manifest = json.loads((root / 'manifest.json').read_text())
    server.by_id = {item['id']: item for item in server.manifest['samples']}
    server.rows = {task: [json.loads(line) for line in (root / f'{task}.jsonl').read_text().splitlines()] for task in ('spatial_memory', 'spatial_localization')}
    print(f'http://127.0.0.1:{args.port}/', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
