"""Local inspector for model inputs and separate offline label visualizations."""
import argparse
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from PIL import Image
from camera.hikvision import pan_delta
from data_builder.spherical_bench import ROOT, TASKS, marker, pix


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            url = urlparse(self.path)
            q = parse_qs(url.query)
            if url.path == '/':
                data, content = Path(__file__).with_name('index.html').read_bytes(), 'text/html; charset=utf-8'
            elif url.path == '/api/index':
                data, content = json.dumps(self.server.manifest['samples']).encode(), 'application/json'
            else:
                item = self.server.by_id[q['id'][0]]
                m = json.loads((self.server.root/item['metadata']).read_text())
                if url.path == '/api/sample':
                    data = json.dumps({'metadata': m, 'main': self.server.rows[item['task']][item['row']], 'pair': self.server.pairs.get(item['id'])}).encode()
                    content = 'application/json'
                elif url.path == '/api/image':
                    kind = q['kind'][0]
                    if kind == 'input':
                        row = self.server.rows[item['task']][item['row']]
                        path = (self.server.root / row['images'][int(q.get('index', ['0'])[0])]).resolve()
                        if not path.is_relative_to(self.server.root):
                            raise ValueError('Unsafe path')
                        data = path.read_bytes()
                        content = 'image/jpeg' if path.suffix.lower() in ('.jpg', '.jpeg') else 'image/png'
                    elif kind == 'overlay':
                        with Image.open(self.server.root/m['history_egosphere']) as im:
                            rgb = np.array(im.convert('RGB'))
                        if m['task'] == TASKS[2]:
                            marker(rgb, pix(m['a']), (255, 0, 0), 'A')
                            marker(rgb, pix(m['b']), (0, 125, 255), 'B')
                        else:
                            marker(rgb, pix([m['label']['pan'], m['label']['tilt']]), (255, 0, 0))
                        if m['task'] == TASKS[1]:
                            ann = m['annotation']; w, h = ann['Img_W'], ann['Img_H']
                            x0 = (ann['Box_X']/w*360-180-m['initial_yaw']+180)%360/360*1920
                            x1 = x0 + ann['Box_W']/w*1920
                            y0, y1 = ann['Box_Y']/h*960, (ann['Box_Y']+ann['Box_H'])/h*960
                            for shift in (-1920, 0, 1920):
                                cv2.rectangle(rgb, (round(x0+shift), round(y0)), (round(x1+shift), round(y1)), (255, 220, 0), 3)
                        buf = io.BytesIO(); Image.fromarray(rgb).save(buf, format='PNG')
                        data, content = buf.getvalue(), 'image/png'
                    else:
                        raise ValueError('Unknown image')
                else:
                    self.send_error(404); return
            self.send_response(200)
            self.send_header('Content-Type', content)
            self.send_header('Cache-Control', 'no-store')
            self.end_headers(); self.wfile.write(data)
        except (ValueError, KeyError, IndexError, OSError) as exc:
            self.send_error(400, str(exc))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=ROOT)
    p.add_argument('--port', type=int, default=8767)
    a = p.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', a.port), Handler)
    server.root = a.dataset.resolve()
    server.manifest = json.loads((server.root/'manifest.json').read_text())
    server.by_id = {x['id']: x for x in server.manifest['samples']}
    server.rows = {t: [json.loads(x) for x in (server.root/(t+'.jsonl')).read_text().splitlines()] for t in TASKS}
    server.pairs = {x['source_id']: x for x in (json.loads(line) for line in (server.root/'paired_2d.jsonl').read_text().splitlines())}
    print(f'http://127.0.0.1:{a.port}/', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == '__main__':
    main()
