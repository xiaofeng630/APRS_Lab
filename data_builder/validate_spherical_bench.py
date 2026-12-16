"""Validate benchmark records, source inventory, images, coverage and geometry."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from camera.hikvision import Observation, pan_delta
from data_builder.aprs_visibility import box_angles, box_mask
from data_builder.spatial_smoke import sha
from data_builder.spatial_smoke_geometry import pixel_areas, view_mask
from data_builder.spherical_bench import DEFAULT_SOURCE, ROOT, SIZE, TASKS, box_center, marker, object_checks, pix, pt_at, relative_points, seam_status, training_inventory
from memory.egosphere import EgoSphere
from memory.projection import erp_to_perspective
from tools.aprs_annotator.geometry import HFOV, VFOV, RGB_SIZE


def validate(root, source):
    manifest = json.loads((root/'manifest.json').read_text())
    reserves = json.loads((root/'panorama_reservation.json').read_text())['panoramas']
    train = pq.read_table(source/'data/train.parquet').to_pylist()
    train_by_name = {}
    for row in train:
        train_by_name.setdefault(row['Filename'], []).append(row)
    test = set(pq.read_table(source/'data/test.parquet', columns=['Filename']).column(0).to_pylist())
    test_paths = [source/'test'/x for x in test]
    assert all(p.is_file() for p in test_paths)
    test_hashes = {sha(p) for p in test_paths}
    inventory = training_inventory()
    excluded_names = set().union(*inventory.values())
    excluded_hashes = {sha(source/'train'/x) for x in excluded_names if (source/'train'/x).is_file()}
    assert len(reserves) == len({s['id'] for s in reserves}) == len({s['sha256'] for s in reserves}) == 50
    assert manifest['sources'] == reserves
    for s in reserves:
        p = Path(s['path'])
        assert s['id'] in train_by_name and s['id'] not in test and s['id'] not in excluded_names
        assert p == (source / train_by_name[s['id']][0]['image_path']).resolve()
        assert sha(p) == s['sha256'] and s['sha256'] not in test_hashes | excluded_hashes
    rows = {t: [json.loads(x) for x in (root/(t+'.jsonl')).read_text().splitlines()] for t in TASKS}
    assert all(len(v) == 50 for v in rows.values())
    assert [json.loads(x) for x in (root/'all.jsonl').read_text().splitlines()] == sum(rows.values(), [])
    pairs = [json.loads(x) for x in (root/'paired_2d.jsonl').read_text().splitlines()]
    assert len(pairs) == 100 and len({x['id'] for x in pairs}) == 100
    pair_by_id = {p['source_id']: p for p in pairs}
    assert len(manifest['samples']) == len({x['id'] for x in manifest['samples']}) == 200
    stats = {t: {'pan': [], 'tilt': [], 'coverage': [], 'seam': 0} for t in TASKS}
    boxes, cases, delta_pan, delta_tilt = [], Counter(), [], []
    for item in manifest['samples']:
        task = item['task']
        meta = json.loads((root/item['metadata']).read_text())
        rec = rows[task][item['row']]
        assert meta['id'] == item['id'] and meta['task'] == task and meta['source'] in reserves
        assert len(meta['poses']) >= 4 and meta['initial_yaw'] == meta['poses'][0][0]
        assert rec['conversations'][0]['value'].count('<image>') == len(rec['images'])
        assert json.loads(rec['conversations'][1]['value']) == meta['label']
        assert [x['from'] for x in rec['conversations']] == ['human', 'gpt']
        for rel in rec['images']:
            p = (root/rel).resolve()
            assert p.is_relative_to(root)
            with Image.open(p) as im:
                assert im.size == ((1920, 1080) if task == TASKS[3] and rel == rec['images'][0] else (1920, 960))
                im.verify()
        assert rec['images'] == ([rec['images'][0], meta['history_egosphere']] if task == TASKS[3] else rec['images'])
        mask = np.zeros(SIZE[::-1], bool)
        for yaw, pitch in meta['poses']:
            assert -180 <= yaw < 180 and -90 <= pitch <= 90
            mask |= view_mask(yaw, pitch, meta['initial_yaw'], *SIZE)
        with Image.open(root/meta['history_mask']) as im:
            assert np.array_equal(np.asarray(im) > 0, mask)
        cov = float((mask * pixel_areas(*SIZE)).sum()/(4*math.pi))
        assert abs(cov-meta['coverage_sphere']) < 1e-12
        label = meta['label']
        state_id = int(item['id'].rsplit('-', 1)[-1])
        object_meta = json.loads((root / f'metadata/{TASKS[1]}-{state_id:03}.json').read_text())
        point_meta = json.loads((root / f'metadata/{TASKS[0]}-{state_id:03}.json').read_text())
        a0, b0, _ = relative_points(state_id)
        assert meta['cross_seam'] == item['cross_seam'] == seam_status(task, object_meta['annotation'], meta['initial_yaw'], point_meta['marker_pixels'][0], a0, b0)
        if task == TASKS[2]:
            a, b = meta['a'], meta['b']
            assert [pt_at(p) for p in meta['marker_pixels']] == [a, b]
            assert label == {'delta_pan': pan_delta(b[0], a[0]), 'delta_tilt': b[1]-a[1]}
            assert abs(abs(label['delta_pan'])-180) > 1e-8
            assert meta['cross_seam'] == (abs(b[0]-a[0]) > 180)
            assert meta['quantized_5deg'] == {k: round(v/5)*5 for k,v in label.items()}
            cases[meta['case']] += 1
            delta_pan.append(label['delta_pan']); delta_tilt.append(label['delta_tilt'])
            pt = b
        else:
            pt = [label['pan'], label['tilt']]
            assert -180 <= pt[0] < 180 and -90 <= pt[1] <= 90
        for p in meta['marker_pixels']:
            # All markers represent genuinely observed rays.
            assert mask[min(SIZE[1]-1, p[1]//4), p[0]//4]
        if task == TASKS[0]:
            assert pt == pt_at(meta['marker_pixels'][0])
        if task == TASKS[1]:
            ann = meta['annotation']
            assert ann in train_by_name[meta['source']['id']] and ann['Category'] == 'UNIQ'
            assert ann['Description'] in rec['conversations'][0]['value']
            yaw, pitch = box_center(ann)
            assert abs(pan_delta(yaw, meta['initial_yaw']) - pt[0]) < 1e-9 and pitch == pt[1]
            bm = box_mask(box_angles(ann), math.radians(meta['initial_yaw']), *SIZE)
            visible = float((bm & mask).sum()/bm.sum())
            assert visible >= .8 and abs(visible-meta['box_coverage']) < 1e-12
            assert meta['review_status'] == 'manual_review_required'
            assert meta['automatic_checks']['official_category_is_uniq']
            assert meta['automatic_checks']['same_description_in_panorama'] >= 1
            boxes.append(visible)
        if task == TASKS[3]:
            assert meta['reference_pose'] in meta['poses']
            assert abs(pan_delta(meta['reference_pose'][0], meta['initial_yaw'])-pt[0]) < 1e-9
            assert meta['reference_pose'][1] == pt[1]
            assert rec['images'][1] == meta['history_egosphere']
            # Prompt only supplies the coordinate convention, no pose or trajectory.
            question = rec['conversations'][0]['value']
            assert 'initial yaw' in question and str(meta['initial_yaw']) not in question
            # Rebuild actual rendered history from original observations to rule out
            # pose marks and target hints; validate perspective against source pixels.
            with Image.open(meta['source']['path']) as im:
                pano = np.asarray(im.convert('RGB'))
            ego = EgoSphere(1920, 960, center_on_initial_pan=True)
            for j, pose in enumerate(meta['poses']):
                rgb, _, _ = erp_to_perspective(pano, *pose, *RGB_SIZE, HFOV, VFOV)
                ego.update(Observation(rgb, *pose, 1.0, HFOV, VFOV, *RGB_SIZE, '', j))
                if j == 2:
                    with Image.open(root/rec['images'][0]) as im:
                        decoded = np.asarray(im.convert('RGB'))
                    assert np.mean(np.abs(rgb.astype(np.int16)-decoded.astype(np.int16))) < 12
            clean = ego._grid_image()
            with Image.open(root/meta['history_egosphere']) as im:
                assert np.array_equal(clean, np.asarray(im.convert('RGB')))
            state_id = item['id'].rsplit('-', 1)[-1]
            for kind in (TASKS[0], TASKS[2]):
                target_meta = json.loads((root/f'metadata/{kind}-{state_id}.json').read_text())
                target_image = rows[kind][int(state_id)]['images'][0]
                marked = clean.copy()
                if kind == TASKS[0]:
                    marker(marked, target_meta['marker_pixels'][0], (255, 0, 0))
                else:
                    marker(marked, target_meta['marker_pixels'][0], (255, 0, 0), 'A')
                    marker(marked, target_meta['marker_pixels'][1], (0, 125, 255), 'B')
                with Image.open(root/target_image) as im:
                    assert np.array_equal(marked, np.asarray(im.convert('RGB')))
        expected_x = ((meta['initial_yaw'] + pt[0] + 180) % 360)/360*train_by_name[meta['source']['id']][0]['Img_W']
        expected_y = (90-pt[1])/180*train_by_name[meta['source']['id']][0]['Img_H']
        assert np.allclose(meta['erp_pixel'], [expected_x, expected_y])
        if task in TASKS[:2]:
            pair = pair_by_id[item['id']]
            assert pair['images'] == rec['images']
            assert json.loads(pair['conversations'][1]['value']) == {'x': round(((pt[0]+180)%360)/360*1000,5), 'y': round((90-pt[1])/180*1000,5)}
            assert pair['conversations'][0]['value'] != rec['conversations'][0]['value']
        stats[task]['pan'].append(pt[0]); stats[task]['tilt'].append(pt[1]); stats[task]['coverage'].append(cov)
        stats[task]['seam'] += bool(meta['cross_seam'])
    assert cases == {'horizontal': 10, 'vertical': 10, 'mixed': 10, 'seam': 10, 'high_latitude': 10}
    assert sum(meta['cross_seam'] for meta in (json.loads((root/i['metadata']).read_text()) for i in manifest['samples'] if i['task']==TASKS[2])) >= 10
    def summary(values):
        return {'min': min(values), 'median': float(np.median(values)), 'max': max(values)}
    result = {'result': 'passed', 'task_counts': {t: len(rows[t]) for t in TASKS}, 'paired_2d': len(pairs),
              'panorama_count': len(reserves), 'relative_cases': dict(cases), 'relative_delta_pan': summary(delta_pan), 'relative_delta_tilt': summary(delta_tilt), 'object_box_coverage': summary(boxes),
              'tasks': {t: {k: summary(v) if isinstance(v, list) else v for k,v in s.items()} for t,s in stats.items()},
              'training_inventory_overlap': {k: len(v & {s['id'] for s in reserves}) for k,v in inventory.items()},
              'unknown_provenance': manifest['unknown_provenance'],
              'limitations': ['All object descriptions and visual recognizability require manual review.', 'Box visibility is a 480×240 ERP pixel approximation, not a mask.', 'Separate file hashes cannot exclude related scenes or unknown model pretraining.']}
    (root/'validation.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=ROOT)
    p.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    a = p.parse_args()
    validate(a.dataset.resolve(), a.source.resolve())

if __name__ == '__main__':
    main()
