"""Generate the locally reserved APRS spherical benchmark, without model inference."""
import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from camera.hikvision import Observation, pan_delta
from data_builder.aprs_visibility import box_angles, box_mask
from data_builder.spatial_smoke import DEFAULT_SOURCE, sha, write_image, write_json
from data_builder.spatial_smoke_geometry import pixel_areas, view_mask
from memory.egosphere import EgoSphere
from memory.projection import erp_pixel_to_angles, erp_to_perspective
from tools.aprs_annotator.geometry import HFOV, VFOV, RGB_SIZE

ROOT = Path('datasets/APRS_Spherical_Bench_v1')
APRS = Path('/home/xiaofeng/datasets/APRS')
TASKS = ('spherical_point_localization', 'spherical_object_localization', 'spherical_relative_reasoning', 'spherical_view_matching')
SIZE = (480, 240)


def training_inventory(aprs=APRS):
    sources = {}
    for version in range(1, 5):
        p = aprs / f'APRS_SFT_SmallFOV_Train_v{version}/train.jsonl'
        if p.is_file():
            sources[f'APRS_SFT_v{version}'] = {json.loads(line)['scene_id'] for line in p.read_text().splitlines() if line.strip()}
    p = aprs / 'APRS_RL_SmallFOV/tasks/train.json'
    if p.is_file():
        sources['APRS_GRPO_train_pool'] = {Path(row['panorama']).name for row in json.loads(p.read_text())}
    for name in ('APRS_Spatial_Smoke_v1', 'APRS_ActionSpatial_Smoke_v1'):
        p = Path('datasets') / name / 'manifest.json'
        if p.is_file():
            sources[name] = {Path(row['path']).name for row in json.loads(p.read_text())['sources']}
    return sources


def select_sources(source, rng):
    rows = pq.read_table(source / 'data/train.parquet').to_pylist()
    test = set(pq.read_table(source / 'data/test.parquet', columns=['Filename']).column(0).to_pylist())
    test_paths = [source / 'test' / n for n in test]
    if any(not p.is_file() for p in test_paths):
        raise ValueError('Official test files incomplete')
    inventory = training_inventory()
    excluded = set().union(*inventory.values(), test)
    # Exclude identical images even if filenames changed, for all traceable inventories.
    excluded_hash = {sha(p) for p in test_paths}
    for name in excluded - test:
        p = source / 'train' / name
        if p.is_file():
            excluded_hash.add(sha(p))
    candidates = []
    for row in rows:
        try:
            box_angles(row)
            if row['Category'] != 'UNIQ' or row['Filename'] in excluded or not row['Description'].strip():
                continue
            if any(s in row['Description'] for s in ('<image>', '<|')):
                continue
            # Require a substantial box and avoid overly large, distorted objects.
            if not (0.025 <= row['Box_W']/row['Img_W'] <= .18 and .03 <= row['Box_H']/row['Img_H'] <= .18):
                continue
            if not (source / row['image_path']).is_file():
                continue
            candidates.append(row)
        except (ValueError, TypeError, KeyError):
            continue
    rng.shuffle(candidates)
    selected, hashes = [], set()
    for row in candidates:
        path = source / row['image_path']
        digest = sha(path)
        if row['Filename'] in {x['row']['Filename'] for x in selected} or digest in excluded_hash or digest in hashes:
            continue
        # Centered witness observation plus its mask; avoid expensive failed renders.
        yaw, pitch = box_center(row)
        m = view_mask(yaw, pitch, yaw, *SIZE)
        bm = box_mask(box_angles(row), math.radians(yaw), *SIZE)
        if bm.sum() == 0 or (bm & m).sum() / bm.sum() < .8:
            continue
        selected.append({'row': row, 'sha256': digest})
        hashes.add(digest)
        if len(selected) == 50:
            break
    if len(selected) != 50:
        raise ValueError(f'Only {len(selected)} distinct eligible training panoramas')
    return selected, inventory


def box_center(row):
    return erp_pixel_to_angles(row['Box_X'] + row['Box_W']/2, row['Box_Y'] + row['Box_H']/2, row['Img_W'], row['Img_H'])


def pix(pt):
    return [int(((pt[0]+180) % 360)/360*1920), min(959, max(0, int((90-pt[1])/180*960)))]


def pt_at(pixel):
    return list(erp_pixel_to_angles(pixel[0] + .5, pixel[1] + .5, 1920, 960))


def marker(image, point, color, letter=None):
    x, y = point
    for shift in (-1920, 0, 1920):
        center = (x+shift, y)
        cv2.circle(image, center, 12, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(image, center, 9, color, -1, cv2.LINE_AA)
        if letter:
            cv2.putText(image, letter, (x+shift+14, max(20, y-12)), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.putText(image, letter, (x+shift+14, max(20, y-12)), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 0), 2, cv2.LINE_AA)


def relative_points(i):
    base = [-140, -100, -60, -20, 20, 60, 100, 140][(i//5) % 8]
    group = i % 5
    if group == 0:
        a, b, kind = [base, 0], [pan_delta(base+30, 0), 0], 'horizontal'
    elif group == 1:
        a, b, kind = [base, -25], [base, 15], 'vertical'
    elif group == 2:
        a, b, kind = [base, -20], [pan_delta(base+35, 0), 20], 'mixed'
    elif group == 3:
        a, b, kind = [175, -10], [-175, 10], 'seam'
    else:
        a, b, kind = [base, 60], [pan_delta(base+35, 0), 70], 'high_latitude'
    if (i // 5) % 2:
        a, b = b, a
    return a, b, kind


def seam_status(task, ann, initial, point_pixel, a, b):
    if task == TASKS[0]:
        return min(point_pixel[0], 1920-point_pixel[0]) <= 80
    if task == TASKS[1]:
        start = ((ann['Box_X']/ann['Img_W']*360 - 180 - initial + 180) % 360)/360
        return start + ann['Box_W']/ann['Img_W'] > 1
    if task == TASKS[2]:
        return abs(b[0]-a[0]) > 180
    mask = view_mask(pan_delta(initial+a[0], 0), a[1], initial, *SIZE)
    return bool(mask[:, 0].any() and mask[:, -1].any())


def object_checks(ann, all_rows, clean, initial):
    mask = box_mask(box_angles(ann), math.radians(initial), *SIZE)
    small = cv2.resize(clean, SIZE, interpolation=cv2.INTER_AREA)
    pixels = small[mask]
    return {'official_category_is_uniq': ann['Category'] == 'UNIQ',
            'same_description_in_panorama': sum(r['Filename'] == ann['Filename'] and r['Description'].strip().casefold() == ann['Description'].strip().casefold() for r in all_rows),
            'box_rgb_std': float(pixels.std()) if len(pixels) else 0.0,
            'interpretation': 'Automatic checks do not establish semantic uniqueness or recognizability.'}


def jsonl(path, data):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in data), encoding='utf-8')


def build(out, source):
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Output must be empty: {out}')
    out.mkdir(parents=True, exist_ok=True)
    for d in ('images', 'masks', 'metadata'):
        (out / d).mkdir(exist_ok=True)
    rng = random.Random(42)
    selected, inventory = select_sources(source, rng)
    annotations = pq.read_table(source / 'data/train.parquet', columns=['Filename', 'Description']).to_pylist()
    rows, pairs, manifest, reserves = {t: [] for t in TASKS}, [], [], []
    common_prompt = ('The image is a partial equirectangular history. The horizontal center is pan 0°, relative to initial yaw; '
                     'pan increases right in [-180°,180°) and wraps at the edges. Tilt increases up from the horizontal equator '
                     'in [-90°,90°]. Gray grid spacing is 30°. ')
    for i, entry in enumerate(selected):
        ann = entry['row']
        yaw, pitch = box_center(ann)
        offset = [-150, -110, -70, -35, 35, 70, 110, 150][i % 8]
        initial = pan_delta(yaw-offset, 0)
        init_pitch = [-30, -15, 0, 15, 30][i % 5]
        a, b, kind = relative_points(i)
        poses = [[initial, init_pitch], [yaw, pitch], [pan_delta(initial+a[0], 0), a[1]], [pan_delta(initial+b[0], 0), b[1]]]
        for j in range(i % 4):
            poses.append([pan_delta(initial + (-90 + j*45), 0), [-30, 0, 30][j % 3]])
        with Image.open(source / ann['image_path']) as im:
            pano = np.asarray(im.convert('RGB'))
        ego = EgoSphere(1920, 960, center_on_initial_pan=True)
        hmask = np.zeros(SIZE[::-1], bool)
        match_rgb = None
        for j, (pan, tilt) in enumerate(poses):
            rgb, _, _ = erp_to_perspective(pano, pan, tilt, *RGB_SIZE, HFOV, VFOV)
            ego.update(Observation(rgb, pan, tilt, 1.0, HFOV, VFOV, *RGB_SIZE, '', j))
            hmask |= view_mask(pan, tilt, initial, *SIZE)
            if j == 2:
                match_rgb = rgb.copy()
        # The unadorned grid contains no trajectory, current crosshair or future outline.
        clean = ego._grid_image()
        assert not np.array_equal(clean, ego.render_numbered())
        bg = write_image(out, f'images/{i:03}-history.png', clean)
        mp = write_image(out, f'images/{i:03}-match.jpg', match_rgb)
        hp = write_image(out, f'masks/{i:03}.png', hmask.astype(np.uint8)*255)
        # Point center alternates among observed poses, including seam and high latitude.
        point_pose = [a, b, [offset, pitch], [0, init_pitch]][i % 4]
        pp = pix(point_pose)
        point = pt_at(pp)
        point_image = clean.copy()
        marker(point_image, pp, (255, 0, 0))
        point_path = write_image(out, f'images/{i:03}-point.png', point_image)
        pa, pb = pix(a), pix(b)
        at, bt = pt_at(pa), pt_at(pb)
        rel_image = clean.copy()
        marker(rel_image, pa, (255, 0, 0), 'A')
        marker(rel_image, pb, (0, 125, 255), 'B')
        rel_path = write_image(out, f'images/{i:03}-relative.png', rel_image)
        bm = box_mask(box_angles(ann), math.radians(initial), *SIZE)
        visible = float((bm & hmask).sum()/bm.sum())
        if visible < .8:
            raise ValueError(f'Insufficient object box coverage: {i} {visible}')
        target = [pan_delta(yaw, initial), pitch]
        q5 = lambda value: round(value / 5) * 5
        delta = [pan_delta(bt[0], at[0]), bt[1]-at[1]]
        labels = [dict(zip(('pan', 'tilt'), point)), dict(zip(('pan', 'tilt'), target)),
                  dict(zip(('delta_pan', 'delta_tilt'), delta)), dict(zip(('pan', 'tilt'), a))]
        questions = [common_prompt + 'Give the spherical PT coordinates of the red marker. Return JSON {"pan":...,"tilt":...}.',
                     common_prompt + f"Locate the following object: {ann['Description']}. Return JSON {{\"pan\":...,\"tilt\":...}}.",
                     common_prompt + 'The red marker is A and blue marker is B. From A, give the shortest relative pan and the tilt change to face B. Return JSON {"delta_pan":...,"delta_tilt":...}.',
                     common_prompt + 'Match the perspective view to the historical image. Give its viewing center as JSON {"pan":...,"tilt":...}.']
        inputs = [[point_path], [bg], [rel_path], [mp, bg]]
        box = [ann[k] for k in ('Box_X', 'Box_Y', 'Box_W', 'Box_H')]
        source_meta = {'id': ann['Filename'], 'path': str((source / ann['image_path']).resolve()), 'sha256': entry['sha256'], 'split': 'official_train_reserved'}
        reserves.append(source_meta)
        for task, label, question, images in zip(TASKS, labels, questions, inputs, strict=True):
            idx = len(rows[task]); sid = f'{task}-{i:03}'
            question = ''.join('<image>\n' for _ in images) + question
            record = {'images': images, 'conversations': [{'from': 'human', 'value': question}, {'from': 'gpt', 'value': json.dumps(label, separators=(',', ':'))}]}
            meta = {'id': sid, 'task': task, 'source': source_meta, 'initial_yaw': initial, 'poses': poses,
                    'history_mask': hp, 'history_egosphere': bg, 'coverage_sphere': float((hmask * pixel_areas(*SIZE)).sum()/(4*math.pi)),
                    'label': label, 'marker_pixels': [pp] if task == TASKS[0] else ([pa, pb] if task == TASKS[2] else []),
                    'erp_pixel': [((initial + (label['pan'] if task != TASKS[2] else bt[0]) + 180) % 360)/360*ann['Img_W'],
                                  (90 - (label['tilt'] if task != TASKS[2] else bt[1]))/180*ann['Img_H']],
                    'cross_seam': seam_status(task, ann, initial, pp, a, b)}
            if task == TASKS[1]:
                meta.update({'annotation': ann, 'box': box, 'original_box_cross_seam': ann['Box_X'] % ann['Img_W'] + ann['Box_W'] > ann['Img_W'], 'box_coverage': visible, 'visibility_method': 'geometric box pixel coverage, approximate',
                             'automatic_checks': object_checks(ann, annotations, clean, initial),
                             'review_status': 'manual_review_required', 'review_reason': 'official UNIQ description and geometric visibility; uniqueness and recognizability not manually verified'})
            if task == TASKS[2]:
                meta.update({'a': at, 'b': bt, 'case': kind, 'quantized_5deg': {'delta_pan': q5(delta[0]), 'delta_tilt': q5(delta[1])}})
            if task == TASKS[3]:
                meta['reference_pose'] = poses[2]
            write_json(out / f'metadata/{sid}.json', meta)
            rows[task].append(record)
            manifest.append({'id': sid, 'task': task, 'row': idx, 'metadata': f'metadata/{sid}.json', 'cross_seam': meta['cross_seam']})
            if task in TASKS[:2]:
                # Same images, and no model-facing path to annotations or labels.
                norm = {'x': round(((label['pan']+180) % 360)/360*1000, 5), 'y': round((90-label['tilt'])/180*1000, 5)}
                pair_question = question.replace('spherical PT coordinates', 'ERP normalized coordinates').replace('Return JSON {"pan":...,"tilt":...}.', 'Return JSON {"x":...,"y":...} in 0–1000 (x right, y down).')
                pairs.append({'id': sid+'-2d', 'source_id': sid, 'images': images, 'conversations': [{'from': 'human', 'value': pair_question}, {'from': 'gpt', 'value': json.dumps(norm, separators=(',', ':'))}]})
        print(f'Built {i+1}/50', flush=True)
    for task in TASKS:
        jsonl(out / (task+'.jsonl'), rows[task])
    jsonl(out / 'all.jsonl', sum(rows.values(), []))
    jsonl(out / 'paired_2d.jsonl', pairs)
    write_json(out / 'dataset_info.json', {t: {'file_name': t + '.jsonl', 'formatting': 'sharegpt', 'columns': {'messages': 'conversations', 'images': 'images'}} for t in (*TASKS, 'all', 'paired_2d')})
    write_json(out / 'panorama_reservation.json', {'purpose': 'Exclude all IDs and SHA-256 values from future spatial training', 'panoramas': reserves})
    write_json(out / 'manifest.json', {'seed': 42, 'samples': manifest, 'sources': reserves,
        'inventory': {k: {'count': len(v), 'overlap_filenames': sorted(v & {s['id'] for s in reserves})} for k,v in inventory.items()},
        'unknown_provenance': ['HOS SFT models: non-APRS scene IDs cannot be mapped to APRS panorama IDs', 'Other checkpoints or base VLM pretraining without complete source inventory'],
        'official_train_sha256': sha(source/'data/train.parquet'), 'official_test_sha256': sha(source/'data/test.parquet')})
    (out/'README.md').write_text('APRS Spherical Bench v1\n\n50 reserved official-train panoramas; 200 main records and 100 paired 2D records. See panorama_reservation.json before constructing future training sets. This reservation does not prove isolation from untraceable pretraining or other model sources. Official UNIQ boxes are approximate object centers; all descriptions and recognition quality require manual review. Visibility is an unweighted fraction of box ERP pixels on a 480×240 geometric mask; it is not an object-mask measurement. Full original ERPs are offline only. Historical 1920×960 ERP uses initial yaw center, absolute tilt, pixel-edge coordinates; x wraps. Relative action labels retain true values and include nearest-5-degree metadata.\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT)
    p.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    a = p.parse_args()
    build(a.output.resolve(), a.source.resolve())

if __name__ == '__main__':
    main()
