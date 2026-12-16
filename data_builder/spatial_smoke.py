"""Build a reproducible local small-FOV spatial smoke dataset.

Run with the project's qwen_vl environment; see --help for configuration.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from camera.hikvision import Observation, pan_delta
from data_builder.spatial_smoke_geometry import (
    gain,
    legal_moves,
    pixel_areas,
    relative_pose,
    view_mask,
)
from memory.egosphere import EgoSphere
from memory.projection import erp_to_perspective
from tools.aprs_annotator.geometry import ERP_SIZE, HFOV, RGB_SIZE, VFOV

MASK_SIZE = (480, 240)
DEFAULT_SOURCE = Path('/home/xiaofeng/datasets/APRS/APRS_dataset')
DEFAULT_OUTPUT = Path('datasets/APRS_Spatial_Smoke_v1')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_image(root, relative, rgb):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)
    return relative


def sources(root, split, count, seed):
    if split != 'train':
        raise ValueError('Only the confirmed official train split is supported')
    rows = pq.read_table(root / 'data/train.parquet', columns=['Filename', 'image_path']).to_pylist()
    test = pq.read_table(root / 'data/test.parquet', columns=['Filename']).column(0).to_pylist()
    test_names = set(test)
    paths = sorted({row['image_path'] for row in rows if row['Filename'] not in test_names})
    paths = [p for p in paths if (root / p).is_file()]
    random.Random(seed).shuffle(paths)
    # Check selected files against every official test file by content, in addition to filenames.
    # Cache hashes only in memory, never mutate the original dataset.
    test_paths = [root / 'test' / n for n in sorted(test_names) if (root / 'test' / n).is_file()]
    if len(test_paths) != len(test_names):
        raise ValueError('Official test panoramas are incomplete; cannot verify split isolation')
    test_hashes = {sha(p) for p in test_paths}
    selected, digests = [], set()
    for rel in paths:
        path = root / rel
        digest = sha(path)
        if digest in test_hashes or digest in digests:
            continue
        with Image.open(path) as im:
            if im.width != 2 * im.height:
                continue
        selected.append({'id': path.stem, 'path': str(path.resolve()), 'split': split,
                         'source': 'APRS official train.parquet', 'sha256': digest})
        digests.add(digest)
        if len(selected) == count:
            break
    if len(selected) < count:
        raise ValueError(f'Only {len(selected)} distinct eligible panoramas found')
    return selected


def trajectory(rng, index, min_steps, max_steps):
    # Grid-aligned start makes the boundary and seam cases reproducible.
    yaw = 165 if index % 5 == 0 else rng.randrange(-180, 180, 15)
    pitch = rng.choice([-45, -30, -15, 0, 15, 30, 45])
    poses = [[yaw, pitch]]
    acts = []
    n = rng.randint(min_steps, max_steps)
    patterns = [[(15, 0)], [(15, 0), (0, 15), (-15, 0), (0, -15)],
                [(30, 0), (-30, 0)], [(0, 30), (0, -30)],
                [(30, 0), (30, 15), (-15, 0)]]
    seq = patterns[index % len(patterns)]
    for j in range(n):
        dy, dp = seq[j % len(seq)]
        if not -90 <= pitch + dp <= 90:
            dp = -dp
        if not -90 <= pitch + dp <= 90:
            dp = 0
        yaw, pitch = pan_delta(yaw + dy, 0), pitch + dp
        acts.append({'delta_theta': dy, 'delta_phi': dp})
        poses.append([yaw, pitch])
    return poses, acts


def prompt_common(poses):
    return (f'Current yaw {poses[-1][0]:.1f}°, pitch {poses[-1][1]:.1f}°. '
            f'Initial yaw {poses[0][0]:.1f}°. Horizontal FOV {HFOV}°, vertical FOV {VFOV}°. '
            'The numbered EgoSphere is equirectangular, centered on initial yaw; yaw increases right and wraps, '
            'pitch increases up. Grid spacing is 30°. Black unobserved areas may also contain black observed pixels. ')


def save_overlay(out, name, egopath, mask, selected):
    with Image.open(out / egopath) as image:
        rgb = np.asarray(image.convert('RGB')).copy()
    layer = np.zeros((*mask.shape, 3), np.uint8)
    layer[selected & mask] = (30, 220, 90)
    layer[selected & ~mask] = (245, 50, 40)
    layer = cv2.resize(layer, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    visible = layer.any(axis=2)
    rgb[visible] = ((rgb[visible].astype(np.uint16) + layer[visible]) // 2).astype(np.uint8)
    return write_image(out, f'visualization/{name}.png', rgb)


def row_for(task, image_paths, question, answer):
    return {'images': image_paths, 'conversations': [{'from': 'human', 'value': question},
                                                       {'from': 'gpt', 'value': answer}]}


def build(args):
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Output must be empty: {out}')
    out.mkdir(parents=True, exist_ok=True)
    for name in ('images/egosphere', 'images/reference', 'images/current', 'masks', 'metadata', 'visualization'):
        (out / name).mkdir(parents=True, exist_ok=True)
    count = max(args.memory_count, args.localization_count)
    if count == 0 or min(args.memory_count, args.localization_count) < 0:
        raise ValueError('Specify nonnegative counts with at least one sample')
    if not 1 <= args.min_steps <= args.max_steps <= 100:
        raise ValueError('Require 1 <= min-steps <= max-steps <= 100')
    srcs = sources(args.source.resolve(), args.split, min(count, max(10, args.source_count)), args.seed)
    rng = random.Random(args.seed)
    rows = {'spatial_memory': [], 'spatial_localization': []}
    manifest = []
    for i in range(count):
        src = srcs[i % len(srcs)]
        with Image.open(src['path']) as im:
            pano = np.asarray(im.convert('RGB'))
        poses, actions = trajectory(rng, i, args.min_steps, args.max_steps)
        # Prefer textured historical views outside the current center, without
        # ever synthesizing a new reference pose. This is a heuristic, not a
        # guarantee of semantic uniqueness.
        scored = []
        for k, historical in enumerate(poses[:-1]):
            preview, _, _ = erp_to_perspective(pano, *historical, 320, 180, HFOV, VFOV)
            gray = cv2.cvtColor(preview, cv2.COLOR_RGB2GRAY)
            texture = float((cv2.Canny(gray, 50, 120) > 0).mean())
            dy = abs(pan_delta(historical[0], poses[-1][0]))
            dp = abs(historical[1] - poses[-1][1])
            scored.append((k, texture, dy, dp))
        eligible = [x for x in scored if x[2] > HFOV / 2 or x[3] > VFOV / 2]
        if not eligible:
            eligible = [x for x in scored if x[2] + x[3] > 0] or scored
        ref_index, texture_score, _, _ = max(eligible, key=lambda x: (x[1], x[2] + x[3]))
        ego = EgoSphere(*ERP_SIZE, center_on_initial_pan=True)
        mask = np.zeros(MASK_SIZE[::-1], bool)
        areas = []
        current_rgb = ref_rgb = None
        for j, (yaw, pitch) in enumerate(poses):
            rgb, _, _ = erp_to_perspective(pano, yaw, pitch, *RGB_SIZE, HFOV, VFOV)
            obs = Observation(rgb, yaw, pitch, 1.0, HFOV, VFOV, *RGB_SIZE, '', j)
            ego.update(obs)
            mask |= view_mask(yaw, pitch, poses[0][0], *MASK_SIZE)
            areas.append(float((mask * pixel_areas(*MASK_SIZE)).sum()))
            if j == ref_index:
                ref_rgb = rgb.copy()
            if j == len(poses) - 1:
                current_rgb = rgb
        base = f'{i:05d}'
        egopath = write_image(out, f'images/egosphere/{base}.png', ego.render_numbered())
        currentpath = write_image(out, f'images/current/{base}.jpg', current_rgb)
        refpath = write_image(out, f'images/reference/{base}.jpg', ref_rgb)
        maskpath = write_image(out, f'masks/{base}.png', mask.astype(np.uint8) * 255)
        common = {'source': src, 'seed': args.seed, 'index': i, 'poses': poses, 'actions': actions,
                  'current_pose': poses[-1], 'initial_yaw': poses[0][0], 'hfov': HFOV, 'vfov': VFOV,
                  'mask': maskpath, 'mask_size': list(MASK_SIZE), 'history_area_sr': areas,
                  'egosphere': egopath, 'current_rgb': currentpath, 'reference': refpath,
                  'reference_index': ref_index, 'reference_pose': poses[ref_index], 'reference_edge_fraction': texture_score}
        if i < args.memory_count:
            cand = []
            for move in legal_moves(*poses[-1]):
                m = view_mask(move['yaw'], move['pitch'], poses[0][0], *MASK_SIZE)
                cand.append({**move, **gain(mask, m)})
            best = max(c['new_fraction'] for c in cand)
            best_moves = [[c['delta_theta'], c['delta_phi']] for c in cand if abs(c['new_fraction'] - best) < 1e-12]
            actions_text = [[c['delta_theta'], c['delta_phi']] for c in cand]
            answer = "{" + ",".join(f'"{c["delta_theta"]},{c["delta_phi"]}":{c["new_fraction"]:.2f}' for c in cand) + "}"
            question = '<image>\n' + prompt_common(poses) + ('For each legal MOVE [delta_theta,delta_phi] in degrees, estimate the fraction of its next view that is newly observed. Output a JSON object keyed by "yaw,pitch" with values to two decimal places. Legal moves: ' + json.dumps(actions_text, separators=(',', ':')))
            row = row_for('spatial_memory', [egopath], question, answer)
            meta = {**common, 'task': 'spatial_memory', 'candidates': cand, 'best_moves': best_moves,
                    'legal_action_mask': actions_text}
            if args.visualization:
                selected = cand[0]
                meta['visualization'] = save_overlay(out, 'memory-' + base, egopath, mask, view_mask(selected['yaw'], selected['pitch'], poses[0][0], *MASK_SIZE))
            sid = 'memory-' + base
            write_json(out / 'metadata' / f'{sid}.json', meta)
            rows['spatial_memory'].append(row)
            manifest.append({'id': sid, 'task': 'spatial_memory', 'row': len(rows['spatial_memory']) - 1, 'metadata': f'metadata/{sid}.json'})
        if i < args.localization_count:
            delta = relative_pose(poses[-1], poses[ref_index])
            answer = json.dumps(delta, separators=(',', ':'))
            question = '<image>\nReference view: <image>\n' + prompt_common(poses) + 'Locate the reference view center. Output JSON with delta_yaw and delta_pitch in degrees from the current orientation. Use the shortest signed yaw in [-180,180); this is an angle difference, not necessarily a single MOVE.'
            row = row_for('spatial_localization', [egopath, refpath], question, answer)
            sid = 'localization-' + base
            meta = {**common, 'task': 'spatial_localization', 'label': delta}
            if args.visualization:
                meta['visualization'] = save_overlay(out, sid, egopath, mask, view_mask(*poses[ref_index], poses[0][0], *MASK_SIZE))
            write_json(out / 'metadata' / f'{sid}.json', meta)
            rows['spatial_localization'].append(row)
            manifest.append({'id': sid, 'task': 'spatial_localization', 'row': len(rows['spatial_localization']) - 1, 'metadata': f'metadata/{sid}.json'})
        print(f'Built state {i + 1}/{count}', flush=True)
    for task, items in rows.items():
        with (out / f'{task}.jsonl').open('w', encoding='utf-8') as f:
            for row in items:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
    with (out / 'all.jsonl').open('w', encoding='utf-8') as f:
        for items in rows.values():
            for row in items:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
    info = {name: {'file_name': f'{name}.jsonl', 'formatting': 'sharegpt', 'columns': {'messages': 'conversations', 'images': 'images'}} for name in (*rows.keys(), 'all')}
    write_json(out / 'dataset_info.json', info)
    write_json(out / 'manifest.json', {'seed': args.seed, 'split': args.split, 'sources': srcs, 'samples': manifest,
                                      'visualization': args.visualization, 'source_train_manifest_sha256': sha(args.source / 'data/train.parquet'),
                                      'source_test_manifest_sha256': sha(args.source / 'data/test.parquet')})
    (out / 'README.md').write_text('APRS_Spatial_Smoke_v1\n=====================\n\nSmoke only; all panoramas come from official APRS train. Never use these panoramas or related scenes in a future independent diagnostic set. APRS metadata does not expose a verified cross-panorama scene grouping; group related scenes manually before a formal split.\n\nFOV 52.76 × 31.18 degrees; RGB 1920×1080; numbered EgoSphere 1920×960. Both MOVE axes use 15° steps and may change together; pitch is constrained to ±90°, zero MOVE is excluded.\n\nThe independent binary coverage mask and gain calculations use a 480×240 ERP grid; per-cell spherical areas are integrated exactly, but the view boundary is discretized. Existing EgoSphere.coverage and Repeat Area Rate use unweighted ERP pixel counts, so their values are not directly comparable. Labels are full precision in metadata and rounded to two decimal places in training answers. Ties use tolerance 1e-12. Original panoramas, masks, poses and candidate outcomes are for supervision and inspection only. Candidate images are generated on demand by the local viewer.\n\nRows use LLaMA-Factory ShareGPT with image paths relative to this directory; sample IDs are linked by manifest.json. Reference images are actual earlier observations, not new renders at unobserved poses.\n', encoding='utf-8')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--memory-count', type=int, default=20)
    p.add_argument('--localization-count', type=int, default=20)
    p.add_argument('--source-count', type=int, default=20)
    p.add_argument('--min-steps', type=int, default=1)
    p.add_argument('--max-steps', type=int, default=15)
    p.add_argument('--split', default='train')
    p.add_argument('--visualization', action=argparse.BooleanOptionalAction, default=True, help='Enable viewer visualizations (rendered on demand)')
    args = p.parse_args()
    build(args)


if __name__ == '__main__':
    main()
