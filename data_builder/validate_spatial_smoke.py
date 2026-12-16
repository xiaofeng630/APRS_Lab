"""Validate generated spatial smoke samples against source data and geometry."""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from camera.hikvision import pan_delta
from data_builder.spatial_smoke import (
    MASK_SIZE,
    gain,
    legal_moves,
    pixel_areas,
    relative_pose,
    sha,
    trajectory,
    view_mask,
)
from memory.projection import erp_to_perspective
from tools.aprs_annotator.geometry import HFOV, VFOV


def check(value, message):
    if not value:
        raise AssertionError(message)


def validate(root, source, memory_count, localization_count, min_steps, max_steps):
    manifest = json.loads((root / 'manifest.json').read_text())
    rows = {task: [json.loads(x) for x in (root / f'{task}.jsonl').read_text().splitlines()] for task in ('spatial_memory', 'spatial_localization')}
    counts = {k: len(v) for k, v in rows.items()}
    check(counts == {'spatial_memory': memory_count, 'spatial_localization': localization_count}, f'counts {counts}')
    check([json.loads(x) for x in (root / 'all.jsonl').read_text().splitlines()] == rows['spatial_memory'] + rows['spatial_localization'], 'all.jsonl')
    info = json.loads((root / 'dataset_info.json').read_text())
    check(all(info[k]['formatting'] == 'sharegpt' and info[k]['file_name'] == k + '.jsonl' for k in (*rows, 'all')), 'dataset registration')
    check(len(manifest['samples']) == sum(counts.values()) and len({s['id'] for s in manifest['samples']}) == sum(counts.values()), 'manifest identities')
    train = pq.read_table(source / 'data/train.parquet', columns=['image_path']).column(0).to_pylist()
    test = pq.read_table(source / 'data/test.parquet', columns=['Filename']).column(0).to_pylist()
    check(all((source / 'test' / x).is_file() for x in set(test)), 'missing official test panorama')
    test_hashes = {sha(source / 'test' / x) for x in set(test)}
    train_paths = {str((source / x).resolve()) for x in train}
    for s in manifest['sources']:
        check(s['split'] == 'train' and s['path'] in train_paths, 'source is not in official train')
        check(Path(s['path']).name not in test and sha(Path(s['path'])) == s['sha256'] and s['sha256'] not in test_hashes, 'train/test panorama overlap')
    check(len({s['sha256'] for s in manifest['sources']}) == len(manifest['sources']), 'duplicate sources')
    # Independent closed-form pinhole solid angle versus discretized sphere grid.
    a, b = math.tan(math.radians(HFOV / 2)), math.tan(math.radians(VFOV / 2))
    solid_angle = 4 * math.atan(a * b / math.sqrt(1 + a*a + b*b))
    probe = view_mask(0, 0, 0, *MASK_SIZE)
    actual = float((probe * pixel_areas(*MASK_SIZE)).sum())
    check(abs(actual / solid_angle - 1) < .02, 'solid-angle discrepancy')
    check(np.array_equal(view_mask(179, 15, 40, *MASK_SIZE), view_mask(-181, 15, 40, *MASK_SIZE)), 'seam mask')
    check(relative_pose((179, 10), (-179, -5)) == {'delta_yaw': 2, 'delta_pitch': -15}, 'seam angle')
    rng = random.Random(manifest['seed'])
    expected = [trajectory(rng, i, min_steps, max_steps) for i in range(max(counts.values()))]
    gains, yaw, pitch, cover, textures = [], [], [], [], []
    for item in manifest['samples']:
        m = json.loads((root / item['metadata']).read_text())
        row = rows[item['task']][item['row']]
        check(m['source'] in manifest['sources'], 'unknown source')
        check((m['poses'], m['actions']) == expected[m['index']], 'seed/trajectory mismatch')
        check(len(m['poses']) == len(m['actions']) + 1, 'trajectory length')
        check(row.keys() == {'images', 'conversations'}, 'unexpected training fields')
        check([x['from'] for x in row['conversations']] == ['human', 'gpt'], 'sharegpt roles')
        question, answer = (x['value'] for x in row['conversations'])
        check(question.count('<image>') == len(row['images']), 'image placeholders')
        check(row['images'] == ([m['egosphere']] if item['task'] == 'spatial_memory' else [m['egosphere'], m['reference']]), 'input image order')
        check(m['source']['path'] not in question and m['mask'] not in question and m['reference'] not in question, 'input path leakage')
        for path in set(row['images'] + [m['egosphere'], m['current_rgb'], m['reference'], m['mask']]):
            p = (root / path).resolve()
            check(p.is_relative_to(root) and p.is_file(), 'missing/unsafe image')
            with Image.open(p) as im:
                im.verify()
        with Image.open(root / m['egosphere']) as im:
            check(im.size == (1920, 960), 'EgoSphere resolution')
        with Image.open(root / m['current_rgb']) as im:
            check(im.size == (1920, 1080), 'RGB resolution')
        mask = np.zeros(MASK_SIZE[::-1], bool)
        areas = []
        for j, pose in enumerate(m['poses']):
            v = view_mask(*pose, m['initial_yaw'], *MASK_SIZE)
            before = mask.copy()
            mask |= v
            check(np.all(mask | ~before), 'coverage decreased')
            check(np.array_equal(mask | v, mask), 'repeating view increased coverage')
            areas.append(float((mask * pixel_areas(*MASK_SIZE)).sum()))
            if j:
                a = m['actions'][j-1]
                valid = legal_moves(*m['poses'][j-1])
                check(any((x['delta_theta'], x['delta_phi'], x['yaw'], x['pitch']) == (a['delta_theta'], a['delta_phi'], *pose) for x in valid), 'invalid trajectory action')
        check(np.allclose(areas, m['history_area_sr'], atol=1e-12), 'history area')
        with Image.open(root / m['mask']) as im:
            check(np.array_equal(mask, np.asarray(im) > 0), 'stored mask mismatch')
        cover.append(areas[-1] / (4 * math.pi))
        ri = m['reference_index']
        check(0 <= ri < len(m['poses']) - 1 and m['reference_pose'] == m['poses'][ri], 'reference not an earlier observation')
        refmask = view_mask(*m['reference_pose'], m['initial_yaw'], *MASK_SIZE)
        check(not np.any(refmask & ~mask), 'reference includes unobserved rays')
        with Image.open(m['source']['path']) as im:
            pano = np.asarray(im.convert('RGB'))
        ref, _, _ = erp_to_perspective(pano, *m['reference_pose'], 1920, 1080, HFOV, VFOV)
        with Image.open(root / m['reference']) as im:
            decoded = np.asarray(im.convert('RGB'))
        check(float(np.mean(np.abs(ref.astype(np.int16) - decoded.astype(np.int16)))) < 12, 'reference image differs from earlier observation')
        textures.append(float(np.std(decoded[::16, ::16])))
        if item['task'] == 'spatial_memory':
            legal = legal_moves(*m['current_pose'])
            check(len(legal) == len(m['candidates']) and len(legal) == len(m['legal_action_mask']), 'candidate count')
            labels = json.loads(answer)
            check(len(labels) == len(legal), 'candidate answers')
            for candidate, action in zip(m['candidates'], legal, strict=True):
                check(all(candidate[k] == action[k] for k in action), 'candidate pose')
                v = view_mask(candidate['yaw'], candidate['pitch'], m['initial_yaw'], *MASK_SIZE)
                values = gain(mask, v)
                check(all(abs(candidate[k] - values[k]) < 1e-12 for k in values), 'non-reproducible candidate label')
                check(0 <= values['new_fraction'] <= 1 and abs(values['new_fraction'] + values['overlap_fraction'] - 1) < 1e-12, 'invalid gain')
                key = f"{action['delta_theta']},{action['delta_phi']}"
                check(labels[key] == float(f"{values['new_fraction']:.2f}"), 'rounded answer mismatch')
                gains.append(values['new_fraction'])
            best = max(x['new_fraction'] for x in m['candidates'])
            check(m['best_moves'] == [[x['delta_theta'], x['delta_phi']] for x in m['candidates'] if abs(x['new_fraction'] - best) < 1e-12], 'ties')
        else:
            label = json.loads(answer)
            check(label == relative_pose(m['current_pose'], m['reference_pose']), 'reference label')
            check(abs(pan_delta(m['current_pose'][0] + label['delta_yaw'], m['reference_pose'][0])) < 1e-8 and abs(m['current_pose'][1] + label['delta_pitch'] - m['reference_pose'][1]) < 1e-8, 'pose recovery')
            yaw.append(label['delta_yaw']); pitch.append(label['delta_pitch'])
    stats = lambda v: {'count': len(v), 'min': float(np.min(v)), 'median': float(np.median(v)), 'mean': float(np.mean(v)), 'max': float(np.max(v))}
    report = {'result': 'passed', 'samples': counts, 'source_count': len(manifest['sources']), 'candidate_gain': stats(gains), 'delta_yaw': stats(yaw), 'delta_pitch': stats(pitch), 'coverage_sphere': stats(cover), 'reference_rgb_std': stats(textures), 'gain_zero_count': sum(x < 1e-12 for x in gains), 'gain_one_count': sum(x > 1 - 1e-12 for x in gains), 'checks': ['all files and ShareGPT records', 'official train/test filename and SHA-256 isolation', 'monotonic/repeated observations', 'all candidate masks and full-precision gains recomputed', 'seeded trajectories reproduced', 'reference source, coverage and pixels', 'pose recovery and seam', 'closed-form solid angle', 'training input isolation'], 'limitations': ['Official APRS metadata does not provide verified scene groups across different panorama files.', '480x240 mask discretizes field-of-view boundaries.']}
    (root / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=Path('datasets/APRS_Spatial_Smoke_v1'))
    p.add_argument('--source', type=Path, default=Path('/home/xiaofeng/datasets/APRS/APRS_dataset'))
    p.add_argument('--memory-count', type=int, default=20)
    p.add_argument('--localization-count', type=int, default=20)
    p.add_argument('--min-steps', type=int, default=1)
    p.add_argument('--max-steps', type=int, default=15)
    a = p.parse_args()
    validate(a.dataset.resolve(), a.source.resolve(), a.memory_count, a.localization_count, a.min_steps, a.max_steps)


if __name__ == '__main__':
    main()
