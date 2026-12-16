"""Independently recheck all records, source isolation, masks and labels."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from data_builder.action_spatial_smoke import DEFAULT_SOURCE, OUTPUT, SIZE, TASKS, center, pose_after
from data_builder.spatial_smoke import sha
from data_builder.spatial_smoke_geometry import gain, pixel_areas, view_mask
from tools.aprs_annotator.geometry import HFOV, VFOV


def validate(root, source):
    manifest = json.loads((root / 'manifest.json').read_text())
    rows = {t: [json.loads(x) for x in (root / f'{t}.jsonl').read_text().splitlines()] for t in TASKS}
    assert {t: len(rows[t]) for t in TASKS} == dict.fromkeys(TASKS, 30)
    assert len(manifest['samples']) == len({x['id'] for x in manifest['samples']}) == 90
    assert [json.loads(x) for x in (root / 'all.jsonl').read_text().splitlines()] == sum(rows.values(), [])
    train = set(pq.read_table(source / 'data/train.parquet', columns=['image_path']).column(0).to_pylist())
    test = set(pq.read_table(source / 'data/test.parquet', columns=['Filename']).column(0).to_pylist())
    assert all((source / 'test' / x).is_file() for x in test)
    hashes = {sha(source / 'test' / x) for x in test}
    assert len(manifest['sources']) == len({x['sha256'] for x in manifest['sources']}) == 30
    for s in manifest['sources']:
        p = Path(s['path'])
        assert str(p.relative_to(source)) in train and p.name not in test
        assert sha(p) == s['sha256'] and s['sha256'] not in hashes
    assert np.array_equal(view_mask(179, 75, 0, *SIZE), view_mask(-181, 75, 0, *SIZE))
    a, b = math.tan(math.radians(HFOV / 2)), math.tan(math.radians(VFOV / 2))
    expected = 4 * math.atan(a*b / math.sqrt(1+a*a+b*b))
    for pitch in (0, 75, 90, -90):
        mask = view_mask(0, pitch, 0, *SIZE)
        area = float((mask * pixel_areas(*SIZE)).sum())
        assert abs(area / expected - 1) < .02, (pitch, area, expected)
    coverage, gains, lengths, winners, directions = [], [], Counter(), Counter(), Counter()
    for item in manifest['samples']:
        m = json.loads((root / item['metadata']).read_text())
        row = rows[item['task']][item['row']]
        assert m['task'] == item['task'] and m['source'] in manifest['sources']
        assert row['images'] == [m['current_rgb'], m['egosphere']] and len(row['conversations']) == 2
        assert row['conversations'][0]['value'].count('<image>') == 2
        assert row['conversations'][1]['value'] == m['answer']
        assert m['hfov'] == HFOV and m['vfov'] == VFOV and m['mask_size'] == list(SIZE)
        assert 1 <= len(m['poses']) <= 10 and len(m['poses']) == len(m['actions']) + 1
        assert m['current_pose'] == m['poses'][-1] and m['initial_yaw'] == m['poses'][0][0]
        history = np.zeros(SIZE[::-1], bool)
        for j, p in enumerate(m['poses']):
            if j:
                assert pose_after(m['poses'][j-1], m['actions'][j-1]) == p
            history |= view_mask(*p, m['initial_yaw'], *SIZE)
        def read_mask(path):
            p = (root / path).resolve()
            assert p.is_relative_to(root)
            with Image.open(p) as im:
                assert im.size == SIZE
                return np.asarray(im) > 0
        assert np.array_equal(history, read_mask(m['history_mask']))
        assert abs(float((history * pixel_areas(*SIZE)).sum()) - m['history_area_sr']) < 1e-12
        for path, size in ((m['current_rgb'], (1920, 1080)), (m['egosphere'], (1920, 960))):
            p = (root / path).resolve()
            assert p.is_relative_to(root)
            with Image.open(p) as im:
                assert im.size == size
                im.verify()
        cs = m['candidates']
        assert len(cs) == (4 if item['task'] == TASKS[2] else 1)
        assert len({tuple(c['action']) for c in cs}) == len(cs)
        for c in cs:
            assert pose_after(m['current_pose'], c['action']) == c['pose']
            future = view_mask(*c['pose'], m['initial_yaw'], *SIZE)
            assert np.array_equal(future, read_mask(c['mask']))
            assert abs(gain(history, future)['new_fraction'] - c['gain']) < 1e-12
            norm, pixel = center(c['pose'], m['initial_yaw'])
            assert c['normalized_center'] == norm and c['erp_pixel_center'] == pixel
            assert 0 <= norm[0] <= 1000 and 0 <= norm[1] <= 1000
            gains.append(c['gain'])
            directions[(int(np.sign(c['action'][0])), int(np.sign(c['action'][1])))] += 1
        if item['task'] == TASKS[0]:
            assert json.loads(m['answer']) == cs[0]['normalized_center']
        elif item['task'] == TASKS[1]:
            assert m['answer'] == f"{cs[0]['gain']:.4f}"
        else:
            ranked = sorted((c['gain'] for c in cs), reverse=True)
            assert ranked[0] - ranked[1] >= .10
            assert int(m['answer']) == max(range(4), key=lambda i: cs[i]['gain']) + 1
            winners[m['answer']] += 1
        coverage.append(m['history_area_sr'] / (4 * math.pi))
        lengths[len(m['poses'])] += 1
    report = {'result': 'passed', 'counts': {t: len(rows[t]) for t in TASKS}, 'source_count': len(manifest['sources']),
              'history_observations': dict(sorted(lengths.items())), 'winner_positions': dict(sorted(winners.items())),
              'spherical_coverage_range': [min(coverage), max(coverage)], 'candidate_gain_range': [min(gains), max(gains)],
              'candidate_direction_signs': {str(k): v for k, v in directions.items()},
              'checks': ['official train membership and test filename/SHA-256 isolation', 'all input paths and sizes', 'trajectories and 5-degree action bounds', 'all history and future masks', 'weighted gain, labels and candidate margin', 'ERP seam and high-latitude solid angle'],
              'limitations': ['480×240 coverage masks discretize view boundaries', 'Source metadata has no verified cross-panorama scene grouping']}
    (root / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=OUTPUT)
    p.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    a = p.parse_args()
    validate(a.dataset.resolve(), a.source.resolve())

if __name__ == '__main__':
    main()
