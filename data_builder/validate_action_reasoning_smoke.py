"""Recompute paired labels, masks, source reservations and resolution stability."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from data_builder.action_reasoning_smoke import OUTPUT, VARIANTS, MIN_GAP, WINNER_GAP, candidate_overlay, question
from data_builder.action_spatial_smoke import pose_after
from data_builder.spatial_smoke import sha, write_json
from data_builder.spatial_smoke_geometry import gain, view_mask
from data_builder.spherical_bench import SIZE, training_inventory
from tools.aprs_annotator.geometry import HFOV, VFOV


def validate(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    reserved = Path(manifest['reserved_dataset'])
    assert sha(reserved / 'panorama_reservation.json') == manifest['reservation_sha256']
    reserves = json.loads((reserved / 'panorama_reservation.json').read_text())['panoramas']
    assert json.loads((root / 'panorama_reservation.json').read_text())['panoramas'] == reserves == manifest['sources']
    assert len(reserves) == len({s['id'] for s in reserves}) == len({s['sha256'] for s in reserves}) == 50
    inventory = training_inventory()
    overlaps = {k: sorted(v & {s['id'] for s in reserves}) for k,v in inventory.items()}
    assert not any(overlaps.values()), overlaps
    for s in reserves:
        assert sha(Path(s['path'])) == s['sha256']
    rows = {v: [json.loads(x) for x in (root / f'{v}.jsonl').read_text().splitlines()] for v in VARIANTS}
    assert all(len(v) == 50 for v in rows.values())
    assert [json.loads(x) for x in (root / 'all.jsonl').read_text().splitlines()] == sum(rows.values(), [])
    assert len(manifest['samples']) == len({s['id'] for s in manifest['samples']}) == 50
    assert sorted(s['row'] for s in manifest['samples']) == list(range(50))
    winners, directions, lengths, states = Counter(), Counter(), Counter(), set()
    gaps, pair_gaps, high_gaps, high_pair_gaps, errors = [], [], [], [], []
    for item in manifest['samples']:
        meta = json.loads((root / item['metadata']).read_text())
        original_path = reserved / 'metadata' / (meta['reserved_state']+'.json')
        original = json.loads(original_path.read_text())
        assert sha(original_path) == meta['reserved_metadata_sha256']
        assert meta['id'] == item['id'] and meta['source'] in reserves
        assert meta['source'] == original['source'] and meta['poses'] == original['poses']
        assert meta['initial_yaw'] == meta['poses'][0][0] and meta['current_pose'] == meta['poses'][-1]
        assert meta['mask_size'] == list(SIZE) and meta['hfov'] == HFOV and meta['vfov'] == VFOV
        state = (meta['source']['id'], tuple(map(tuple, meta['poses'])))
        assert state not in states
        states.add(state)
        def image(rel, size):
            path = (root / rel).resolve()
            assert path.is_relative_to(root)
            with Image.open(path) as im:
                assert im.size == size
                return np.array(im)
        histories = {}
        for size in (SIZE, (1920, 960)):
            hist = np.zeros(size[::-1], bool)
            for pose in meta['poses']:
                assert -180 <= pose[0] < 180 and -90 <= pose[1] <= 90
                hist |= view_mask(*pose, meta['initial_yaw'], *size)
            histories[size] = hist
        assert np.array_equal(image(meta['history_mask'], SIZE) > 0, histories[SIZE])
        assert sha(root / meta['history_mask']) == sha(reserved / original['history_mask'])
        assert sha(root / meta['egosphere']) == sha(reserved / original['history_egosphere'])
        candidates = meta['candidates']
        assert len(candidates) == len({tuple(c['action']) for c in candidates}) == 4
        high_scores = []
        for k,c in enumerate(candidates):
            assert c['option'] == k+1 and all(isinstance(a, int) and a % 5 == 0 for a in c['action'])
            assert pose_after(meta['current_pose'], c['action']) == c['pose']
            future = view_mask(*c['pose'], meta['initial_yaw'], *SIZE)
            assert np.array_equal(image(c['mask'], SIZE) > 0, future)
            for key,value in gain(histories[SIZE], future).items():
                assert abs(value-c[key]) < 1e-12
            high_scores.append(gain(histories[(1920, 960)], view_mask(*c['pose'], meta['initial_yaw'], 1920, 960))['new_fraction'])
            errors.append(abs(high_scores[-1]-c['new_fraction']))
            directions[tuple(int(np.sign(a)) for a in c['action'])] += 1
        scores = [c['new_fraction'] for c in candidates]
        ranked, high = sorted(scores), sorted(high_scores)
        gap, pair_gap = ranked[-1]-ranked[-2], min(np.diff(ranked))
        assert gap >= WINNER_GAP and pair_gap >= MIN_GAP
        assert abs(gap-meta['winner_gap']) < 1e-12 and abs(pair_gap-meta['minimum_pairwise_gap']) < 1e-12
        assert str(np.argmax(scores)+1) == meta['answer'] == str(np.argmax(high_scores)+1)
        assert high[-1]-high[-2] >= .13 and min(np.diff(high)) >= .08
        gaps.append(gap); pair_gaps.append(pair_gap)
        high_gaps.append(high[-1]-high[-2]); high_pair_gaps.append(min(np.diff(high)))
        base = image(meta['egosphere'], (1920, 960))
        assert np.array_equal(image(meta['candidate_fov'], (1920, 960)), candidate_overlay(base, candidates, meta['initial_yaw']))
        for variant in VARIANTS:
            row = rows[variant][item['row']]
            assert row == {'images': [meta['egosphere'] if variant == 'plain' else meta['candidate_fov']],
                           'conversations': [{'from': 'human', 'value': question(meta, variant)},
                                             {'from': 'gpt', 'value': meta['answer']}]}
        winners[meta['answer']] += 1
        lengths[len(meta['poses'])] += 1
    assert sorted(winners.values()) == [12, 12, 13, 13]
    report = {'result': 'passed', 'states': 50, 'records': 100, 'variant_counts': {v: len(rows[v]) for v in VARIANTS},
              'winner_positions': dict(winners), 'history_observations': dict(lengths),
              'minimum_winner_gap': min(gaps), 'minimum_pairwise_gap': min(pair_gaps),
              'high_resolution_minimum_winner_gap': min(high_gaps), 'high_resolution_minimum_pairwise_gap': min(high_pair_gaps),
              'maximum_resolution_gain_difference': max(errors),
              'action_direction_signs': {str(k): v for k,v in directions.items()},
              'training_inventory_overlap': overlaps, 'training_or_model_evaluation_run': False,
              'checks': ['50 existing reserved sources and exact history reuse', '100 paired single-image records',
                         '5-degree legal distinct relative actions', 'all spherical masks and gains',
                         'all pairwise score margins and balanced option labels', '1920x960 independent mask recomputation and winner stability',
                         'deterministic candidate outlines without gains or winner marks'],
              'limitations': ['Rasterized view boundaries; solid-angle weighting is exact per ERP cell.',
                              'Existing reservation reused; related scenes and unknown model pretraining are not verified.']}
    write_json(root / 'validation.json', report)
    print(json.dumps(report, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=OUTPUT)
    validate(p.parse_args().dataset.resolve())

if __name__ == '__main__':
    main()
