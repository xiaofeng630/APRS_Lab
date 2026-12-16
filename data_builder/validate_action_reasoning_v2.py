"""Independently verify v2 geometry, controlled pairs, balancing and shortcuts."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from PIL import Image

from data_builder.action_reasoning_smoke import VARIANTS, candidate_overlay, question
from data_builder.action_reasoning_v2 import (OUTPUT, TASKS, DIRECTIONS, MIN_GAP, HIGH_GAP,
    audit_shortcuts, direction, file_hashes, render_history)
from data_builder.action_spatial_smoke import pose_after
from data_builder.spatial_smoke import sha, write_json
from data_builder.spatial_smoke_geometry import gain, view_mask
from data_builder.spherical_bench import SIZE, training_inventory
from tools.aprs_annotator.geometry import HFOV, VFOV


def check_pair(a, b):
    for key in ('source','initial_yaw','current_pose','hfov','vfov','questions'):
        assert a[key] == b[key], f'Pair changed {key}'
    assert a['poses'][0] == b['poses'][0]
    assert a['poses'] != b['poses'] and a['answer'] != b['answer']
    assert a['mate_id'] == b['id'] and b['mate_id'] == a['id']
    assert a['pair_id'] == b['pair_id'] and a['context_id'] == b['context_id']
    assert [{k:c[k] for k in ('option','action','pose')} for c in a['candidates']] == [
        {k:c[k] for k in ('option','action','pose')} for c in b['candidates']]


def validate(root):
    manifest = json.loads((root/'manifest.json').read_text())
    assert file_hashes(Path(manifest['v1_dataset'])) == manifest['v1_files'], 'v1 changed'
    reserved = Path(manifest['reserved_dataset'])
    assert sha(reserved/'panorama_reservation.json') == manifest['reservation_sha256']
    reserves = json.loads((root/'panorama_reservation.json').read_text())['panoramas']
    assert reserves == manifest['sources'] == json.loads((reserved/'panorama_reservation.json').read_text())['panoramas']
    assert len(reserves) == len({s['sha256'] for s in reserves}) == 50
    for source in reserves:
        assert sha(Path(source['path'])) == source['sha256']
    inventory = training_inventory()
    overlaps = {name:len(names & {s['id'] for s in reserves}) for name,names in inventory.items()}
    assert not any(overlaps.values()), overlaps
    rows = {v:[json.loads(line) for line in (root/f'{v}.jsonl').read_text().splitlines()] for v in VARIANTS}
    assert all(len(table)==150 for table in rows.values())
    assert [json.loads(line) for line in (root/'all.jsonl').read_text().splitlines()] == sum(rows.values(),[])
    items = manifest['samples']
    assert len(items) == len({s['id'] for s in items}) == 150
    assert sorted(s['row'] for s in items) == list(range(150))
    assert Counter(s['task'] for s in items) == {TASKS[0]:50,TASKS[1]:100}
    metas = {item['id']:json.loads((root/item['metadata']).read_text()) for item in items}
    assert len({(m['source']['id'],tuple(map(tuple,m['poses']))) for m in metas.values()}) == 150
    high_gaps, gaps, errors, amplitudes, latitudes = [], [], [], Counter(), Counter()
    render_checks = set()
    # Select both halves of three controlled pairs plus two direction states.
    pairs = json.loads((root/'pairs.json').read_text())
    assert len(pairs) == len({p['id'] for p in pairs}) == 50
    for pair in pairs[:3]:
        render_checks.update(pair['states'])
    render_checks.update([s['id'] for s in items if s['task']==TASKS[0]][:2])
    for number,item in enumerate(items):
        m = metas[item['id']]
        assert m['id'] == item['id'] and m['task'] == item['task'] and m['pair_id'] == item['pair_id']
        assert m['source'] in reserves and m['dataset_version'] == 2
        assert m['mask_size'] == list(SIZE) and m['hfov'] == HFOV and m['vfov'] == VFOV
        assert len(m['poses']) == 8 and len(m['actions']) == 7
        assert m['current_pose'] == m['poses'][-1] and m['initial_yaw'] == m['poses'][0][0]
        for i,pose in enumerate(m['poses']):
            assert -180 <= pose[0] < 180 and -90 <= pose[1] <= 90
            if i:
                assert pose_after(m['poses'][i-1],m['actions'][i-1]) == pose
        cs = m['candidates']
        assert len(cs) == len({tuple(c['action']) for c in cs}) == 4
        assert {direction(c['action']) for c in cs} == set(DIRECTIONS)
        norms = {sum(a*a for a in c['action']) for c in cs}
        assert len(norms) == 1 and next(iter(norms)) in (25**2,30**2)
        amplitudes[str(int(next(iter(norms))**.5))] += 1
        def image(rel,size):
            path = (root/rel).resolve()
            assert path.is_relative_to(root)
            with Image.open(path) as im:
                assert im.size == size
                return np.array(im)
        histories = {}
        for size in (SIZE,(1920,960)):
            history = np.zeros(size[::-1],bool)
            for pose in m['poses']:
                history |= view_mask(*pose,m['initial_yaw'],*size)
            histories[size] = history
        assert np.array_equal(image(m['history_mask'],SIZE)>0,histories[SIZE])
        high = []
        for k,c in enumerate(cs):
            assert c['option'] == k+1
            assert all(type(a) is int and a%5==0 for a in c['action'])
            assert pose_after(m['current_pose'],c['action']) == c['pose']
            mask = view_mask(*c['pose'],m['initial_yaw'],*SIZE)
            assert np.array_equal(image(c['mask'],SIZE)>0,mask)
            for key,value in gain(histories[SIZE],mask).items():
                assert abs(c[key]-value) < 1e-12
            high.append(gain(histories[(1920,960)],view_mask(*c['pose'],m['initial_yaw'],1920,960))['new_fraction'])
            errors.append(abs(high[-1]-c['new_fraction']))
        scores = [c['new_fraction'] for c in cs]
        ranked, ranked_high = sorted(scores),sorted(high)
        gap,high_gap = ranked[-1]-ranked[-2],ranked_high[-1]-ranked_high[-2]
        assert gap >= MIN_GAP and high_gap >= HIGH_GAP
        assert str(np.argmax(scores)+1) == m['answer'] == str(np.argmax(high)+1)
        assert np.allclose(high,m['high_resolution_gains'],rtol=0,atol=1e-12)
        assert abs(gap-m['winner_gap']) < 1e-12 and abs(high_gap-m['high_resolution_winner_gap']) < 1e-12
        assert abs(min(np.diff(ranked))-m['minimum_pairwise_gap']) < 1e-12
        gaps.append(gap);high_gaps.append(high_gap)
        base = image(m['egosphere'],(1920,960))
        assert np.array_equal(image(m['candidate_fov'],(1920,960)),candidate_overlay(base,cs,m['initial_yaw']))
        for variant in VARIANTS:
            row = rows[variant][item['row']]
            assert row == {'images':[m['egosphere'] if variant=='plain' else m['candidate_fov']],
                           'conversations':[{'from':'human','value':question(m,variant)}, {'from':'gpt','value':m['answer']}]}
            assert m['questions'][variant] == question(m,variant)
        if m['id'] in render_checks:
            with Image.open(m['source']['path']) as im:
                pano = np.asarray(im.convert('RGB'))
            rebuilt,mask = render_history(pano,m['poses'])
            assert np.array_equal(base,rebuilt) and np.array_equal(histories[(1920,960)],mask)
        latitudes[str(m['current_pose'][1])] += 1
        if (number+1)%25==0:
            print(f'Validated states {number+1}/150',flush=True)
    paired_ids = []
    for pair in pairs:
        a,b = [metas[s] for s in pair['states']]
        check_pair(a,b)
        assert pair['id'] == a['pair_id'] and a['task'] == b['task'] == TASKS[1]
        assert sha(root/a['history_mask']) != sha(root/b['history_mask'])
        assert sha(root/a['egosphere']) != sha(root/b['egosphere'])
        paired_ids.extend(pair['states'])
    assert len(set(paired_ids)) == 100
    assert set(paired_ids) == {m['id'] for m in metas.values() if m['task']==TASKS[1]}
    for m in metas.values():
        if m['task']==TASKS[0]:
            assert m['pair_id'] is None and m['mate_id'] is None
    for task in TASKS:
        subset = [m for m in metas.values() if m['task']==task]
        for counts in (Counter(m['answer'] for m in subset), Counter(direction(m['candidates'][int(m['answer'])-1]['action']) for m in subset)):
            assert len(counts)==4 and max(counts.values())-min(counts.values())<=1
        for variant in VARIANTS:
            expected = [rows[variant][s['row']] for s in items if s['task']==task]
            assert [json.loads(line) for line in (root/f'{task}_{variant}.jsonl').read_text().splitlines()] == expected
    audit = audit_shortcuts(list(metas.values()))
    assert audit == json.loads((root/'shortcut_audit.json').read_text())
    assert file_hashes(Path(manifest['v1_dataset'])) == manifest['v1_files']
    report = {'result':'passed','states':150,'records':300,'direction_states':50,'history_pairs':50,
              'counts_by_task':{TASKS[0]:100,TASKS[1]:200},'minimum_winner_gap':min(gaps),
              'high_resolution_minimum_winner_gap':min(high_gaps),'maximum_resolution_gain_difference':max(errors),
              'v1_unchanged':True,'v1_files_checked':len(manifest['v1_files']), 'source_count':len(reserves),
              'training_inventory_overlap':overlaps,'rgb_histories_rebuilt':len(render_checks),
              'action_magnitude_degrees':dict(amplitudes),'current_pitch_degrees':dict(latitudes),
              'shortcut_audit':audit,'model_evaluation_or_training':False,
              'checks':['all 150 executable histories and spherical gains at both resolutions',
                        'all 50 pairs preserve panorama/frame/current pose/ordered candidates/text while labels flip',
                        'all 300 input rows and all candidate overlays', 'correct option and direction balance per task',
                        'full-question oracle and simple no-image heuristics', 'v1 file SHA-256 preservation'],
              'limitations':['Four cardinal directions only; roll is fixed and magnitude means PT command Euclidean norm, not spherical angular displacement.',
                             'At nonzero pitch equal pan and tilt commands can have different spherical displacement; text-only contexts balance all winners.',
                             'Rasterized boundaries; distractor scores may tie but the winner is separated.',
                             'Same retained panorama pool as v1; histories/contexts/panoramas must stay grouped for any future split.',
                             'No conclusion about new-scene generalization or unknown pretraining isolation.']}
    write_json(root/'validation.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='shortcut_audit'},indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=OUTPUT)
    validate(p.parse_args().dataset.resolve())

if __name__=='__main__':
    main()
