"""Build direction-balanced, history-controlled action reasoning data; no inference."""
import argparse
from collections import Counter, defaultdict
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

from camera.hikvision import Observation, pan_delta
from data_builder.action_reasoning_smoke import OUTPUT as V1, VARIANTS, candidate_overlay, question
from data_builder.action_spatial_smoke import pose_after
from data_builder.spatial_smoke import sha, write_image, write_json
from data_builder.spatial_smoke_geometry import gain, view_mask
from data_builder.spherical_bench import ROOT as RESERVED, SIZE, jsonl
from memory.egosphere import EgoSphere
from memory.projection import erp_to_perspective
from tools.aprs_annotator.geometry import HFOV, VFOV, RGB_SIZE

OUTPUT = Path('datasets/APRS_Action_Reasoning_Smoke_v2')
TASKS = ('direction_selection', 'history_control')
DIRECTIONS = ('right', 'left', 'up', 'down')
MIN_GAP = .15
HIGH_GAP = .13


def file_hashes(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob('*')) if p.is_file()}


def direction(action):
    dy, dp = action
    if dy and not dp:
        return 'right' if dy > 0 else 'left'
    if dp and not dy:
        return 'up' if dp > 0 else 'down'
    raise ValueError('Expected nonzero cardinal action')


def history_mask(poses, size=SIZE):
    mask = np.zeros(size[::-1], bool)
    for pose in poses:
        mask |= view_mask(*pose, poses[0][0], *size)
    return mask


def make_context(rng):
    """All four histories share their complete text; each direction wins once."""
    for _ in range(200):
        magnitude = rng.choice((25, 30))
        current = [rng.randrange(-180, 180, 5), rng.choice((-45, -30, -15, 0, 15, 30, 45))]
        offset = rng.choice([(p,t) for p in (-10,-5,0,5,10) for t in (-5,0,5) if p or t])
        initial = [pan_delta(current[0]+offset[0], 0), current[1]+offset[1]]
        actions = [[magnitude,0], [-magnitude,0], [0,magnitude], [0,-magnitude]]
        rng.shuffle(actions)
        candidates = [{'option': k+1, 'action': a, 'pose': pose_after(current,a)} for k,a in enumerate(actions)]
        histories = {}
        for winner in DIRECTIONS:
            distractors = [c for c in candidates if direction(c['action']) != winner]
            rng.shuffle(distractors)
            poses = [initial, current]
            for c in distractors:
                dy, dp = c['action']
                visit = pose_after(current, [dy+rng.choice((-5,0,5)),
                                            max(-30,min(30,dp+rng.choice((-5,0,5))))])
                poses.extend([visit, current])
            mask = history_mask(poses)
            scored = [{**c, **gain(mask,view_mask(*c['pose'],initial[0],*SIZE))} for c in candidates]
            ordered = sorted(scored,key=lambda c:c['new_fraction'],reverse=True)
            if direction(ordered[0]['action']) != winner or ordered[0]['new_fraction']-ordered[1]['new_fraction'] < MIN_GAP:
                break
            histories[winner] = {'poses': poses, 'candidates': scored, 'answer': str(ordered[0]['option'])}
        if len(histories) == 4:
            return histories
    raise ValueError('Could not find four separated history-controlled winners')


def render_history(pano, poses, cache=None):
    """Render with an optional perspective cache scoped to one panorama."""
    ego = EgoSphere(1920,960,center_on_initial_pan=True)
    cache = {} if cache is None else cache
    for j,pose in enumerate(poses):
        key = tuple(pose)
        if key not in cache:
            cache[key] = erp_to_perspective(pano,*pose,*RGB_SIZE,HFOV,VFOV)[0]
        ego.update(Observation(cache[key],*pose,1.0,HFOV,VFOV,*RGB_SIZE,'',j))
    # No trajectory labels, sample identifiers or winner cues are drawn.
    return ego._grid_image(), ego.mask


def audit_shortcuts(metas):
    """Audit policies that see only the question/actions/pose, never history pixels."""
    output = {}
    for task, states in [('all',metas), *[(t,[m for m in metas if m['task']==t]) for t in TASKS]]:
        def accuracy(policy):
            return sum(policy(m) == int(m['answer']) for m in states)/len(states)
        policies = {f'constant_option_{k}': accuracy(lambda m,k=k:k) for k in range(1,5)}
        for d in DIRECTIONS:
            policies['fixed_direction_'+d] = accuracy(lambda m,d=d: next(c['option'] for c in m['candidates'] if direction(c['action'])==d))
        for name, key in (
            ('largest_rotation', lambda c:sum(v*v for v in c['action'])),
            ('largest_abs_pan', lambda c:abs(c['action'][0])),
            ('largest_abs_tilt', lambda c:abs(c['action'][1])),
            ('positive_pan', lambda c:c['action'][0]),
            ('positive_tilt', lambda c:c['action'][1]),
            ('smallest_abs_target_tilt', lambda c:-abs(c['pose'][1])),
        ):
            policies[name] = accuracy(lambda m,key=key:max(m['candidates'],key=key)['option'])
        def closest_initial(m):
            return min(m['candidates'],key=lambda c:abs(pan_delta(c['pose'][0],m['initial_yaw'])))['option']
        policies['closest_initial_pan'] = accuracy(closest_initial)
        text_groups = defaultdict(Counter)
        for m in states:
            text_groups[question(m,'plain')][m['answer']] += 1
        # Stronger than the listed heuristics: even a label-aware lookup keyed by
        # the entire exact question cannot exceed this bound on these records.
        oracle = sum(max(counts.values()) for counts in text_groups.values())/len(states)
        selected_gain = np.mean([max(m['candidates'],key=lambda c:sum(v*v for v in c['action']))['new_fraction'] for m in states])
        output[task] = {'states':len(states), 'correct_options':dict(Counter(m['answer'] for m in states)),
                        'winning_directions':dict(Counter(direction(m['candidates'][int(m['answer'])-1]['action']) for m in states)),
                        'text_only_policies_accuracy':policies, 'uniform_random_expected_accuracy':.25,
                        'exact_question_groups':len(text_groups), 'exact_question_oracle_accuracy_upper_bound':oracle,
                        'maximum_simple_policy_accuracy':max(policies.values()),
                        'largest_rotation_mean_selected_gain':float(selected_gain),
                        'limitation':'Bounds use question text only. Unique file paths/IDs and metadata are not model text. They do not establish generalization to new scenes.'}
    if any(r['maximum_simple_policy_accuracy'] > .28 or r['exact_question_oracle_accuracy_upper_bound'] > .28 for r in output.values()):
        raise ValueError('Text-only shortcut audit failed')
    return output


def build(out, reserved, v1):
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Output must be empty: {out}')
    before = file_hashes(v1)
    if not before:
        raise ValueError('Existing v1 must be available for preservation checks')
    reservation = reserved/'panorama_reservation.json'
    reserves = json.loads(reservation.read_text())['panoramas']
    if len(reserves) != 50 or len({s['sha256'] for s in reserves}) != 50:
        raise ValueError('Expected 50 existing reserved panoramas')
    for s in reserves:
        if sha(Path(s['path'])) != s['sha256']:
            raise ValueError('Reserved panorama changed')
    rng = random.Random(20261216)
    jobs, pairs = [], []
    def add(source, history, task, context_id, pair_id=None):
        sid = 'state-'+f'{rng.getrandbits(64):016x}'
        jobs.append(dict(history, id=sid, source=source, task=task, context_id=context_id, pair_id=pair_id,
                         initial_yaw=history['poses'][0][0], current_pose=history['poses'][-1]))
        return sid
    # Twelve blocks contain all four labels; the final block contains two.
    # Matching text with different source panoramas blocks text-only geometry rules.
    direction_sources = rng.sample(reserves,len(reserves))
    for block in range(13):
        histories = make_context(rng)
        chosen = list(DIRECTIONS) if block < 12 else [d for d in DIRECTIONS if int(histories[d]['answer']) in (3,4)]
        rng.shuffle(chosen)
        for d in chosen:
            add(direction_sources.pop(), histories[d], TASKS[0], f'direction-context-{block:03}')
    # Each context contains two pairs, four different labels. Every pair has one
    # panorama and the same text, with only its historical trajectory changed.
    pair_sources = rng.sample(reserves,len(reserves))
    for block in range(25):
        histories = make_context(rng)
        ds = rng.sample(list(DIRECTIONS),4)
        for j in range(2):
            pid = 'pair-'+f'{rng.getrandbits(64):016x}'
            source = pair_sources.pop()
            ids = [add(source,histories[d],TASKS[1],f'history-context-{block:03}',pid) for d in ds[j*2:j*2+2]]
            pairs.append({'id':pid,'states':ids})
    if len(jobs) != 150 or len(pairs) != 50:
        raise ValueError('Wrong job counts')
    audit_shortcuts(jobs)
    out.mkdir(parents=True,exist_ok=True)
    (out/'metadata').mkdir()
    rows = {v:[] for v in VARIANTS}
    items, metas = [], []
    mates = {a:b for p in pairs for a,b in (p['states'],list(reversed(p['states'])))}
    # Render one panorama at a time; randomize final row order independently.
    job_by_source = defaultdict(list)
    for job in jobs:
        job_by_source[job['source']['id']].append(job)
    for source_index,source in enumerate(reserves):
        with Image.open(source['path']) as im:
            pano = np.asarray(im.convert('RGB'))
        for job in job_by_source[source['id']]:
            sid = job['id']
            poses = job['poses']
            clean, full_mask = render_history(pano,poses)
            if not np.array_equal(full_mask,history_mask(poses,(1920,960))):
                raise ValueError('EgoSphere mask differs from geometric history')
            history = history_mask(poses)
            candidates = []
            high_scores = []
            for c in job['candidates']:
                mask = view_mask(*c['pose'],poses[0][0],*SIZE)
                path = write_image(out,f'masks/{sid}-candidate-{c["option"]}.png',mask.astype(np.uint8)*255)
                candidates.append({**c,'mask':path})
                high_scores.append(gain(full_mask,view_mask(*c['pose'],poses[0][0],1920,960))['new_fraction'])
            high_order = sorted(high_scores,reverse=True)
            if str(np.argmax(high_scores)+1) != job['answer'] or high_order[0]-high_order[1] < HIGH_GAP:
                raise ValueError('High-resolution winner or margin failed')
            bg = write_image(out,f'images/{sid}-plain.png',clean)
            op = write_image(out,f'images/{sid}-candidate_fov.png',candidate_overlay(clean,candidates,poses[0][0]))
            hp = write_image(out,f'masks/{sid}-history.png',history.astype(np.uint8)*255)
            scores = sorted((c['new_fraction'] for c in candidates),reverse=True)
            meta = {**job,'dataset_version':2,'initial_yaw':poses[0][0],'current_pose':poses[-1],
                    'actions':[list((pan_delta(b[0],a[0]),b[1]-a[1])) for a,b in zip(poses,poses[1:])],
                    'hfov':HFOV,'vfov':VFOV,'mask_size':list(SIZE),'egosphere':bg,'candidate_fov':op,'history_mask':hp,
                    'candidates':candidates,'mate_id':mates.get(sid),'winner_gap':scores[0]-scores[1],
                    'minimum_pairwise_gap':min(np.diff(sorted(scores))),
                    'high_resolution_gains':high_scores,'high_resolution_winner_gap':high_order[0]-high_order[1]}
            meta['questions'] = {v:question(meta,v) for v in VARIANTS}
            write_json(out/f'metadata/{sid}.json',meta)
            metas.append(meta)
        print(f'Rendered source {source_index+1}/50',flush=True)
    rng.shuffle(metas)
    for i,meta in enumerate(metas):
        for v in VARIANTS:
            rows[v].append({'images':[meta['egosphere'] if v=='plain' else meta['candidate_fov']],
                            'conversations':[{'from':'human','value':meta['questions'][v]}, {'from':'gpt','value':meta['answer']}]})
        items.append({'id':meta['id'],'task':meta['task'],'pair_id':meta['pair_id'],'row':i,'metadata':f'metadata/{meta["id"]}.json'})
    for v in VARIANTS:
        jsonl(out/f'{v}.jsonl',rows[v])
        for task in TASKS:
            jsonl(out/f'{task}_{v}.jsonl',[rows[v][i] for i,m in enumerate(metas) if m['task']==task])
    jsonl(out/'all.jsonl',sum(rows.values(),[]))
    names = (*VARIANTS,'all',*[f'{t}_{v}' for t in TASKS for v in VARIANTS])
    write_json(out/'dataset_info.json',{v:{'file_name':v+'.jsonl','formatting':'sharegpt','columns':{'messages':'conversations','images':'images'}} for v in names})
    write_json(out/'pairs.json',pairs)
    write_json(out/'panorama_reservation.json',json.loads(reservation.read_text()))
    write_json(out/'shortcut_audit.json',audit_shortcuts(metas))
    if before != file_hashes(v1):
        raise ValueError('v1 changed during construction')
    write_json(out/'manifest.json',{'name':OUTPUT.name,'seed':20261216,'sources':reserves,'samples':items,
               'reserved_dataset':str(reserved),'reservation_sha256':sha(reservation),'v1_dataset':str(v1),'v1_files':before,
               'minimum_winner_gap':MIN_GAP,'high_resolution_minimum_winner_gap':HIGH_GAP,
               'counts':{'direction_states':50,'history_pairs':50,'history_states':100,'records':300}})
    (out/'README.md').write_text('APRS Action Reasoning Smoke v2\n\n50 direction states (100 records), 50 counterfactual history pairs '
        '(100 states / 200 records); 300 records total. The same 50 reserved source panoramas are reused. '
        'Every state has four cardinal actions with equal PT Euclidean magnitude, 25 or 30 degrees, on 5-degree steps. '
        'All histories are executable sequences of 8 observations ending at the supplied current pose. '
        'Only observations at listed poses are accumulated; no frames are captured during travel. '
        'Images use the existing clean EgoSphere grid without trajectory numbers. '
        'Each counterfactual pair shares the original panorama, initial pose, current pose, ordered candidates, '
        'and byte-identical question text per image variant. Its two histories have different unique winners. '
        'Histories visit distractor neighborhoods with 5-degree jitter and return to current pose. '
        'Distractors may tie; winner/runner-up gap is >=.15 at 480x240 and >=.13 at 1920x960. '
        'Metadata/masks/gains/IDs/pair information are offline only, not prompt content. '
        'Rows in plain.jsonl and candidate_fov.jsonl correspond via manifest row; task-specific subsets also provided. '
        'Never split paired histories, text contexts or panorama sources between train/test. '
        'The shortcut audit reports deterministic policies and a full-question-only oracle upper bound; '
        'it does not prove real-world generalization or pretraining isolation. '
        'v1 is preserved by a complete before/after SHA-256 snapshot. No training or model evaluation.\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUTPUT)
    p.add_argument('--reserved',type=Path,default=RESERVED)
    p.add_argument('--v1',type=Path,default=V1)
    a = p.parse_args()
    build(a.output.resolve(),a.reserved.resolve(),a.v1.resolve())

if __name__ == '__main__':
    main()
