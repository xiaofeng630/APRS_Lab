"""Build action-conditioned spatial smoke data from official APRS train panoramas."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

from camera.hikvision import Observation, pan_delta
from data_builder.spatial_smoke import DEFAULT_SOURCE, sources, write_image, write_json
from data_builder.spatial_smoke_geometry import gain, pixel_areas, view_mask
from memory.egosphere import EgoSphere
from memory.projection import erp_to_perspective
from tools.aprs_annotator.geometry import HFOV, VFOV, RGB_SIZE

OUTPUT = Path('datasets/APRS_ActionSpatial_Smoke_v1')
SIZE = (480, 240)  # Complete geometric masks; boundary discretization is documented.
TASKS = ('future_view_localization', 'observation_gain_prediction', 'candidate_action_comparison')


def pose_after(pose, action):
    dy, dp = action
    if dy % 5 or dp % 5 or not -50 <= dy <= 50 or not -30 <= dp <= 30 or not (dy or dp):
        raise ValueError('Invalid action')
    pitch = pose[1] + dp
    if not -90 <= pitch <= 90:
        raise ValueError('Pitch outside camera limits')
    return [pan_delta(pose[0] + dy, 0), pitch]


def trajectory(rng, i):
    poses = [[165 if i % 5 == 0 else rng.randrange(-180, 180, 5), rng.choice([-60, -40, -20, 0, 20, 40, 60])]]
    patterns = [[(20, 0)], [(20, 0), (-15, 0)], [(20, 0), (-20, 0)],
                [(0, 20), (0, -20)], [(25, 10), (-10, 15), (-20, -10)]]
    actions = []
    for j in range(i % 10):
        dy, dp = patterns[i % len(patterns)][j % len(patterns[i % len(patterns)])]
        if not -90 <= poses[-1][1] + dp <= 90:
            dp = -dp
        action = [dy, dp]
        poses.append(pose_after(poses[-1], action))
        actions.append(action)
    return poses, actions


def center(pose, initial):
    x = ((pan_delta(pose[0], initial) + 180) % 360) / 360
    y = (90 - pose[1]) / 180
    return [round(x * 1000, 3), round(y * 1000, 3)], [x * 1920, y * 960]


def build(out, source):
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Output must be empty: {out}')
    out.mkdir(parents=True, exist_ok=True)
    for d in ('metadata', 'masks', 'images/current', 'images/egosphere'):
        (out / d).mkdir(parents=True, exist_ok=True)
    srcs = sources(source, 'train', 30, 42)
    rng = random.Random(42)
    rows = {t: [] for t in TASKS}
    items = []
    for i, src in enumerate(srcs):
        poses, actions = trajectory(rng, i)
        with Image.open(src['path']) as im:
            pano = np.asarray(im.convert('RGB'))
        ego = EgoSphere(1920, 960, center_on_initial_pan=True)
        hist = np.zeros(SIZE[::-1], bool)
        for j, pose in enumerate(poses):
            rgb, _, _ = erp_to_perspective(pano, *pose, *RGB_SIZE, HFOV, VFOV)
            ego.update(Observation(rgb, *pose, 1.0, HFOV, VFOV, *RGB_SIZE, '', j))
            hist |= view_mask(*pose, poses[0][0], *SIZE)
        ep = write_image(out, f'images/egosphere/{i:03}.png', ego.render_numbered())
        cp = write_image(out, f'images/current/{i:03}.jpg', rgb)
        hp = write_image(out, f'masks/{i:03}-history.png', hist.astype(np.uint8) * 255)
        pool = [(dy, dp) for dy in range(-50, 51, 5) for dp in range(-30, 31, 5)
                if (dy or dp) and -90 <= poses[-1][1] + dp <= 90]
        rng.shuffle(pool)
        # Sample diverse gains, then enforce a unique, separated winner.
        cand = []
        for a in pool[:48]:
            p = pose_after(poses[-1], a)
            m = view_mask(*p, poses[0][0], *SIZE)
            cand.append({'action': list(a), 'pose': p, 'gain': gain(hist, m)['new_fraction']})
        cand.sort(key=lambda c: c['gain'])
        if cand[-1]['gain'] - cand[-2]['gain'] >= .10:
            chosen = [cand[-1], *rng.sample(cand[:-1], 3)]
        else:
            eligible = [c for c in cand[:-1] if cand[-1]['gain'] - c['gain'] >= .10]
            if len(eligible) < 3:
                raise ValueError(f'No separated candidates for state {i}')
            chosen = [cand[-1], *rng.sample(eligible, 3)]
        rng.shuffle(chosen)
        # Rotate winner uniformly while keeping the other positions shuffled.
        winner = max(chosen, key=lambda c: c['gain'])
        chosen.remove(winner)
        chosen.insert(i % 4, winner)
        for k, c in enumerate(chosen):
            m = view_mask(*c['pose'], poses[0][0], *SIZE)
            c['mask'] = write_image(out, f'masks/{i:03}-future-{k+1}.png', m.astype(np.uint8) * 255)
            c['normalized_center'], c['erp_pixel_center'] = center(c['pose'], poses[0][0])
        common = {'source': src, 'index': i, 'poses': poses, 'actions': actions, 'current_pose': poses[-1],
                  'initial_yaw': poses[0][0], 'hfov': HFOV, 'vfov': VFOV, 'mask_size': list(SIZE),
                  'history_mask': hp, 'egosphere': ep, 'current_rgb': cp,
                  'history_area_sr': float((hist * pixel_areas(*SIZE)).sum())}
        # Cycle single-action positions to distribute action direction and magnitude.
        one = chosen[(i * 3) % 4]
        prefix = ('Current view: <image>\nHistorical EgoSphere: <image>\n'
                  f'Current yaw {poses[-1][0]}°, pitch {poses[-1][1]}°; initial yaw {poses[0][0]}°. '
                  'The red cross marks the current view center. EgoSphere is equirectangular, centered on initial yaw; '
                  'yaw increases right and wraps, pitch increases up. FOV is 52.76° × 31.18°. ')
        for task in TASKS:
            candidates = chosen if task == TASKS[2] else [one]
            action_text = json.dumps([c['action'] for c in candidates], separators=(',', ':'))
            if task == TASKS[0]:
                question = prefix + f'Apply relative [yaw,pitch] action {action_text[1:-1]} degrees. Give future center [x,y] in 0–1000 ERP coordinates (x right, y down).'
                answer = json.dumps(one['normalized_center'], separators=(',', ':'))
            elif task == TASKS[1]:
                question = prefix + f'Apply relative [yaw,pitch] action {action_text[1:-1]} degrees. Estimate the fraction of the next view that is newly observed, from 0 to 1.'
                answer = f"{one['gain']:.4f}"
            else:
                question = prefix + f'Which numbered relative [yaw,pitch] action yields the largest newly observed fraction? Candidates 1–4: {action_text}. Output the number.'
                answer = str(chosen.index(winner) + 1)
            row = {'images': [cp, ep], 'conversations': [{'from': 'human', 'value': question}, {'from': 'gpt', 'value': answer}]}
            sid = f'{task}-{i:03}'
            meta = {**common, 'task': task, 'candidates': candidates, 'answer': answer}
            write_json(out / f'metadata/{sid}.json', meta)
            items.append({'id': sid, 'task': task, 'row': len(rows[task]), 'metadata': f'metadata/{sid}.json'})
            rows[task].append(row)
        print(f'Built {i+1}/30', flush=True)
    for task in (*TASKS, 'all'):
        data = sum(rows.values(), []) if task == 'all' else rows[task]
        (out / f'{task}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in data))
    write_json(out / 'dataset_info.json', {t: {'file_name': t+'.jsonl', 'formatting': 'sharegpt', 'columns': {'messages': 'conversations', 'images': 'images'}} for t in (*TASKS, 'all')})
    write_json(out / 'manifest.json', {'seed': 42, 'sources': srcs, 'samples': items})
    (out / 'README.md').write_text('APRS Action Spatial Smoke v1\n\nOfficial train only; 30 distinct panoramas, 30 shared states, 90 task records. Full ERP stays offline. The 480×240 binary masks represent complete fields of view; spherical pixel areas weight gains and boundary discretization remains. Pixel coordinates use continuous ERP edges: x=((yaw-initial_yaw+180) mod 360)/360×1920, y=(90-pitch)/180×960; normalized coordinates scale these by 1000/width and 1000/height. x wraps at 1000; y endpoints are 0 and 1000. Positive yaw is right, positive pitch is up. Poses include 1–10 observations, starting with an initial observation; consecutive observations are connected by real moves. Source metadata has no verified cross-panorama scene groups.\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    a = p.parse_args()
    build(a.output.resolve(), a.source.resolve())

if __name__ == '__main__':
    main()
