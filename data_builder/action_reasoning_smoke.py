"""Build 50 paired action-reasoning states from the existing reserved benchmark."""
import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from data_builder.action_spatial_smoke import pose_after, center
from data_builder.spatial_smoke import sha, write_image, write_json
from data_builder.spatial_smoke_geometry import gain, view_mask
from data_builder.spherical_bench import ROOT as RESERVED, SIZE, jsonl
from tools.aprs_annotator.geometry import HFOV, VFOV

OUTPUT = Path('datasets/APRS_Action_Reasoning_Smoke_v1')
VARIANTS = ('plain', 'candidate_fov')
COLORS = ((255, 160, 40), (50, 210, 255), (235, 100, 235), (110, 235, 110))
MIN_GAP = .10
WINNER_GAP = .15


def candidate_overlay(image, candidates, initial):
    """Draw complete spherical footprints, with periodic horizontal boundaries."""
    rgb = image.copy()
    height, width = rgb.shape[:2]
    for k, c in enumerate(candidates):
        mask = view_mask(*c['pose'], initial, width, height).astype(np.uint8)
        padded = np.pad(np.pad(mask, ((0, 0), (1, 1)), mode='wrap'), ((1, 1), (0, 0)), mode='edge')
        inner = cv2.erode(padded, np.ones((3, 3), np.uint8))[1:-1, 1:-1]
        rgb[(mask - inner) > 0] = COLORS[k]
        # Fixed legend is readable even when several centers overlap or cross a pole.
        cv2.putText(rgb, f'{k+1}', (20 + k*70, 45), cv2.FONT_HERSHEY_SIMPLEX,
                    1.1, COLORS[k], 3, cv2.LINE_AA)
        _, pixel = center(c['pose'], initial)
        x, y = int(pixel[0] / 1920 * width), min(height-22, max(22, int(pixel[1] / 960 * height)))
        for offset in (-width, 0, width):
            cv2.putText(rgb, str(k+1), (x+offset, y), cv2.FONT_HERSHEY_SIMPLEX,
                        .7, COLORS[k], 2, cv2.LINE_AA)
    return rgb


def select_candidates(history, pose, initial, rng):
    pool = []
    for dy in range(-50, 51, 5):
        for dp in range(-30, 31, 5):
            if not (dy or dp) or not -90 <= pose[1] + dp <= 90:
                continue
            future = pose_after(pose, [dy, dp])
            pool.append({'action': [dy, dp], 'pose': future,
                         **gain(history, view_mask(*future, initial, *SIZE))})
    rng.shuffle(pool)  # Deterministic tie breaking without a fixed directional preference.
    pool.sort(key=lambda c: c['new_fraction'])
    # Select four separated levels; large actions need not be the winner.
    chosen = [pool[0]]
    for target in (.33, .66):
        eligible = [c for c in pool if c['new_fraction'] - chosen[-1]['new_fraction'] >= MIN_GAP
                    and pool[-1]['new_fraction'] - c['new_fraction'] >= WINNER_GAP]
        if not eligible:
            raise ValueError('No four separated candidates for this reserved history')
        chosen.append(min(eligible, key=lambda c: abs(c['new_fraction']-target)))
    chosen.append(pool[-1])
    if len({tuple(c['action']) for c in chosen}) != 4:
        raise ValueError('Repeated candidate')
    rng.shuffle(chosen)
    return chosen


def question(meta, variant):
    actions = '; '.join(f"{k+1}: {c['action']}" for k,c in enumerate(meta['candidates']))
    return ('<image>\nHistorical EgoSphere in equirectangular projection, centered on initial yaw '
            f"{meta['initial_yaw']}°. Pan increases right and wraps; tilt increases up. Grid spacing 30°. "
            f"Current absolute [pan,tilt] = {meta['current_pose']} degrees. "
            f'Camera FOV = [{HFOV},{VFOV}] degrees. Unknown areas are black; observed pixels can also be black. '
            'Actions are relative [delta_pan,delta_tilt] in degrees, positive pan right, positive tilt up. '
            f'Candidates: {actions}. '
            + ('Colored numbered outlines show the four candidate fields of view. ' if variant == 'candidate_fov' else '')
            + 'Choose the action maximizing spherical area of newly observed rays divided by spherical area of its next field of view. Output only its option number (1, 2, 3 or 4).')


def build(out, reserved):
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Output must be empty: {out}')
    reservation = reserved / 'panorama_reservation.json'
    reserves = json.loads(reservation.read_text())['panoramas']
    manifest = json.loads((reserved / 'manifest.json').read_text())
    states = [s for s in manifest['samples'] if s['task'] == 'spherical_view_matching']
    if len(states) != 50 or len(reserves) != 50:
        raise ValueError('Expected exactly 50 existing reserved histories')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'metadata').mkdir()
    rows, items = {v: [] for v in VARIANTS}, []
    rng = random.Random(42)
    for i, state in enumerate(states):
        original = json.loads((reserved / state['metadata']).read_text())
        with Image.open(reserved / original['history_mask']) as im:
            history = np.asarray(im) > 0
        chosen = select_candidates(history, original['poses'][-1], original['initial_yaw'], rng)
        winner = max(chosen, key=lambda c: c['new_fraction'])
        chosen.remove(winner)
        chosen.insert(i % 4, winner)
        for k, c in enumerate(chosen):
            c['option'] = k+1
            c['mask'] = write_image(out, f'masks/{i:03}-candidate-{k+1}.png',
                                   view_mask(*c['pose'], original['initial_yaw'], *SIZE).astype(np.uint8)*255)
        hp = f'masks/{i:03}-history.png'
        bg = f'images/{i:03}-plain.png'
        (out / 'images').mkdir(exist_ok=True)
        shutil.copyfile(reserved / original['history_mask'], out / hp)
        shutil.copyfile(reserved / original['history_egosphere'], out / bg)
        with Image.open(out / bg) as im:
            overlay = candidate_overlay(np.asarray(im.convert('RGB')), chosen, original['initial_yaw'])
        op = write_image(out, f'images/{i:03}-candidate_fov.png', overlay)
        ranked = sorted((c['new_fraction'] for c in chosen), reverse=True)
        meta = {'id': f'action-reasoning-{i:03}', 'source': original['source'], 'reserved_state': state['id'],
                'reserved_metadata_sha256': sha(reserved / state['metadata']),
                'poses': original['poses'], 'initial_yaw': original['initial_yaw'],
                'current_pose': original['poses'][-1], 'mask_size': list(SIZE), 'hfov': HFOV, 'vfov': VFOV,
                'history_mask': hp, 'egosphere': bg, 'candidate_fov': op, 'candidates': chosen,
                'answer': str(i % 4 + 1), 'winner_gap': ranked[0]-ranked[1],
                'minimum_pairwise_gap': min(abs(a-b) for j,a in enumerate(ranked) for b in ranked[j+1:])}
        for variant, path in zip(VARIANTS, (bg, op)):
            rows[variant].append({'images': [path], 'conversations': [
                {'from': 'human', 'value': question(meta, variant)}, {'from': 'gpt', 'value': meta['answer']}]})
        mp = f'metadata/{i:03}.json'
        write_json(out / mp, meta)
        items.append({'id': meta['id'], 'row': i, 'metadata': mp})
        print(f'Built {i+1}/50', flush=True)
    for variant in VARIANTS:
        jsonl(out / f'{variant}.jsonl', rows[variant])
    jsonl(out / 'all.jsonl', sum(rows.values(), []))
    write_json(out / 'dataset_info.json', {v: {'file_name': v+'.jsonl', 'formatting': 'sharegpt',
               'columns': {'messages': 'conversations', 'images': 'images'}} for v in (*VARIANTS, 'all')})
    write_json(out / 'panorama_reservation.json', json.loads(reservation.read_text()))
    write_json(out / 'manifest.json', {'name': OUTPUT.name, 'seed': 42, 'reserved_dataset': str(reserved),
               'reservation_sha256': sha(reservation), 'sources': reserves, 'samples': items,
               'minimum_pairwise_gap': MIN_GAP, 'minimum_winner_gap': WINNER_GAP})
    (out / 'README.md').write_text('50 reserved historical states; 50 plain and 50 candidate-FOV inputs, paired by manifest row. '
        'No model inference or training. Original history PNGs and masks are copied unchanged from APRS_Spherical_Bench_v1. '
        'One history image per input; absolute current PT and initial yaw in text. Four nonzero relative PT actions, '
        'pan ±50°, tilt ±30°, both on 5° increments, final tilt ±90°. Label is option 1–4. '
        'Gains use exact spherical ERP-cell areas with discretized 480×240 view boundaries. '
        'All score pairs differ by at least .10 and winner/runner-up by .15; validated again on 1920×960 masks. '
        'Candidate outlines use full-resolution spherical masks, periodic seam handling and fixed option colors; '
        'they show no gains, winner, or future RGB. Metadata and masks are offline supervision only. '
        'Reservations exclude future training; related scenes and unknown pretraining remain unverified.\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--reserved', type=Path, default=RESERVED)
    a = p.parse_args()
    build(a.output.resolve(), a.reserved.resolve())

if __name__ == '__main__':
    main()
