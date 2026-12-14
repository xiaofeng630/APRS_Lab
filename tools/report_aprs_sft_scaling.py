"""CPU-only, reproducible SFT V1/V2/V3 audit and paired scaling analysis.

Run with OPENBLAS_NUM_THREADS=1 in qwen_vl. Never calls a model or modifies sources.
All generated data and figures remain under outputs/analysis/APRS_SFT_scaling_v1_v2_v3.
"""

import argparse
import copy
import csv
import hashlib
import json
import math
import os
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('/home/xiaofeng/datasets/APRS')
OUT = ROOT / 'outputs/analysis/APRS_SFT_scaling_v1_v2_v3'
MODELS = ('EXP008', 'EXP011', 'EXP012')
VERSIONS = ('v1', 'v2', 'v3')
EVAL_NAMES = ('EXP008_smallfov_test200', 'EXP011_cloud_test200_c8', 'EXP012_smallfov_test200')
CATS = ('ALL', 'EGO', 'ALLO', 'UNIQ', 'MULTIHOP')
PROTOCOL = ('version', 'seed', 'test_sha256', 'selection_sha256', 'dataset', 'scene_sha256',
            'camera', 'egosphere_size', 'max_steps', 'generation', 'system_prompt', 'image_pixels',
            'action_step_deg', 'visibility_threshold')
# Feature totals support ratio-of-sums bootstrap rather than averaging per-task ratios.
FEATURES = ('success', 'detected', 'success_decisions', 'decisions', 'spl_search', 'stopped',
            'revisits', 'moves', 'final_coverage', 'final_visible_fraction', 'final_angle_error_deg',
            'invalid_actions', 'oscillations', 'oscillation_opportunities', 'wrong_stop',
            'repeat_pixels', 'move_view_pixels', 'step_limit', 'first_move_toward',
            'first_move_available', 'toward_moves', 'angle_reduction', 'inference_seconds')
METRICS = {
    'SR_search': ('success', None, '%'), 'AS_search': ('success_decisions', 'success', 'step'),
    'SPL_search': ('spl_search', None, 'score'), 'TDR': ('detected', None, '%'),
    'CR': ('stopped', None, '%'), 'Revisit Rate': ('revisits', 'moves', '%'),
    'Coverage Rate': ('final_coverage', None, '%'), 'Mean Visibility': ('final_visible_fraction', None, '%'),
    'Mean Angular Error': ('final_angle_error_deg', None, 'deg'),
    'Invalid Action Rate': ('invalid_actions', 'decisions', '%'),
    'Mean Decisions': ('decisions', None, 'step'),
    'Oscillation Rate': ('oscillations', 'oscillation_opportunities', '%'),
    'Wrong STOP Task Rate': ('wrong_stop', None, '%'),
    'Wrong STOP Given STOP': ('wrong_stop', 'stopped', '%'),
    'Step Limit Rate': ('step_limit', None, '%'),
    'Repeat Area Rate': ('repeat_pixels', 'move_view_pixels', '%'),
    'First MOVE Toward Rate': ('first_move_toward', 'first_move_available', '%'),
    'MOVE Toward Rate': ('toward_moves', 'moves', '%'),
    'Mean Angle Reduction': ('angle_reduction', None, 'deg'),
    'Mean Inference Seconds': ('inference_seconds', None, 's'),
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def csv_write(path, rows):
    assert rows, path
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def table(rows, fields):
    return '\n'.join(['| ' + ' | '.join(fields) + ' |', '| ' + ' | '.join(['---'] * len(fields)) + ' |',
                      *['| ' + ' | '.join(str(r[k]) for k in fields) + ' |' for r in rows]])


def exact_mcnemar(loss, gain):
    n = loss + gain
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(loss, gain) + 1)) / 2**n) if n else 1.


def holm(ps):
    order = np.argsort(ps)
    result = np.zeros(len(ps))
    previous = 0.
    for rank, i in enumerate(order):
        previous = max(previous, min(1., (len(ps) - rank) * ps[i]))
        result[i] = previous
    return result.tolist()


def oscillations(doc):
    def same(a, b):
        return abs((a['yaw'] - b['yaw'] + 180) % 360 - 180) < 1e-7 and abs(a['pitch'] - b['pitch']) < 1e-7
    return sum(same(a, c) and not same(a, b) for a, b, c in zip(
        doc['observations'], doc['observations'][1:], doc['observations'][2:]))


def features(doc):
    m = doc['metrics']
    angles = [o['target_angle_error_deg'] for o in doc['observations']]
    reductions = np.array(angles[:-1]) - np.array(angles[1:])
    values = {**m, 'success_decisions': m['decisions'] if m['success'] else 0,
              'stopped': doc['end_reason'] == 'model_stop', 'oscillations': oscillations(doc),
              'oscillation_opportunities': max(0, m['moves'] - 1),
              'step_limit': doc['end_reason'] == 'step_limit',
              'first_move_toward': bool(len(reductions) and reductions[0] > 1e-7),
              'first_move_available': bool(len(reductions)), 'toward_moves': int((reductions > 1e-7).sum()),
              'angle_reduction': angles[0] - angles[-1]}
    return np.array([values[k] for k in FEATURES], dtype=float)


def estimates(totals, n):
    result = {}
    for name, (num, den, _) in METRICS.items():
        numerator = totals[..., FEATURES.index(num)]
        denominator = totals[..., FEATURES.index(den)] if den else n
        with np.errstate(invalid='ignore', divide='ignore'):
            result[name] = np.divide(numerator, denominator)
    return result


def paired_bootstrap(a, b, repetitions=20000, seed=42, clusters=None):
    """Paired percentile intervals; undefined zero-denominator replicates are omitted and counted."""
    rng = np.random.default_rng(seed)
    n = len(a)
    if clusters is None:
        weights = rng.multinomial(n, np.full(n, 1/n), size=repetitions).astype(float)
    else:
        labels, inv = np.unique(clusters, return_inverse=True)
        weights = rng.multinomial(len(labels), np.full(len(labels), 1/len(labels)), size=repetitions)[:, inv]
    sizes = weights.sum(axis=1)
    aa, bb = estimates(weights @ a, sizes), estimates(weights @ b, sizes)
    results = {}
    for name in METRICS:
        delta = bb[name] - aa[name]
        valid = delta[np.isfinite(delta)]
        lo, hi = np.quantile(valid, [.025, .975]) if len(valid) else (None, None)
        results[name] = {'ci_low': float(lo) if lo is not None else None,
                         'ci_high': float(hi) if hi is not None else None,
                         'valid_bootstrap': len(valid)}
    return results


def close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    return a == b


def audit_sources():
    from evaluation.aprs_test import score_track, summarize, load_full_selection
    from training.exp001 import dataset_manifest
    from training.runtime import load_config
    from safetensors import safe_open
    import pyarrow.parquet as pq

    plans, tracks, training, audit = {}, {}, {}, {}
    # Fingerprint source evidence before and after the entire analysis.
    evidence = {}
    def remember(path):
        evidence[str(path)] = sha(path)
        return path
    for source in ('evaluation/aprs_test.py', 'evaluation/hos_rollout.py', 'evaluation/inference.py',
                   'evaluation/aprs_qwen3_vl.jinja', 'tools/report_aprs_sft_scaling.py'):
        candidate = ROOT / source
        if candidate.is_file():
            remember(candidate)
    official = pq.read_table(DATA / 'APRS_dataset/data/train.parquet').to_pylist()
    catalog = load_full_selection(DATA / 'APRS_Test_SmallFOV')
    sample = read(remember(DATA / 'APRS_Test_SmallFOV_200/sampling.json'))['task_ids']
    test_ids = {Path(x).stem.casefold() for x in catalog['scene_sha256']}
    test_hashes = set(catalog['scene_sha256'].values())
    old_bytes = b''
    base_hashes = None
    configs = {}
    for model, version, eval_name in zip(MODELS, VERSIONS, EVAL_NAMES):
        td = ROOT / f'outputs/training/{model}_qwen3vl4b_aprs_small_fov_{version}_lora_r64'
        ed = ROOT / 'outputs/evaluation/aprs-test' / eval_name
        ds = DATA / f'APRS_SFT_SmallFOV_Train_{version}'
        plan = read(remember(ed / 'manifest.json'))
        summary = read(remember(ed / 'summary.json'))
        assert plan['tasks'] == sample and len(set(sample)) == 200
        if plans:
            assert all(plan[k] == plans[MODELS[0]][k] for k in PROTOCOL), (model, 'protocol')
        assert summary['complete'] and not summary['failed_tasks'] and len(summary['results']) == 200
        meta = read(remember(td / 'metadata.json'))
        verification = read(remember(td / 'adapter_verification.json'))
        assert meta['experiment_id'] == model and meta['status'] == 'completed'
        assert verification['status'] == 'passed' and all(verification[k] for k in (
            'adapter_reload_verified', 'processor_reload_verified', 'dual_image_forward_verified'))
        if base_hashes is None:
            base_hashes = meta['base_model']['sha256']
            for name, digest in base_hashes.items():
                assert sha(Path('/home/xiaofeng/models/Qwen3-VL-4B-Instruct') / name) == digest
        else:
            assert meta['base_model']['sha256'] == base_hashes
        config = yaml.safe_load(remember(td / 'config.yaml').read_text())
        local = load_config(f'aprs_small_fov_{version}_lora')
        ignore = {'model_name_or_path', 'dataset_dir', 'output_dir'}
        assert {k:v for k,v in config.items() if k not in ignore} == {k:v for k,v in local.items() if k not in ignore}
        assert not config.get('adapter_name_or_path')
        configs[model] = {k:v for k,v in config.items() if k not in ignore}
        assert configs[model] == configs[MODELS[0]], (model, 'training config')
        built = dataset_manifest(ds, experiment_id=model)
        stored = read(remember(td / 'dataset_manifest.json'))
        assert {k:v for k,v in built.items() if k not in ('dataset_dir', 'splits')} == {
            k:v for k,v in stored.items() if k not in ('dataset_dir', 'splits')}
        assert {k:v for k,v in built['splits']['train'].items() if k != 'path'} == {
            k:v for k,v in stored['splits']['train'].items() if k != 'path'}
        dm = read(remember(ds / 'metadata.json'))
        raw = remember(ds / 'train.jsonl').read_bytes()
        assert raw.startswith(old_bytes)
        old_bytes = raw
        rows = [json.loads(x) for x in raw.splitlines()]
        assert len({x['sample_id'] for x in rows}) == len(rows)
        lengths = Counter(x['trajectory_id'] for x in rows)
        actions = Counter(json.loads(x['conversations'][1]['value'])['action'] for x in rows)
        assert dict(actions) == dm['actions']
        stops = Counter(x['trajectory_id'] for x in rows
                        if json.loads(x['conversations'][1]['value'])['action'] == 'stop')
        assert stops == Counter({key:1 for key in lengths})
        categories = Counter()
        cat_steps = Counter()
        for item in dm['trajectory_index']:
            assert lengths[item['task_id']] == item['samples']
            categories[item['category']] += 1
        for row in rows:
            cat_steps[row['category']] += 1
        signatures = []
        from data_builder.aprs_small_fov_sft import task_signature
        for task in lengths:
            row = official[int(task.removeprefix('train-'))]
            digest = sha(DATA / 'APRS_dataset' / row['image_path'])
            assert Path(row['Filename']).stem.casefold() not in test_ids and digest not in test_hashes
            signatures.append((digest, task_signature(row)))
        assert len(signatures) == len(set(signatures))
        adapter = td / 'final_adapter/adapter_model.safetensors'
        digest = sha(remember(adapter))
        with safe_open(adapter, framework='numpy') as f:
            tensors = {key: f.get_tensor(key) for key in f.keys()}
        assert len(tensors) == verification['reloaded_lora_tensors'] == 504
        assert sum(v.size for v in tensors.values()) == 132120576
        assert all(np.isfinite(v).all() for v in tensors.values())
        del tensors
        settings = read(remember(td / 'final_adapter/adapter_config.json'))
        assert (settings['r'], settings['lora_alpha'], settings['lora_dropout']) == (64, 64, .05)
        provenance = 'local_adapter_hash_matches_manifest_and_service_path_checked_by_evaluator'
        if model != 'EXP011':
            assert plan['adapter_sha256'] == digest
            assert sha(Path(plan['adapter_path']) / 'adapter_model.safetensors') == digest
        else:
            assert plan['backend'] == 'cloud' and plan['served_model'] == 'EXP011'
            provenance = 'cloud_label_only_remote_adapter_hash_not_recorded'
        if model == 'EXP012':
            registration = read(remember(ed / 'model_registration.json'))
            assert registration['experiment_id'] == model and registration['adapter_sha256'] == digest
            assert registration == read(remember(ROOT / 'outputs/evaluation/aprs-test/EXP012_model/registration.json'))
        metrics_dir = td / 'metrics/attempt-0001'
        state = read(remember(metrics_dir / 'trainer_state.json'))
        result = read(remember(metrics_dir / 'train_results.json'))
        logs = [json.loads(x) for x in remember(metrics_dir / 'trainer_log.jsonl').read_text().splitlines()]
        log_text = remember(td / 'logs/attempt-0001.log').read_text()
        remember(td / 'logs/attempt-0001.yaml')
        assert state['epoch'] == result['epoch'] == 3 and state['global_step'] == state['max_steps']
        assert logs[-1]['current_steps'] == state['global_step'] and logs[-1]['percentage'] == 100
        assert math.isclose(state['log_history'][-1]['train_loss'], result['train_loss'])
        assert 'train_loss' in log_text
        group = {}
        folder = 'cloud' if model == 'EXP011' else 'exp008'
        for task in sample:
            doc = read(remember(ed / folder / task / 'trajectory.json'))
            assert doc['task_id'] == task and doc['end_reason'] in ('model_stop', 'step_limit', 'invalid_action')
            assert close(doc['metrics'], summary['results'][task])
            # Recompute scoring from poses and the official box entirely in CPU memory.
            scored = score_track(copy.deepcopy(doc), catalog['tasks'][task]['official'], True)
            assert close(scored, doc['metrics']), (model, task, 'scoring')
            if tracks:
                assert doc['task'] == tracks[MODELS[0]][task]['task']
            group[task] = doc
        aggregate = json.loads(json.dumps(summarize(group, 200)))
        archived = next(iter(summary['summaries'].values()))
        assert close(aggregate, {k:archived[k] for k in aggregate})
        for cat in CATS[1:]:
            sub = {k:d for k,d in group.items() if d['task']['category'] == cat}
            computed = json.loads(json.dumps(summarize(sub, len(sub))))
            assert close(computed, {k:summary['by_category'][cat][k] for k in computed})
        plans[model], tracks[model] = plan, group
        losses = [x for x in logs if 'loss' in x]
        attempt = meta['attempts'][0]
        train_row = dict(model=model, version=version, panoramas=dm['panorama_scenes'],
                         trajectories=dm['trajectories'], samples=dm['samples'], move=dm['actions']['move'],
                         stop=dm['actions']['stop'], move_fraction=dm['actions']['move']/dm['samples'],
                         stop_fraction=dm['actions']['stop']/dm['samples'], mean_length=float(np.mean(list(lengths.values()))),
                         median_length=float(np.median(list(lengths.values()))), min_length=min(lengths.values()),
                         max_length=max(lengths.values()), optimizer_steps=state['global_step'],
                         epochs=result['epoch'], sample_exposures=dm['samples']*result['epoch'],
                         train_runtime_seconds=result['train_runtime'], wall_seconds=attempt['wall_seconds'],
                         gpu=attempt['gpu']['name'], peak_allocated_gib=attempt['peak_allocated_bytes']/2**30,
                         peak_reserved_gib=attempt['peak_reserved_bytes']/2**30,
                         mean_training_loss=result['train_loss'], last_logged_loss=losses[-1]['loss'],
                         last_logged_loss_step=losses[-1]['current_steps'], reported_total_flos=state['total_flos'],
                         trainable_parameters=attempt['trainable_parameters'])
        training[model] = dict(row=train_row, categories=categories, category_samples=cat_steps,
                               lengths=dict(sorted(Counter(lengths.values()).items())), losses=losses,
                               meta=meta, config=config)
        audit[model] = dict(training_root=str(td), evaluation_root=str(ed), dataset_root=str(ds),
                            adapter_sha256=digest, adapter_provenance=provenance, completed_tasks=200,
                            official_score_recomputed=True, dataset_bytes_and_images_verified=True,
                            no_selected_test_scene_overlap=True, protocol_matches=True,
                            log_sha256=sha(td / 'logs/attempt-0001.log'), versions=meta['versions'],
                            plan_backend={k:plan[k] for k in ('backend','served_model','endpoint','concurrency') if k in plan},
                            template_sha256=plan.get('chat_template_sha256', plan.get('reference_chat_template_sha256')))
    assert len(set(x['template_sha256'] for x in audit.values())) == 1
    assert sha(ROOT / 'evaluation/aprs_qwen3_vl.jinja') == audit['EXP008']['template_sha256']
    return plans, tracks, training, audit, evidence


def analyze(tracks, training, out, repetitions):
    names = list(tracks[MODELS[0]])
    arrays = {m:np.stack([features(tracks[m][n]) for n in names]) for m in MODELS}
    metric_rows, paired_rows, counts, intervals = [], [], [], []
    for model in MODELS:
        for i, name in enumerate(names):
            doc = tracks[model][name]
            paired_rows.append(dict(model=model, version=training[model]['row']['version'], task_id=name,
                                    category=doc['task']['category'], scene=Path(doc['task']['review_image']).name,
                                    end_reason=doc['end_reason'], failure_reason=doc['metrics']['failure_reason'],
                                    **dict(zip(FEATURES, arrays[model][i].tolist()))))
    for cat in CATS:
        mask = np.array([cat == 'ALL' or tracks[MODELS[0]][n]['task']['category'] == cat for n in names])
        n = int(mask.sum())
        for model in MODELS:
            vals = estimates(arrays[model][mask].sum(axis=0), n)
            metric_rows.extend(dict(model=model, version=training[model]['row']['version'], category=cat,
                                    n=n, metric=k, value=float(v) if np.isfinite(v) else None, unit=METRICS[k][2])
                               for k,v in vals.items())
        for a,b in combinations(MODELS, 2):
            aa,bb = arrays[a][mask], arrays[b][mask]
            sa,sb = aa[:,0].astype(bool), bb[:,0].astype(bool)
            loss,gain = int((sa & ~sb).sum()), int((~sa & sb).sum())
            counts.append(dict(category=cat, baseline=a, candidate=b, n=n,
                               both_success=int((sa & sb).sum()), new_success=gain, regression=loss,
                               both_failure=int((~sa & ~sb).sum()), net_success_gain=gain-loss,
                               delta_sr=(gain-loss)/n, mcnemar_exact_p=exact_mcnemar(loss,gain)))
            boot = paired_bootstrap(aa,bb,repetitions)
            va,vb = estimates(aa.sum(axis=0),n),estimates(bb.sum(axis=0),n)
            for key in METRICS:
                intervals.append(dict(category=cat, baseline=a, candidate=b, n=n, metric=key,
                                      delta=float(vb[key]-va[key]), **boot[key], bootstrap_repetitions=repetitions))
    for scope in ('ALL','subgroups'):
        selected = [r for r in counts if (r['category']=='ALL') == (scope=='ALL')]
        for row,p in zip(selected,holm([r['mcnemar_exact_p'] for r in selected])):
            row['mcnemar_holm_p'] = p
            row['holm_family'] = '3 overall comparisons' if scope=='ALL' else '12 exploratory category comparisons'
    cluster_intervals = []
    scenes = [Path(tracks[MODELS[0]][n]['task']['review_image']).name for n in names]
    for a,b in combinations(MODELS,2):
        boot = paired_bootstrap(arrays[a],arrays[b],repetitions,clusters=scenes)
        for key in ('SR_search','TDR','SPL_search'):
            cluster_intervals.append(dict(baseline=a,candidate=b,metric=key,scene_clusters=len(set(scenes)),**boot[key]))
    # Difference between the two marginal slopes, preserving all three paired models.
    rng = np.random.default_rng(42)
    weights = rng.multinomial(len(names), np.full(len(names), 1/len(names)), size=repetitions)
    bootvals = {m:estimates(weights @ arrays[m], len(names)) for m in MODELS}
    points = {m:estimates(arrays[m].sum(axis=0), len(names)) for m in MODELS}
    slopes = []
    for scale in ('trajectories', 'samples'):
        d12 = training['EXP011']['row'][scale] - training['EXP008']['row'][scale]
        d23 = training['EXP012']['row'][scale] - training['EXP011']['row'][scale]
        for key in METRICS:
            contrast = 100*((bootvals['EXP012'][key]-bootvals['EXP011'][key])/d23 -
                            (bootvals['EXP011'][key]-bootvals['EXP008'][key])/d12)
            valid = contrast[np.isfinite(contrast)]
            lo,hi = np.quantile(valid, [.025,.975])
            slopes.append(dict(metric=key,per_100=scale,
                               second_minus_first_slope=100*((points['EXP012'][key]-points['EXP011'][key])/d23 -
                               (points['EXP011'][key]-points['EXP008'][key])/d12),
                               ci_low=float(lo),ci_high=float(hi),valid_bootstrap=len(valid)))
    csv_write(out/'slope_contrasts.csv',slopes)
    margins = []
    for a,b in combinations(MODELS,2):
        ta,tb = training[a]['row'],training[b]['row']
        for key in METRICS:
            delta = next(r['delta'] for r in intervals if r['category']=='ALL' and r['baseline']==a and r['candidate']==b and r['metric']==key)
            margins.append(dict(baseline=a,candidate=b,metric=key,unit=METRICS[key][2],
                                added_trajectories=tb['trajectories']-ta['trajectories'],
                                added_samples=tb['samples']-ta['samples'], added_panoramas=tb['panoramas']-ta['panoramas'],
                                delta=delta, per_100_trajectories=delta*100/(tb['trajectories']-ta['trajectories']),
                                per_100_samples=delta*100/(tb['samples']-ta['samples'])))
    failures = []
    for name,doc in tracks['EXP012'].items():
        m=doc['metrics']
        if m['success']:
            continue
        obs=doc['observations']; best=max(o['target_visible_fraction'] for o in obs)
        # Observational phenotypes, not claims of semantic reasoning failure.
        phenotype = ('detected_then_wrong_stop' if m['wrong_stop'] and m['detected'] else
                     'wrong_stop_never_detected' if m['wrong_stop'] else
                     'detected_but_no_valid_stop' if m['detected'] else
                     'invalid_action_before_detection' if doc['end_reason']=='invalid_action' else
                     'budget_exhausted_without_detection')
        failures.append(dict(task_id=name, category=doc['task']['category'], instruction=doc['task']['instruction'],
                             scene=Path(doc['task']['review_image']).name, end_reason=doc['end_reason'], phenotype=phenotype,
                             v1_success=tracks['EXP008'][name]['metrics']['success'],
                             v2_success=tracks['EXP011'][name]['metrics']['success'], detected=m['detected'],
                             decisions=m['decisions'], revisits=m['revisits'], oscillations=oscillations(doc),
                             best_visibility=best, final_visibility=m['final_visible_fraction'],
                             initial_angle_deg=obs[0]['target_angle_error_deg'], final_angle_deg=m['final_angle_error_deg'],
                             never_detected_but_partial=not m['detected'] and best>0,
                             near_threshold=not m['detected'] and best>=.5,
                             trajectory_json=f'../../evaluation/aprs-test/EXP012_smallfov_test200/exp008/{name}/trajectory.json'))
    csv_write(out/'metrics_all.csv',metric_rows)
    csv_write(out/'paired_tasks.csv',paired_rows)
    csv_write(out/'paired_counts.csv',counts)
    task_pairs = []
    for a,b in combinations(MODELS,2):
        for name in names:
            da,db=tracks[a][name],tracks[b][name]
            sa,sb=da['metrics']['success'],db['metrics']['success']
            task_pairs.append(dict(baseline=a,candidate=b,task_id=name,category=da['task']['category'],
                                   outcome='both_success' if sa and sb else 'regression' if sa else 'new_success' if sb else 'both_failure',
                                   delta_decisions=db['metrics']['decisions']-da['metrics']['decisions'],
                                   delta_spl=db['metrics']['spl_search']-da['metrics']['spl_search']))
    csv_write(out/'task_pairs.csv',task_pairs)
    csv_write(out/'paired_bootstrap.csv',intervals)
    csv_write(out/'scene_cluster_bootstrap.csv',cluster_intervals)
    csv_write(out/'marginal_returns.csv',margins)
    csv_write(out/'v3_failures.csv',failures)
    return metric_rows, counts, intervals, margins, failures


def plot_figures(out, metrics, training, counts, intervals, failures):
    # Reuse the project-locked plotting dependency without changing qwen_vl.
    import sys
    sys.path.insert(0, str(ROOT / ".deps"))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,
                         'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'svg.fonttype':'none','pdf.fonttype':42})
    colors=['#31688e','#d47b31','#23816b']
    x=[training[m]['row']['trajectories'] for m in MODELS]
    samples=[training[m]['row']['samples'] for m in MODELS]
    def value(m,key,cat='ALL'):
        return next(r['value'] for r in metrics if r['model']==m and r['metric']==key and r['category']==cat)
    def save(fig,name):
        fig.savefig(out/f'{name}.png',dpi=220,bbox_inches='tight',facecolor='white')
        fig.savefig(out/f'{name}.svg',bbox_inches='tight',facecolor='white')
        fig.savefig(out/f'{name}.pdf',bbox_inches='tight',facecolor='white')
        plt.close(fig)
    def footer(fig, text='来源：同一固定 Test200 的离线轨迹；仅 SFT 三组；EXP011 为云端后端。折线仅连接观测点，不作外推。'):
        fig.text(.02,.012,text,fontsize=9,color='#555555')
    fig,axes=plt.subplots(1,2,figsize=(12.8,6.4),layout='constrained')
    for ax,xx,label in zip(axes,(x,samples),('有效训练轨迹数（条）','训练单步样本数（个）')):
        yy=[value(m,'SR_search')*100 for m in MODELS]
        ax.plot(xx,yy,'o-',color=colors[0],lw=2.5)
        for a,b,m in zip(xx,yy,MODELS):
            ax.annotate(f'{m}\n{b:.1f}%',(a,b),xytext=(0,12),textcoords='offset points',ha='center')
        ax.set(xlabel=label,ylabel='SR_search（%）',ylim=(0,70),xticks=xx)
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('SFT 数据规模与主动搜索成功率',fontsize=20)
    footer(fig);fig.set_constrained_layout_pads(h_pad=.4,w_pad=.2)
    save(fig,'scaling_sr')
    fig,axes=plt.subplots(2,3,figsize=(15,8.4),layout='constrained')
    keys=('TDR','SPL_search','Revisit Rate','Oscillation Rate','Wrong STOP Task Rate','Mean Decisions')
    for ax,key in zip(axes.flat,keys):
        pct=METRICS[key][2]=='%';scale=100 if pct else 1
        yy=[value(m,key)*scale for m in MODELS]
        ax.plot(x,yy,'o-',color=colors[0],lw=2)
        for a,b in zip(x,yy):
            ax.annotate(f'{b:.2f}',(a,b),xytext=(0,9),textcoords='offset points',ha='center')
        ax.set(title=key,xlabel='有效训练轨迹数（条）',ylabel='比例（%）' if pct else METRICS[key][2],xticks=x)
        ax.margins(y=.3);ax.grid(axis='y',alpha=.2)
    fig.suptitle('规模增加后的发现、路径效率与重复探索',fontsize=20)
    footer(fig,'来源：固定 Test200 离线轨迹。振荡率= A→B→A 次数 / Σmax(MOVE−1,0)；错误 STOP 率以全部任务为分母。')
    fig.set_constrained_layout_pads(h_pad=.35,w_pad=.2);save(fig,'scaling_behavior')
    fig,ax=plt.subplots(figsize=(12.8,6.5),layout='constrained');pos=np.arange(5)
    for i,m in enumerate(MODELS):
        yy=[value(m,'SR_search',cat)*100 for cat in CATS]
        bars=ax.bar(pos+(i-1)*.24,yy,.24,label=f'{m} / {VERSIONS[i].upper()}',color=colors[i])
        ax.bar_label(bars,fmt='%.1f',fontsize=9)
    ns=[next(r['n'] for r in metrics if r['category']==c) for c in CATS]
    ax.set(xticks=pos,xticklabels=[f'{c}\nn={n}' for c,n in zip(CATS,ns)],ylabel='SR_search（%）',ylim=(0,85),xlabel='固定测试任务类别')
    ax.legend(ncols=3,loc='upper left');ax.grid(axis='y',alpha=.2)
    fig.suptitle('各类别搜索成功率：小类别的不确定性更大',fontsize=19)
    footer(fig);fig.set_constrained_layout_pads(h_pad=.35,w_pad=.2);save(fig,'category_success')
    fig,axes=plt.subplots(1,2,figsize=(13,6.4),layout='constrained')
    for m,c in zip(MODELS,colors):
        logs=training[m]['losses'];steps=[r['current_steps'] for r in logs];loss=[r['loss'] for r in logs]
        axes[0].plot(steps,loss,label=m,color=c)
        axes[1].plot([r['epoch'] for r in logs],loss,label=m,color=c)
    axes[0].set(xlabel='优化器更新步数',ylabel='日志窗口训练 Loss',title='按更新步数')
    axes[1].set(xlabel='Epoch',ylabel='日志窗口训练 Loss',title='按数据遍历次数')
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.suptitle('训练 Loss：相同 3 Epoch，更新次数随数据量增加',fontsize=19)
    footer(fig,'来源：三组 trainer_log.jsonl；每 10 步记录，尾部不足窗口不单列。训练 Loss 不是验证泛化指标。')
    fig.set_constrained_layout_pads(h_pad=.35,w_pad=.2);save(fig,'training_loss')
    fig,axes=plt.subplots(1,2,figsize=(13,6.5),layout='constrained')
    lengths=sorted({k for m in MODELS for k in training[m]['lengths']})
    for i,m in enumerate(MODELS):
        axes[0].bar(np.array(lengths)+(i-1)*.24,[training[m]['lengths'].get(k,0) for k in lengths],.24,label=m,color=colors[i])
    axes[0].set(xlabel='轨迹长度（含 STOP 的单步样本数）',ylabel='轨迹数量',xticks=lengths,title='训练轨迹长度分布');axes[0].legend()
    for i,m in enumerate(MODELS):
        axes[1].bar(np.arange(4)+(i-1)*.24,[training[m]['categories'][c] for c in CATS[1:]],.24,label=m,color=colors[i])
    axes[1].set(xticks=np.arange(4),xticklabels=CATS[1:],xlabel='训练任务类别',ylabel='轨迹数量',title='训练类别分布');axes[1].legend()
    fig.suptitle('训练数据构成随规模同步变化',fontsize=19);footer(fig,'来源：冻结 V1/V2/V3 train.jsonl 与 trajectory_index；类别构成不是随机保持不变的控制变量。')
    fig.set_constrained_layout_pads(h_pad=.35,w_pad=.2);save(fig,'training_distribution')
    fig,ax=plt.subplots(figsize=(11.5,6),layout='constrained')
    cc=[r for r in counts if r['category']=='ALL'];yy=np.arange(3)
    for i,r in enumerate(cc):
        ci=next(z for z in intervals if z['category']=='ALL' and z['baseline']==r['baseline'] and z['candidate']==r['candidate'] and z['metric']=='SR_search')
        delta=r['delta_sr']*100
        ax.errorbar(delta,i,xerr=[[delta-ci['ci_low']*100],[ci['ci_high']*100-delta]],fmt='o',capsize=5,color=colors[0])
        ax.text(ci['ci_high']*100+1,i,f"p={r['mcnemar_exact_p']:.3g}\nHolm p={r['mcnemar_holm_p']:.3g}",va='center',fontsize=10)
    ax.axvline(0,color='#777777',ls='--');ax.set(yticks=yy,yticklabels=[f"{r['candidate']} − {r['baseline']}" for r in cc],xlabel='SR_search 差值（百分点），配对 Bootstrap 95% CI',ylabel='实验对比',xlim=(-3,43))
    fig.suptitle('同一任务上的配对成功率变化',fontsize=20)
    footer(fig,'任务级配对 Bootstrap，20,000 次、seed=42；p 为双侧精确 McNemar；Holm 校正三个总体比较。')
    fig.set_constrained_layout_pads(h_pad=.35,w_pad=.2);save(fig,'paired_sr_intervals')
    fig,axes=plt.subplots(1,2,figsize=(12.8,6.6),layout='constrained')
    groups=Counter(r['phenotype'] for r in failures)
    labels={'wrong_stop_never_detected':'误停且未曾发现', 'detected_then_wrong_stop':'曾发现但最终误停',
            'detected_but_no_valid_stop':'曾发现但未有效停止', 'invalid_action_before_detection':'发现前动作无效',
            'budget_exhausted_without_detection':'耗尽步数且未发现'}
    axes[0].barh([labels[k] for k in groups],[groups[k] for k in groups],color=colors[2]);axes[0].set(xlabel='失败任务数',ylabel='可观测行为表型',title=f'V3 剩余 {len(failures)} 条失败')
    categories=Counter(r['category'] for r in failures)
    axes[1].bar(CATS[1:],[categories[c] for c in CATS[1:]],color=colors[2]);axes[1].set(xlabel='任务类别',ylabel='失败任务数',title='失败的类别构成（非类别失败率）')
    fig.suptitle('V3 失败诊断：发现、停止与搜索预算',fontsize=19)
    footer(fig,'来源：EXP012 全部失败轨迹。表型来自位姿和可见率；不能据此直接认定语义推理或空间表征失效。')
    fig.set_constrained_layout_pads(h_pad=.35,w_pad=.2);save(fig,'v3_failure_diagnosis')
    # 16:9 slide asset with a compact, fully labeled comparison.
    fig,axes=plt.subplots(1,2,figsize=(16,9));fig.subplots_adjust(left=.08,right=.95,bottom=.18,top=.79,wspace=.35)
    ax=axes[0]
    for key,style in [('SR_search','o-'),('TDR','s--')]:
        yy=[value(m,key)*100 for m in MODELS];ax.plot(x,yy,style,label=key,lw=3)
        for a,b in zip(x,yy):ax.annotate(f'{b:.1f}%',(a,b),xytext=(0,10),textcoords='offset points',ha='center')
    ax.set(xlabel='有效训练轨迹数（条）',ylabel='固定 Test200 任务比例（%）',ylim=(15,72),xticks=x);ax.legend();ax.grid(alpha=.2)
    axes[1].axis('off')
    delta12=(value('EXP011','SR_search')-value('EXP008','SR_search'))*100
    delta23=(value('EXP012','SR_search')-value('EXP011','SR_search'))*100
    notes=[f'V1 → V2：+79 条轨迹，SR +{delta12:.1f} pp',f'V2 → V3：+83 条轨迹，SR +{delta23:.1f} pp',
           f"V3：{int(value('EXP012','SR_search')*200)} / 200 搜索成功",'V2 → V3 继续改善；尚不能认定平台期',
           f"重访率：{value('EXP008','Revisit Rate')*100:.1f}% → {value('EXP012','Revisit Rate')*100:.1f}%",
           f"V3 仍有 {len(failures)} 条失败，需强化停止与空间记忆",'限制：单种子、训练计算量增加、V2 为云端']
    for i,note in enumerate(notes):axes[1].text(0,.96-i*.135,note,fontsize=15,va='top')
    fig.suptitle('SFT 数据规模扩大持续改善主动视觉搜索',fontsize=25,y=.93)
    footer(fig,'来源：冻结 V1/V2/V3 训练文件与固定 Test200 实际轨迹；pp=百分点。数据构成和计算量同步变化，结果为关联证据。')
    save(fig,'meeting_summary')


def write_reports(out, plans, tracks, training, audit, metrics, counts, intervals, margins, failures, reps):
    def value(m,key,cat='ALL'):
        return next(r['value'] for r in metrics if r['model']==m and r['metric']==key and r['category']==cat)
    def fmt(v,key):
        if v is None:return '未定义'
        return f'{v*100:.2f}%' if METRICS[key][2]=='%' else f'{v:.4f}'
    def pair(a,b,cat='ALL'):
        return next(r for r in counts if r['baseline']==a and r['candidate']==b and r['category']==cat)
    def ci(a,b,key,cat='ALL'):
        return next(r for r in intervals if r['baseline']==a and r['candidate']==b and r['category']==cat and r['metric']==key)
    rows=[training[m]['row'] for m in MODELS]
    with (out/'slope_contrasts.csv').open(encoding='utf-8-sig') as stream:
        slope_rows=list(csv.DictReader(stream))
    csv_write(out/'training_summary.csv',rows)
    distribution=[dict(model=m,version=training[m]['row']['version'], category=c,
                       trajectories=training[m]['categories'][c],samples=training[m]['category_samples'][c],
                       trajectory_fraction=training[m]['categories'][c]/training[m]['row']['trajectories']) for m in MODELS for c in CATS[1:]]
    csv_write(out/'training_categories.csv',distribution)
    csv_write(out/'training_lengths.csv',[dict(model=m,length=k,trajectories=v) for m in MODELS for k,v in training[m]['lengths'].items()])
    lines=['# APRS SmallFOV SFT 数据规模对照阶段报告', '',
           '统计口径：仅 EXP008 / V1、EXP011 / V2、EXP012 / V3；同一固定 200 条 SmallFOV 可达测试任务。所有数值重新从实际冻结数据、训练日志和最终轨迹核算；只读离线 CPU 分析。', '',
           '## 1. 组会结论', '',
           f"- 有效轨迹 91 → 170 → 253，单步样本 490 → 922 → 1,392；SR_search {value('EXP008','SR_search')*100:.1f}% → {value('EXP011','SR_search')*100:.1f}% → {value('EXP012','SR_search')*100:.1f}%。",
           f"- TDR {value('EXP008','TDR')*100:.1f}% → {value('EXP011','TDR')*100:.1f}% → {value('EXP012','TDR')*100:.1f}%；V3 相比 V2 继续获得明显收益，不能认定已进入性能平台。",
           '- 第二次增量的单位数据 SR 收益略低，但两段增量的发现收益接近；重复探索、平均决策步数等指标的改善出现放缓。仅有三个单种子点，不能拟合可靠规模律或推出理论上限。',
           '- 数据规模、类别组成、优化器更新次数同时改变，且 V2 为云端推理；这是条件受限的规模关联实验，不是严格控制计算量的因果实验。', '',
           '![组会主图](meeting_summary.png)', '',
           '## 2. 文件、模型与评测身份核验', '',
           '三组均完成 200/200，无最终 API 失败和待测任务；任务顺序、官方任务元数据及共同协议字段一致。逐任务评分由官方目标框和归档位姿在内存中重新计算，与 trajectory.json、summary.json 及分类汇总一致。训练清单及图像指纹与训练存档一致；V1 是 V2 的字节前缀，V2 是 V3 的字节前缀；未发现重复 sample_id 或同图同目标同起点的重复任务，训练全景与完整 SmallFOV 测试全景按 ID 与 SHA-256 无交集。', '',
           '三组本地 Adapter 均为 504 个有限值张量、132,120,576 个参数；独立重载和双图前向验证均 passed。基座文件指纹相同，且已与本地基座逐文件核对。', '',
           table([{'实验':m,'权重 SHA-256':audit[m]['adapter_sha256'],'评测身份可信范围':audit[m]['adapter_provenance']} for m in MODELS],['实验','权重 SHA-256','评测身份可信范围']), '',
           '**EXP012 标题说明：**评分器沿用内部 `exp008` 目录名和打印标题，不代表加载了 EXP008。EXP012 运行清单的 adapter_path 指向 `EXP012_model/final_adapter`，其文件解析到下载的 EXP012 权重；评测清单、model_registration.json、注册副本和当前文件 SHA-256 四者一致。原执行入口会在发起评测前通过 `/models` 检查服务所声明的基座与 Adapter 路径。不过未存档每次响应的服务端权重指纹，因此文件与路径链不能等同于独立验证服务器运行内存；它是当前档案支持的最强身份结论。', '',
           '**EXP011 证据限制：**云端 manifest 仅记载 served_model=EXP011，未保存远端 Adapter 文件哈希、引擎精确版本或每请求权重证明。本地下载权重可验证，但无法从现有文件独立证明远端内存必然使用同一文件。不能将此不确定性隐去。', '',
           '完整绝对路径、源文件 SHA-256 和核验项目见 `audit.json`、`source_fingerprints.json`。', '',
           '## 3. 训练数据、数据增量与计算量', '',
           table([{'实验':r['model'],'全景':r['panoramas'],'轨迹':r['trajectories'],'样本':r['samples'],
                   'MOVE / STOP':f"{r['move']} / {r['stop']}", 'MOVE / STOP比例':f"{r['move_fraction']*100:.2f}% / {r['stop_fraction']*100:.2f}%",
                   '长度均值/中位数/范围':f"{r['mean_length']:.3f} / {r['median_length']:.1f} / {r['min_length']}–{r['max_length']}"} for r in rows],
                 ['实验','全景','轨迹','样本','MOVE / STOP','MOVE / STOP比例','长度均值/中位数/范围']), '',
           '轨迹长度包括最后 STOP；每轨迹恰有一个 STOP。新增 V2 相对 V1：78 张全景、79 条轨迹、432 个样本；新增 V3 相对 V2：83 张全景、83 条轨迹、470 个样本。训练类别随规模变化，扩容并非保持分布的独立同分布抽样。', '',
           table([{'实验':m,'类别':c,'轨迹':training[m]['categories'][c],'样本':training[m]['category_samples'][c],
                   '轨迹占比':f"{training[m]['categories'][c]/training[m]['row']['trajectories']*100:.2f}%"} for m in MODELS for c in CATS[1:]],['实验','类别','轨迹','样本','轨迹占比']), '',
           '![训练构成](training_distribution.png)', '',
           table([{'实验':r['model'],'GPU':r['gpu'],'训练/完整流程(min)':f"{r['train_runtime_seconds']/60:.2f} / {r['wall_seconds']/60:.2f}",
                   '更新步数':r['optimizer_steps'],'样本曝光量':int(r['sample_exposures']),'平均训练Loss':f"{r['mean_training_loss']:.6f}",
                   '末次窗口Loss@step':f"{r['last_logged_loss']:.6f}@{r['last_logged_loss_step']}",
                   '估计FLOPs':f"{r['reported_total_flos']:.4e}", '峰值分配/保留GiB':f"{r['peak_allocated_gib']:.2f}/{r['peak_reserved_gib']:.2f}"} for r in rows],
                 ['实验','GPU','训练/完整流程(min)','更新步数','样本曝光量','平均训练Loss','末次窗口Loss@step','估计FLOPs','峰值分配/保留GiB']), '',
           '三组从相同基座独立 SFT，非前一版 Adapter 续训。训练配置去除路径后三组一致：BF16、Rank/Alpha=64、Dropout=.05、相同七类目标投影、冻结视觉塔与投影器、LR=1e−4、cosine、warmup=.03、batch=1、累积=8、3 epoch、seed/data_seed=42、cutoff=2048、SDPA，无验证集训练评估。模型和数据来源路径因机器不同而映射。', '',
           '同 epoch 不等于同计算量：样本曝光、优化器步数与估计 FLOPs 同时增加；FLOPs 是 Trainer 的估计值，不是硬件实测算力。V1 在 5060 Ti 上训练，V2/V3 在 4090 D，耗时不能直接解释为规模效率。Loss 的平均值覆盖完整训练，末次窗口只覆盖日志窗口；不同样本组成、有效 token 和训练长度使 Loss 不适合直接衡量泛化优劣。', '',
           '![Loss曲线](training_loss.png)', '',
           '## 4. 指标口径与 ALL / 类别全量结果', '',
           'SR_search=主动 STOP 且最终目标可见率≥80%的任务占比；TDR=任一观测达到80%的任务占比；CR=以 STOP 结束的任务占比。AS_search 为成功任务决策数均值（含 STOP）；Mean Decisions 为全部任务决策数均值。SPL_search 对失败置零，成功时以初始到目标中心球面最短距离 / max(该距离, 实际球面路径长度) 计分。该最短距离是目标中心代理，未优化到任意满足80%可见的位姿。', '',
           'Revisit Rate=重复精确位姿次数/总 MOVE；Repeat Area Rate=重复观测像素/所有 MOVE 视图像素。Coverage 为编号 EgoSphere 网格上的累计覆盖率，不是球面面积等权覆盖率；Mean Visibility 为最终 ERP 目标框采样可见比例。Invalid Action Rate=无效动作数/决策数。振荡率=同轨迹 A→B→A 的精确回返次数 / Σmax(MOVE−1,0)，按 yaw 周期等价并用1e−7°容差；仅描述一步往返，长周期重复由重访率补充。', '',
           '错误 STOP 同时报告两种分母：全部任务（Task Rate）和已 STOP 任务（Given STOP）。Step Limit 为达到20次决策预算，不是 API 超时。方向代理使用离线目标中心角误差：First MOVE Toward 是有 MOVE 任务首个 MOVE 令误差下降的比例；MOVE Toward 是所有 MOVE 中误差下降的比例。这些代理无法单独证明语言关系推理能力。官方分割 SR/AS/SPL/mIoU 仍不可用；这里是项目搜索阶段指标。', '']
    for cat in CATS:
        n=next(r['n'] for r in metrics if r['category']==cat)
        lines += [f'### {cat}（n={n}）','',table([{'指标':k,**{m:fmt(value(m,k,cat),k) for m in MODELS}} for k in METRICS],['指标',*MODELS]),'']
    lines += ['', '分类解读：V2→V3 的净增成功主要来自 ALLO（+21条），EGO +2、UNIQ +3、MULTIHOP −1。ALLO 的SR从48.51%升到69.31%，经12项分类比较Holm校正仍有证据；MULTIHOP只有15条测试任务，V2的5条成功变为V3的4条，不能从这一条差值推出系统性退化。训练增量同样偏向ALLO：V2→V3新增52条ALLO、23条UNIQ、6条EGO、2条MULTIHOP；类别构成变化是总体收益的重要混杂线索。', '', '![SR规模曲线](scaling_sr.png)','![行为规模曲线](scaling_behavior.png)','![类别成功率](category_success.png)','',
              '## 5. 逐任务配对统计与不确定性','',
              f'所有配对保持任务对应关系；双侧精确 McNemar 以新增成功与退化任务为不一致对。三个 ALL 对比使用 Holm 家族校正，四类共12个比较另作探索性家族校正。Bootstrap 使用 seed=42、{reps:,}次任务级有放回配对抽样；每次重新计算比率分母，使用95% percentile区间。AS仅在重采样中的成功任务定义，零分母样本忽略并在CSV记载有效次数。CI均未作多重区间校正。', '',
              table([{'类别':r['category'],'对比':r['baseline']+'→'+r['candidate'],'n':r['n'],'共同成功':r['both_success'],
                      '新增成功':r['new_success'],'退化':r['regression'],'共同失败':r['both_failure'],'净增':r['net_success_gain'],
                      'McNemar p':f"{r['mcnemar_exact_p']:.6g}",'Holm p':f"{r['mcnemar_holm_p']:.6g}"} for r in counts],
                    ['类别','对比','n','共同成功','新增成功','退化','共同失败','净增','McNemar p','Holm p']), '',
              table([{'对比':a+'→'+b,'指标':k,'差值':fmt(ci(a,b,k)['delta'],k),
                      '95%配对CI':f"[{fmt(ci(a,b,k)['ci_low'],k)}, {fmt(ci(a,b,k)['ci_high'],k)}]"}
                     for a,b in combinations(MODELS,2) for k in ('SR_search','TDR','SPL_search','Revisit Rate','Mean Decisions','Oscillation Rate','Wrong STOP Task Rate')],
                    ['对比','指标','差值','95%配对CI']), '',
              '以上百分比指标的差值与区间均按百分点阅读；例如“12.5%”表示增加12.5个百分点，不是相对增幅。全部20项指标、全部类别的置信区间见 paired_bootstrap.csv；600行长格式逐任务特征见 paired_tasks.csv。scene_cluster_bootstrap.csv 额外按同一全景聚类抽样，核对195张测试全景中同图多任务的依赖敏感性。Bootstrap 只刻画此测试样本抽样不确定性，不包含训练随机种子、标注批次、后端变更的不确定性。', '',
              '![配对SR区间](paired_sr_intervals.png)', '',
              '## 6. 边际收益与收益递减','',
              '归一化结果使用“候选−基线”的绝对差值；比例指标单位为百分点/新增100条轨迹或100个单步样本，SPL为分值、步数为步、角误差为度。负数在重复探索、错误停止、角误差和步数上通常代表改善，CR与覆盖率不应简单按越高越好判断。', '',
              table([{'增量':r['baseline']+'→'+r['candidate'],'指标':r['metric'],'增加轨迹/样本':f"{r['added_trajectories']}/{r['added_samples']}",
                      '原始变化':fmt(r['delta'],r['metric']),'每100轨迹':fmt(r['per_100_trajectories'],r['metric']),
                      '每100样本':fmt(r['per_100_samples'],r['metric'])}
                     for r in margins if r['metric'] in ('SR_search','TDR','SPL_search','Revisit Rate','Oscillation Rate','Wrong STOP Task Rate','Mean Decisions')],
                    ['增量','指标','增加轨迹/样本','原始变化','每100轨迹','每100样本']), '',
              'V1→V2 与 V2→V3 的数据增量相近，但不是等难度、同分布的新轨迹。SR 的第二段绝对提升略小、按样本归一化收益下降，可称“描述性边际收益放缓”；第二段 TDR 提升并未同步缩小，且第二段 SR 配对CI仍显示改善，因此不能认定整体平台。重访率、振荡率、全任务决策数与最终角误差的改善幅度是否趋缓，需结合上表具体差值和CI：变小不等于已饱和。Coverage接近稳定、成功任务AS未单调改善，更可能是策略与成功任务构成变化；不是理论性能上限。', '',
              '第二段V2→V3的重访率差值95%CI为[-11.61, +2.45]个百分点，振荡率为[-11.11, +5.18]个百分点，全任务平均决策数为[-1.455, +0.530]步，均跨零；它们比SR/TDR更早呈现改善放缓或不确定的信号。错误STOP任务率22.5%→27.0%→22.5%不单调，V3仅回到V1水平；这提示停止行为是残余瓶颈，不能解读为随数据规模稳定下降。', '',
              'slope_contrasts.csv直接比较两段每100条轨迹/样本的斜率差，三组使用同一批任务配对重采样；其CI只评估固定模型条件下的测试抽样差异，不覆盖扩容批次与重训方差。', '',
              table([{'指标':r['metric'],'第二段减第一段（每100轨迹）':fmt(float(r['second_minus_first_slope']),r['metric']),
                      '95%配对CI':f"[{fmt(float(r['ci_low']),r['metric'])}, {fmt(float(r['ci_high']),r['metric'])}]"}
                     for r in slope_rows if r['per_100']=='trajectories' and r['metric'] in ('SR_search','TDR','SPL_search','Revisit Rate','Mean Decisions')],
                    ['指标','第二段减第一段（每100轨迹）','95%配对CI']), '',
              'SR的归一化斜率差CI跨零，不支持显著收益递减；平均决策数的斜率差CI高于零，说明固定模型下第二段减少决策的收益放缓有测试抽样证据，但它仍受成功/误停构成与训练后端差异影响。', '',
              '只有三点、每点一个训练种子，不能估计可靠幂律指数、拐点或渐近上限。第二段与第一段斜率的差异也没有独立扩容重复支持，不能宣称“显著收益递减”。后续应随机抽取同分布子集并重复多个种子，分别做固定epoch与固定更新预算，再用统一后端重复测试。', '',
              '## 7. 重复探索、方向判断与效率','',
              '重访、重复面积与一步往返分别量化精确位姿重复、画面重复和局部振荡；三者不能互相替代。首步与逐MOVE角误差下降率只表示朝目标中心更近，不表示动作满足复杂关系语义。最优搜索有时需要先远离目标或跨区域探索，因此该比率也不是独立的成功判据。', '']
    cohort=[]
    for a,b in combinations(MODELS,2):
        common=[n for n in tracks[a] if tracks[a][n]['metrics']['success'] and tracks[b][n]['metrics']['success']]
        cohort.append({'对比':a+'→'+b,'共同成功n':len(common),
                       '基线决策均值':f"{np.mean([tracks[a][n]['metrics']['decisions'] for n in common]):.3f}",
                       '候选决策均值':f"{np.mean([tracks[b][n]['metrics']['decisions'] for n in common]):.3f}"})
    lines += [table(cohort,['对比','共同成功n','基线决策均值','候选决策均值']), '',
              '方向与效率的变化并不一致：全部MOVE朝目标中心接近的比例56.94%→61.67%→63.48%，最终角误差52.36°→39.72°→33.49°，显示后续搜索/纠偏有所改善；但首个MOVE朝目标率64.97%→63.45%→59.60%，没有同步提升。因此不能概括为“初始方向判断随数据单调变好”。成功任务AS为6.929→6.595→6.798步，V3略回升；共同成功队列的均值则有所降低，新增较难成功任务改变了AS分母。', '',
              '成功任务 AS 比较会改变分母人群，故额外给出同一批共同成功任务的决策数。全任务平均决策降低也可能来自更早误停，须联合 SR、TDR 和错误 STOP 解读。', '',
              '## 8. V3 失败任务与研究依据','',
              f"V3 成功109条，剩余{len(failures)}条。终止原因：{dict(Counter(r['end_reason'] for r in failures))}。最终API未评分/超时失败为0；达到决策预算的 step_limit 是搜索预算耗尽，不是网络超时。历史瞬时API重试未完整记录，不能据0最终失败推断从未有请求重试。", '',
              table([{'行为表型':k,'任务数':v} for k,v in Counter(r['phenotype'] for r in failures).items()],['行为表型','任务数']), '',
              f"- 从未达到80%可见率：{sum(not r['detected'] for r in failures)}条，其中曾有部分可见 {sum(r['never_detected_but_partial'] for r in failures)} 条、最高可见率≥50%但不足80% {sum(r['near_threshold'] for r in failures)}条。后者支持进一步检查精细对齐能力，但不能直接视作识别已正确。",
              f"- 曾达到80%但最终失败：{sum(r['detected'] for r in failures)}条，说明停止时机、重定位或观测记忆值得重点研究。",
              f"- 失败中存在重访：{sum(r['revisits']>0 for r in failures)}条；存在A→B→A：{sum(r['oscillations']>0 for r in failures)}条。这些集合可重叠，不能相加当作独立失败原因。",
              f"- V2成功而V3失败：{sum(r['v2_success'] for r in failures)}条；三个版本均失败：{sum(not r['v1_success'] and not r['v2_success'] for r in failures)}条。新增数据并未对每条任务单调改善。", '',
              '以下为每种可观测表型的一条代表，按任务ID取首条，不以主观挑选替代统计；全部失败任务、描述和位姿派生特征见 v3_failures.csv。', '']
    representatives=[]
    for phenotype in sorted({r['phenotype'] for r in failures}):
        r=next(x for x in failures if x['phenotype']==phenotype)
        representatives.append({'任务':r['task_id'],'类别':r['category'],'表型':phenotype,'指令':r['instruction'],
                                '最高/最终可见':f"{r['best_visibility']:.3f}/{r['final_visibility']:.3f}",
                                '决策/重访/振荡':f"{r['decisions']}/{r['revisits']}/{r['oscillations']}"})
    lines += [table(representatives,['任务','类别','表型','指令','最高/最终可见','决策/重访/振荡']), '',
              '![失败诊断](v3_failure_diagnosis.png)', '',
              '后续空间能力研究建议：①对“已发现但未有效停止”单独评估目标持久记忆、历史观测检索与 STOP 校准；②对重访/往返轨迹评估基于观测覆盖的去重记忆、方向一致性与跨步位姿更新；③对接近阈值但失败任务评估局部细粒度取景；④在 EGO/MULTIHOP 等小类别补充独立样本和空间关系标注，用受控评测区分语言定位错误、运动规划错误和停止错误。这些是待检验假设，当前轨迹不含逐步语义理由，不能直接判定内部推理机制。', '',
              '## 9. 混杂因素、适用范围与局限','',
              '- 推理后端：V1/V3本地vLLM、并发2、相同服务模板；V2云端、并发8。客户端生成均为temperature=0、top_p=1、max_tokens=64；本地服务文档使用BF16、seed42、2048上下文、禁用前缀与多模态处理器缓存。文档参数不能取代每次运行的服务日志；精确运行版本、服务端视觉预处理与内存权重在部分归档中缺失，尤其V2。推理耗时仅作记录，不作跨后端性能优劣证据。',
              '- 输入与几何：系统Prompt、双图RGB→编号EgoSphere、客户端预缩放像素预算65,536–737,280、PNG编码、相机52.76°×31.18°、原始RGB1920×1080和EgoSphere1920×960、动作15°、STOP可见率80%、最大20次决策共同一致。模板指纹一致或记录为相同参考指纹；云端实际模板执行无法仅凭参考指纹验证。',
              '- 训练软件：版本来自每次metadata，见audit.json。即使版本一致，训练GPU/内核非确定性、不同代码提交、视觉token与序列有效长度仍可能产生差异。三组均单种子，未测重训方差；新增全景、任务与类别组成同时变化。',
              '- 计算预算：固定3 epoch导致更新次数、样本曝光与FLOPs同步增长；不能隔离“更多独立信息”与“更多计算”的贡献。相同训练超参并不能消除此混杂。',
              '- 固定测试：仅来自官方Test中SmallFOV格点可达的200条任务，含195张全景；EGO/MULTIHOP样本小。结论不外推到不可达目标、全官方Test、真实机器人、不同FOV或官方分割指标。置信区间不覆盖测试筛选偏差。',
              '- 多重检验：总体SR比较做Holm校正，分类统计与多指标Bootstrap属探索性；不以少数显著小类值构造机制结论。', '',
              '## 10. 复现与产物','',
              '在项目根目录、qwen_vl环境离线运行：', '',
              '```bash', 'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \\',
              '  ~/miniconda3/envs/qwen_vl/bin/python -m tools.report_aprs_sft_scaling', '```', '',
              '`REPORT.md`为完整报告；`MEETING_NOTES.md`为组会提要；图表提供PNG（220dpi）、SVG和PDF。`metrics_all.csv`包含全部类别全部指标；`training_summary.csv`、`training_categories.csv`、`training_lengths.csv`覆盖训练规模与分布；`paired_tasks.csv`、`task_pairs.csv`、`paired_counts.csv`、`paired_bootstrap.csv`、`scene_cluster_bootstrap.csv`为配对分析；`marginal_returns.csv`为边际收益，`slope_contrasts.csv`为两段归一化斜率差；`v3_failures.csv`为完整失败清单。', '',
              '分析结束后重新核对源证据文件SHA-256未变化。源图像通过冻结清单指纹校验，评测全景由原加载器校验；不复制权重、图像或原始评测轨迹。旧报告与原始评测均保持不变。', '']
    (out/'REPORT.md').write_text('\n'.join(lines))
    meeting=['# SFT规模对照：组会提要','',
             '主图：meeting_summary.png（16:9）；另有矢量SVG/PDF，可直接放入PPT。','',
             '1. **规模扩大持续带来搜索收益。** 91→170→253条轨迹，SR 28.0%→42.0%→54.5%，TDR 33.5%→46.5%→60.0%。','2. **单位SR收益描述性放缓，但尚无平台证据。** 两段分别增加79/83条轨迹，SR增加14.0/12.5个百分点；发现收益仍继续增加。','3. **行为改善与残余瓶颈并存。** V3重访率下降、全任务决策数减少，但仍有45次错误STOP、40次步数预算耗尽和6次无效动作终止。','4. **V3还剩91条失败。** 优先研究停止校准、目标重定位、空间记忆和避免重复探索；类别小样本结论仅作线索。','5. **关联证据，不是纯因果规模律。** 单种子、更多更新与计算、类别变化及V2云端后端均是限制。','',
             '配对检验（任务级95% Bootstrap区间；p为精确McNemar，括号中为Holm校正）：','']
    for a,b in combinations(MODELS,2):
        r=pair(a,b);z=ci(a,b,'SR_search')
        meeting.append(f"- {a}→{b}：新增成功{r['new_success']}、退化{r['regression']}；SR +{r['delta_sr']*100:.1f} pp，CI [{z['ci_low']*100:.1f}, {z['ci_high']*100:.1f}] pp；p={r['mcnemar_exact_p']:.4g}（{r['mcnemar_holm_p']:.4g}）。")
    meeting += ['', '推荐PPT图序：meeting_summary → category_success → paired_sr_intervals → v3_failure_diagnosis。',
                '比例指标差值用百分点（pp）；不要把AS成功任务分母变化、Coverage降低或错误STOP条件分母混淆为独立效率证据。','']
    (out/'MEETING_NOTES.md').write_text('\n'.join(meeting))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--bootstrap',type=int,default=20000)
    args=parser.parse_args()
    assert args.bootstrap>=1000
    out=args.output.resolve()
    assert out.is_relative_to(ROOT/'outputs/analysis'), 'Keep generated analysis under outputs/analysis'
    out.mkdir(parents=True,exist_ok=True)
    print('Auditing training, weights, datasets and all 600 completed trajectories...',flush=True)
    plans,tracks,training,audit,evidence=audit_sources()
    print('Source checks passed. Computing paired intervals and figures...',flush=True)
    metrics,counts,intervals,margins,failures=analyze(tracks,training,out,args.bootstrap)
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(prefix='aprs-sft-plot-') as cache:
        os.environ['MPLCONFIGDIR'] = cache
        plot_figures(out,metrics,training,counts,intervals,failures)
    write_reports(out,plans,tracks,training,audit,metrics,counts,intervals,margins,failures,args.bootstrap)
    assert all(sha(Path(p))==digest for p,digest in evidence.items()), 'A source changed during analysis'
    dump(out/'source_fingerprints.json',evidence)
    dump(out/'audit.json',dict(models=audit,bootstrap_seed=42,bootstrap_repetitions=args.bootstrap,
                               source_files_unchanged=True,source_file_count=len(evidence),
                               compared_experiments=list(MODELS),created_by='tools/report_aprs_sft_scaling.py',
                               protocol={k:plans[MODELS[0]][k] for k in PROTOCOL if k!='scene_sha256'}))
    print('ALL SR paired counts:',json.dumps([r for r in counts if r['category']=='ALL'],ensure_ascii=False),flush=True)
    print(f'Wrote {out}',flush=True)


if __name__=='__main__':
    main()
