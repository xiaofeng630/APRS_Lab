"""Audit and report EXP014's spherical benchmark and independent related diagnostics."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from statistics import mean

from configs.paths import ROOT
from data_builder.prepare import read_jsonl
from data_builder.spatial_smoke import sha
from data_builder.spatial_sft import gain_level
from data_builder.teacher import lock_directory
from evaluation import OUTPUT, write_json
from evaluation import action_reasoning_v2 as actions, spatial_foundations as regions
from evaluation.action_reasoning_smoke import fingerprints
from evaluation.spherical_bench import BENCH, TASKS, evaluate, load_model, read_samples, summarize

ADAPTER = ROOT / 'outputs/training/EXP014_qwen3vl4b_aprs_spatial_sft_v1_lora_r64'
SFT = ROOT / 'datasets/APRS_Spatial_SFT_v1'
OUT = OUTPUT / 'spherical_bench_v1/exp014'
BASE = OUT.with_name('base4b')
PROXIES = (regions.DATASET, actions.DATASET, Path('datasets/APRS_ActionSpatial_Smoke_v1'))
GAIN = 'observation_gain_prediction'


def read(path):
    return json.loads(path.read_text())


def metadata(root):
    for item in read(root / 'manifest.json')['samples']:
        yield item, read(root / item['metadata'])


def sources(records):
    result = {}
    for source in records:
        path = Path(source['path'])
        if path not in result:
            digest = sha(path)
            if digest != source['sha256']:
                raise ValueError(f'Changed source panorama: {path}')
            result[path] = digest
        elif source['sha256'] != result[path]:
            raise ValueError(f'Inconsistent panorama signature: {path}')
    return result


def audit(output):
    split = read(SFT / 'panorama_split.json')
    indexed = defaultdict(list)
    for item, meta in metadata(SFT):
        indexed[item['split']].append((item, meta))
    reference = {}
    image_hashes = set()
    for name, count in [('train', 1000), ('validation', 200)]:
        rows = read_jsonl(SFT / f'{name}.jsonl')
        entries = indexed[name]
        if len(rows) != count or sorted(i['row'] for i, _ in entries) != list(range(count)):
            raise ValueError(f'Incomplete SFT {name} trace')
        for item, meta in entries:
            row = rows[item['row']]
            if (item['id'] != meta['id'] or row['images'] != [meta['input_image']]
                    or [m['value'] for m in row['conversations']] != [meta['question'], meta['answer']]):
                raise ValueError(f"SFT row provenance mismatch: {item['id']}")
            image_hashes.update(sha(SFT / rel) for rel in row['images'])
        traced = sources(m['source'] for _, m in entries)
        if traced != sources(split[name]):
            raise ValueError(f'SFT {name} source inventory mismatch')
        reference[name] = traced
    cases = {}
    for root in (BENCH, *PROXIES):
        traced = sources(m['source'] for _, m in metadata(root))
        if root == BENCH and traced != sources(read(root / 'panorama_reservation.json')['panoramas']):
            raise ValueError('Benchmark reservation does not cover actual samples')
        for part in reference.values():
            if ({p.stem.casefold() for p in traced} & {p.stem.casefold() for p in part}
                    or set(traced.values()) & set(part.values())):
                raise ValueError(f'Source overlap with EXP014: {root}')
        images = {rel for table in root.glob('*.jsonl') for row in read_jsonl(table)
                  for rel in row.get('images', [])}
        if image_hashes.intersection(sha(root / rel) for rel in images):
            raise ValueError(f'Exact rendered input overlap with EXP014: {root}')
        cases[root.name] = dict(source_panoramas=len(traced), source_overlap=0, input_overlap=0)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'leakage_audit.json', dict(train_rows=1000, validation_rows=200,
        source_panoramas={k:len(v) for k,v in reference.items()}, evaluations=cases))
    print('Leakage audit passed.', flush=True)


def records(folder, samples):
    result = {}
    for sample in samples:
        sid = sample['id']
        record = read(folder / 'samples' / f'{sid}.json')
        if (any(record[k] != v for k, v in sample.items())
                or any(record[k] != v for k, v in evaluate(sample, record['raw_output']).items())):
            raise ValueError(f'Input or score mismatch {folder.name}/{sid}')
        result[sid] = record
    return result


def compare(output, baseline):
    samples, _ = read_samples(BENCH)
    samples = [s for s in samples if s['variant'] == 'pt']
    current, prior = records(output, samples), records(baseline, samples)
    a, b = summarize(current)['groups'], summarize(prior)['groups']
    metrics = []
    for task in TASKS:
        key = task + '/pt'
        new, old = a[key], b[key]
        paired = [(prior[s['id']],current[s['id']]) for s in samples if s['task'] == task]
        both = [(x['score']['mean_spherical_angular_error'],y['score']['mean_spherical_angular_error'])
                for x,y in paired if x['score']['valid_count'] and y['score']['valid_count']]
        metrics.append(dict(task=task, base=old, exp014=new, delta={
            k: new[k]-old[k] if new[k] is not None and old[k] is not None else None
            for k in new if k != 'count'}, jointly_valid=len(both),
            jointly_valid_mean_error_delta=mean(y-x for x,y in both) if both else None,
            gained_at_15=sum(not x['score']['acc_at_15'] and bool(y['score']['acc_at_15']) for x,y in paired),
            lost_at_15=sum(bool(x['score']['acc_at_15']) and not y['score']['acc_at_15'] for x,y in paired)))
    failures = [r for r in current.values() if not r['score']['acc_at_15']]
    examples = []
    for task in TASKS:
        rows = [r for r in current.values() if r['task'] == task]
        good = [r for r in rows if r['score']['acc_at_15']]
        bad = [r for r in rows if not r['score']['acc_at_15']]
        error = lambda r: r['score']['mean_spherical_angular_error']
        for case, row in [('success',min(good,key=error,default=None)),
                          ('failure',max(bad,key=lambda r:error(r) if error(r) is not None else math.inf,default=None))]:
            if row:
                sid = row['id']
                examples.append(dict(case=case, exp014=row, baseline=prior[sid]))
    write_json(output / 'base4b_comparison.json', dict(metrics=metrics, examples=examples))
    write_json(output / 'failures_at_15.json', failures)
    print('Comparison and failures saved.', flush=True)


def diagnostics(output, adapter):
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('Diagnostics require native CUDA BF16')
    root = output / 'related_diagnostics'
    protocols = [(regions.read_samples, regions.score), (actions.read_samples, None)]
    infer = load_model('cuda', 8, adapter=adapter)
    adapter_hash = sha(adapter / 'adapter_model.safetensors')
    for source, (load, scorer) in zip(PROXIES[:2], protocols, strict=True):
        samples, pairs = load(source.resolve())
        dest = root / source.name
        path = dest / 'samples'
        path.mkdir(parents=True, exist_ok=True)
        config = dict(adapter_sha256=adapter_hash, files=fingerprints(source),
                      dtype='bfloat16', do_sample=False, max_new_tokens=64, batch_size=2)
        if (dest / 'run.json').exists() and read(dest / 'run.json') != config:
            raise ValueError(f'Diagnostic configuration changed: {source}')
        write_json(dest / 'run.json', config)
        result = {}
        for idx in range(0,len(samples),2):
            batch = samples[idx:idx+2]
            if all((path / f"{s['id']}.json").is_file() for s in batch):
                result.update({s['id']:read(path / f"{s['id']}.json") for s in batch})
                continue
            for sample, raw in zip(batch,infer(batch,source),strict=True):
                metrics = scorer(raw,sample['label']) if scorer else actions.score(raw,sample['label'],sample['gains'])
                sid = sample['id']
                result[sid] = dict(sample,raw_output=raw,**metrics)
                write_json(path / f'{sid}.json',result[sid])
            if (idx+2)%20 == 0:
                print(f'{source.name}: {idx+2}/{len(samples)}',flush=True)
        if scorer:
            summary, paired = regions.summarize(result,pairs)
            write_json(dest / 'summary.json',summary)
            write_json(dest / 'history_pairs.json',paired)
        else:
            actions.report(dest,samples,pairs,result,model_name='EXP014',
                           inference_description='CUDA BF16, original prompts, greedy, max 64, batch 2',
                           smoke_description='此补充诊断在主球面评测烟测通过后执行。')
    source = PROXIES[2]
    table = read_jsonl(source / f'{GAIN}.jsonl')
    samples = [dict(id=i['id'],question=table[i['row']]['conversations'][0]['value'],
                    images=table[i['row']]['images'],label=float(m['candidates'][0]['gain']))
               for i,m in metadata(source) if i['task'] == GAIN]
    rows = []
    for idx in range(0,len(samples),2):
        batch = samples[idx:idx+2]
        for s, raw in zip(batch,infer(batch,source),strict=True):
            cleaned = raw.strip()
            value = float(cleaned) if re.fullmatch(r'(?:\d+(?:\.\d*)?|\.\d+)',cleaned) else None
            valid = value is not None and 0 <= value <= 1
            rows.append(dict(s,raw_output=raw,prediction=value if valid else None,valid=valid,
                absolute_error=abs(s['label']-value) if valid else None,
                correct_derived_bin=valid and gain_level(s['label'])==gain_level(value)))
    errors = [r['absolute_error'] for r in rows if r['valid']]
    write_json(root / 'continuous_gain.json',dict(count=len(rows),valid_count=len(errors),
        mean_absolute_error=mean(errors) if errors else None,
        derived_bin_accuracy=mean(r['correct_derived_bin'] for r in rows),rows=rows,
        files=fingerprints(source), adapter_sha256=adapter_hash))
    print('Related diagnostics finished.',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('audit','compare','diagnostics'))
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--adapter',type=Path,default=ADAPTER)
    p.add_argument('--baseline',type=Path,default=BASE)
    a = p.parse_args()
    if a.mode == 'audit':
        audit(a.output)
    elif a.mode == 'compare':
        compare(a.output,a.baseline)
    else:
        if not (a.output / 'leakage_audit.json').is_file():
            p.error('Run the source isolation audit first')
        with lock_directory(a.output / 'related_diagnostics'):
            diagnostics(a.output,a.adapter)


if __name__ == '__main__':
    main()
