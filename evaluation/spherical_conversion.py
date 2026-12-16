"""Compare PT localization with explicit ERP conversion formulas."""
import argparse
import json
from pathlib import Path
from statistics import mean

from data_builder.teacher import lock_directory
from evaluation import OUTPUT, write_json
from evaluation.compare_spherical_bench import load_run
from evaluation.spherical_bench import (
    BENCH, IMAGE_MAX_PIXELS, IMAGE_MIN_PIXELS, JSON_MAX_TOKENS, JSON_RESPONSE,
    MODEL, MAX_TOKENS, TASKS, evaluate, load_model, load_remote, read_samples,
)
from evaluation.spherical_metrics import score

FORMULA = 'Pan = 360 * (x / 1000 - 0.5)\nTilt = 180 * (0.5 - y / 1000)'
CONDITIONS = {
    'image_pt': '图像 → PT',
    'image_2d': '图像 → 二维，再离线转换为 PT',
    'image_formula': '图像 + 公式 → PT',
    'gold_formula': '标准二维 + 公式 → PT（无图）',
}


def setup(dataset, baseline):
    samples, hashes = read_samples(dataset)
    config, stored, _ = load_run(baseline)
    settings = dict(model='qwen4-max', temperature=0, enable_thinking=False, response_format=JSON_RESPONSE,
                    max_new_tokens=JSON_MAX_TOKENS, image_budget=[IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS])
    if config['files'] != hashes or any(config.get(k) != v for k, v in settings.items()):
        raise ValueError('Existing image baselines must match dataset and decoding settings')
    by_id = {sample['id']: sample for sample in samples}
    direct, xy, image_formula, gold_formula = {}, {}, [], []
    for original in samples:
        if original['task'] != TASKS[0] or original['variant'] != 'pt':
            continue
        sid = original['id']
        pair = stored[sid + '-2d']
        control = by_id[sid + '-2d']
        if any(pair.get(key) != value for key, value in control.items()):
            raise ValueError(f'Mismatched 2D control: {sid}')
        if any(stored[sid].get(key) != value for key, value in original.items()):
            raise ValueError(f'Mismatched direct PT baseline: {sid}')
        direct[sid] = stored[sid]
        xy[sid] = pair
        image_formula.append(dict(original, id=sid + '-image-formula', source_id=sid, condition='image_formula',
                                  question=original['question'] + '\nUse the marker center in normalized ERP '
                                  'coordinates x and y (0–1000, x right and y down) with the following formulas.\n'
                                  + FORMULA + '\nReturn only a JSON object with numeric pan and tilt in degrees.'))
        gold_formula.append(dict(original, id=sid + '-gold-formula', source_id=sid, condition='gold_formula',
                                 images=[], xy_input=control['xy_label'],
                                 question='Convert these normalized ERP coordinates to pan and tilt in degrees.\n'
                                 + json.dumps(control['xy_label']) + '\n' + FORMULA
                                 + '\nReturn only a JSON object with numeric pan and tilt.'))
    if any(len(group) != 50 for group in (direct, xy, image_formula, gold_formula)):
        raise ValueError('Expected 50 paired point-localization samples')
    return dict(settings, endpoint=config['endpoint'], dataset=str(dataset), files=hashes,
                baseline=str(baseline)), {'image_pt': direct, 'image_2d': xy}, image_formula + gold_formula


def paired(before, after):
    differences = []
    counts = dict(improved=0, worse=0, tied=0, valid_only_before=0, valid_only_after=0, both_invalid=0)
    for sid in sorted(before.keys() & after.keys()):
        a, b = (rows[sid]['score']['mean_spherical_angular_error'] for rows in (before, after))
        if a is None or b is None:
            counts['both_invalid' if a is b else 'valid_only_after' if a is None else 'valid_only_before'] += 1
        else:
            difference = b - a
            differences.append(difference)
            counts['tied' if abs(difference) < 1e-9 else 'improved' if difference < 0 else 'worse'] += 1
    return dict(count=sum(counts.values()), both_valid=len(differences), **counts,
                mean_after_minus_before_deg=mean(differences) if differences else None)


def report(output, groups, records, model_name):
    groups = dict(groups, **{condition: {r['source_id']: r for r in records.values() if r['condition'] == condition}
                             for condition in ('image_formula', 'gold_formula')})
    metrics = {}
    for condition, rows in groups.items():
        m = score([row['scoring_input'] for row in rows.values()])
        errors = [row['score']['mean_spherical_angular_error'] for row in rows.values()]
        m['acc_at_0_1'] = sum(e is not None and e <= .1 for e in errors) / len(errors) if errors else None
        metrics[condition] = m
    comparisons = {f'{a}/{b}': paired(groups[a], groups[b]) for a, b in (
        ('image_pt', 'image_formula'), ('image_2d', 'image_formula'), ('image_formula', 'gold_formula'))}
    write_json(output / 'summary.json', dict(completed_new=len(records), metrics=metrics, paired=comparisons))
    lines = [f'# {model_name} 球面坐标转换对照', '',
             '同一组 50 个点。误差使用有效输出，准确率计入无效输出。标准二维条件不包含图像，使用数据集提供的二维标签。', '',
             '| 条件 | 有效/样本 | Pan MAE (°) | Tilt MAE (°) | 平均球面误差 (°) | Acc@0.1° | Acc@5° | Acc@10° | Acc@15° |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for name, m in metrics.items():
        if not m['count']:
            continue
        values = [CONDITIONS[name], f'{m["valid_count"]}/{m["count"]}']
        for key in ('yaw_mae', 'pitch_mae', 'mean_spherical_angular_error',
                    'acc_at_0_1', 'acc_at_5', 'acc_at_10', 'acc_at_15'):
            value = m[key]
            values.append('—' if value is None else f'{value:.1%}' if key.startswith('acc') else f'{value:.3f}')
        lines.append('| ' + ' | '.join(values) + ' |')
    lines += ['', '## 同样本误差变化', '']
    for key, value in comparisons.items():
        if not value['count']:
            continue
        a, b = (CONDITIONS[k] for k in key.split('/'))
        delta = value['mean_after_minus_before_deg']
        change = '—' if delta is None else f'{delta:+.3f}°'
        lines.append(f'- 从「{a}」到「{b}」共 {value["count"]} 对。双有效 {value["both_valid"]} 对，'
                     f'改善 {value["improved"]}，变差 {value["worse"]}，持平 {value["tied"]}。'
                     f'仅前者有效 {value["valid_only_before"]}，仅后者有效 {value["valid_only_after"]}，'
                     f'均无效 {value["both_invalid"]}。双有效样本的后者减前者平均误差为 {change}。')
    tmp = output / 'comparison.tmp'
    tmp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    tmp.replace(output / 'comparison.md')


def local_setup(dataset, baseline, remote_baseline, *, require_device=True):
    import torch
    import transformers

    from data_builder.spatial_smoke import sha

    expected, _, samples = setup(dataset, remote_baseline)
    config, rows, _ = load_run(baseline)
    if (config['files'] != expected['files'] or config['image_budget'] != expected['image_budget']
            or config['adapter'] is not None or config['model'] != str(MODEL)
            or config['max_new_tokens'] != MAX_TOKENS or config['do_sample'] is not False):
        raise ValueError('Existing Base 4B baselines must match model, dataset and image preprocessing')
    direct, xy = {}, {}
    for sample in samples:
        if sample['condition'] != 'gold_formula':
            continue
        sid = sample['source_id']
        direct[sid], xy[sid] = rows[sid], rows[sid + '-2d']
        if any(row['label'] != sample['label'] for row in (direct[sid], xy[sid])):
            raise ValueError(f'Mismatched Base 4B point label: {sid}')
    device = config['device']
    if require_device and device != ('cuda' if torch.cuda.is_available() else 'cpu'):
        raise ValueError('Use the same device as the prior Base 4B run')
    config = dict(model=str(MODEL), device=device, dtype=config['dtype'], adapter=None,
                  do_sample=False, max_new_tokens=JSON_MAX_TOKENS, image_budget=expected['image_budget'],
                  dataset=str(dataset), files=expected['files'], baseline=str(baseline),
                  remote_baseline=str(remote_baseline), threads=8, torch=torch.__version__,
                  transformers=transformers.__version__,
                  model_files={p.name: [p.stat().st_size, p.stat().st_mtime_ns]
                               for p in sorted(MODEL.iterdir()) if p.suffix in ('.safetensors', '.json')})
    baseline_config = json.loads((baseline / 'run.json').read_text())
    if baseline_config['model_files'] != config['model_files']:
        raise ValueError('Local model files changed since the Base 4B baseline')
    config['remote_baseline_config_sha256'] = sha(remote_baseline / 'run.json')
    return config, {'image_pt': direct, 'image_2d': xy}, samples


def load_records(folder, samples):
    records = {p.stem: json.loads(p.read_text()) for p in folder.glob('*.json')}
    for sample in samples:
        sid = sample['id']
        if sid in records:
            row = records[sid]
            if (any(row[k] != v for k, v in sample.items())
                    or any(row[k] != v for k, v in evaluate(sample, row['raw_output']).items())):
                raise ValueError(f'Resume record mismatch: {sid}')
    if not records.keys() <= {sample['id'] for sample in samples}:
        raise ValueError('Unexpected record IDs')
    return records


def evaluate_batches(dataset, output, groups, records, pending, infer, model_name):
    for condition in ('image_formula', 'gold_formula'):
        selected = [s for s in pending if s['condition'] == condition]
        for start in range(0, len(selected), 8):
            batch = selected[start:start + 8]
            for sample, raw in zip(batch, infer(batch, dataset), strict=True):
                row = dict(sample, **evaluate(sample, raw))
                records[sample['id']] = row
                write_json(output / 'samples' / (sample['id'] + '.json'), row)
                print(f'{len(records)}/100 {sample["id"]} valid={bool(row["score"]["valid_count"])}', flush=True)
            report(output, groups, records, model_name)


def run(dataset, baseline, output, remote_baseline=None):
    from data_builder.token_plan import prompt_key, token_plan_client

    if output.is_relative_to(dataset) or output.is_relative_to(baseline):
        raise ValueError('Write conversion results outside the dataset and baseline')
    if remote_baseline:
        config, groups, samples = local_setup(dataset, baseline, remote_baseline)
    else:
        config, groups, samples = setup(dataset, baseline)
    with lock_directory(output):
        path = output / 'run.json'
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError('Run configuration changed; choose a separate output')
        write_json(path, config)
        folder = output / 'samples'
        folder.mkdir(exist_ok=True)
        records = load_records(folder, samples)
        model_name = 'Qwen3-VL-4B-Instruct Base' if remote_baseline else 'Qwen4-Max'
        pending = [s for s in samples if s['id'] not in records]
        if pending:
            print(f'{config["model"]} conversion evaluation · resume {len(records)}/100', flush=True)
            if remote_baseline:
                infer = load_model(config['device'], config['threads'], max_new_tokens=JSON_MAX_TOKENS)
                evaluate_batches(dataset, output, groups, records, pending, infer, model_name)
            else:
                key = prompt_key()
                with token_plan_client(key, 90) as client:
                    infer = load_remote(client, key, json_mode=True)
                    evaluate_batches(dataset, output, groups, records, pending, infer, model_name)
        report(output, groups, records, model_name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = OUTPUT / 'spherical_bench_v1'
    parser.add_argument('--dataset', type=Path, default=BENCH)
    parser.add_argument('--local', action='store_true')
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    name = 'base4b' if args.local else 'qwen4-max-json'
    baseline = args.baseline or root / name
    output = args.output or root / (name + '-conversion')
    run(args.dataset.resolve(), baseline.resolve(), output.resolve(),
        remote_baseline=root / 'qwen4-max-json' if args.local else None)


if __name__ == '__main__':
    main()
