"""Compare the completed Base 4B and Qwen4-Max spherical runs."""
import argparse
import json
from collections import Counter
from pathlib import Path

from evaluation import OUTPUT, write_json
from evaluation.spherical_bench import JSON_MAX_TOKENS, JSON_RESPONSE, RELATIVE, TASKS, evaluate, summarize

TASK_NAMES = dict(zip(TASKS, ('点定位', '物体定位（初步）', '相对推理', '视角匹配')))
METRICS = (
    ('Pan MAE (°)', 'yaw_mae'), ('Tilt MAE (°)', 'pitch_mae'),
    ('平均球面误差 (°)', 'mean_spherical_angular_error'),
    ('Acc@5°', 'acc_at_5'), ('Acc@10°', 'acc_at_10'), ('Acc@15°', 'acc_at_15'),
    ('有效率', 'valid_output_rate'),
)


def load_run(root):
    config = json.loads((root / 'run.json').read_text())
    compatible = config.get('scoring_policy') == 'single_object_2d_v1'
    rows = {}
    for path in sorted((root / 'samples').glob('*.json')):
        row = json.loads(path.read_text())
        replay = evaluate(row, row['raw_output'], compatible_object_2d=compatible)
        if row['id'] != path.stem or any(row[k] != v for k, v in replay.items()):
            raise ValueError(f'Record failed score replay: {path}')
        rows[path.stem] = row
    summary = summarize(rows)
    expected = {f'{t}/pt' for t in TASKS} | {f'{t}/2d' for t in TASKS[:2]}
    if (len(rows) != 300 or summary['groups'].keys() != expected
            or any(group['count'] != 50 for group in summary['groups'].values())
            or any(summary['paired'].get(t, {}).get('count') != 50 for t in TASKS[:2])):
        raise ValueError(f'Expected 300 records and 100 pairs: {root}')
    return config, rows, summary


def fixed_outputs(rows, task, variant):
    selected = [r for r in rows.values() if r['task'] == task and r['variant'] == variant]
    keys = ('delta_pan', 'delta_tilt') if task == RELATIVE else ('pan', 'tilt')
    counts, valid = Counter(), Counter()
    for row in selected:
        prediction = row['prediction_pt'] if variant == '2d' else row['prediction']
        if prediction is not None:
            coord = tuple(prediction[key] for key in keys)
            counts[coord] += 1
            valid[coord] += bool(row['score']['valid_count'])
    top = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:3]
    return dict(total=len(selected), parsed=sum(counts.values()), unique=len(counts),
                repeated_samples=sum(c for c in counts.values() if c > 1),
                zero_count=counts[(0, 0)],
                most_common=[dict(pt=list(pt), count=n, scorable=valid[pt]) for pt, n in top])


def json_shapes(rows):
    """Count the raw response shapes before any fence handling or scoring."""
    counts = Counter()
    for row in rows.values():
        try:
            value = json.loads(row['raw_output'])
        except ValueError:
            counts['not_raw_json'] += 1
        else:
            counts['objects' if isinstance(value, dict) else 'other_json_values'] += 1
    return dict(counts)


def example(row):
    return {k: row[k] for k in ('label', 'raw_output', 'prediction', 'prediction_pt', 'score')}


def compare(base, remote):
    a, base_rows, base_metrics = load_run(base)
    b, remote_rows, remote_metrics = load_run(remote)
    json_mode = b.get('response_format') == JSON_RESPONSE
    if (a['files'] != b['files'] or a['image_budget'] != b['image_budget']
            or base_rows.keys() != remote_rows.keys()):
        raise ValueError('Runs have differing benchmark inputs or image budgets')
    if json_mode:
        if b['max_new_tokens'] != JSON_MAX_TOKENS or b['enable_thinking'] is not False:
            raise ValueError('Unexpected settings for JSON-mode Qwen4-Max')
    elif a['smoke_ids'] != b['smoke_ids'] or a['max_new_tokens'] != b['max_new_tokens']:
        raise ValueError('Runs have differing smoke samples or output budgets')
    for sid, row in base_rows.items():
        for key in ('task', 'variant', 'images', 'question', 'label', 'start', 'source_id', 'xy_label'):
            if row.get(key) != remote_rows[sid].get(key):
                raise ValueError(f'{sid} differs on {key}')
    remote_name = model_label(b)
    models = {'Base 4B': (base_rows, base_metrics), remote_name: (remote_rows, remote_metrics)}
    reports = {}
    for model, (rows, metrics) in models.items():
        reports[model] = dict(metrics, raw_json_shapes=json_shapes(rows), fixed_outputs={
            group: fixed_outputs(rows, *group.split('/')) for group in metrics['groups']})
    cases = {}
    for task in TASKS:
        candidates = [row for row in remote_rows.values() if row['task'] == task and row['variant'] == 'pt']
        worst = max(candidates, key=lambda row: (not row['score']['valid_count'],
                          row['score']['mean_spherical_angular_error'] or 0))['id']
        cases[task] = dict(id=worst, base=example(base_rows[worst]), remote=example(remote_rows[worst]))
    return dict(models=reports, examples=cases, records_per_model=300,
                remote_scoring_policy=b.get('scoring_policy', 'strict_original'),
                decode={name: {key: config[key] for key in
                              ('max_new_tokens', 'response_format', 'enable_thinking', 'temperature', 'do_sample')
                              if key in config}
                        for name, config in [('Base 4B', a), (remote_name, b)]})


def table_data(report):
    metric_rows, pair_rows, fixed_rows = [], [], []
    for group in report['models']['Base 4B']['groups']:
        task, variant = group.split('/')
        for model, data in report['models'].items():
            metric = data['groups'][group]
            row = [TASK_NAMES[task], '直接 PT' if variant == 'pt' else '二维 → PT', model, str(metric['count'])]
            for _, key in METRICS:
                value = metric[key]
                row.append('—' if value is None else f'{value:.1%}' if key.startswith(('acc_', 'valid_'))
                           else f'{value:.2f}')
            metric_rows.append(row)
            fixed = data['fixed_outputs'][group]
            modes = ' / '.join(f'({item["pt"][0]:.6g}, {item["pt"][1]:.6g}) ×{item["count"]}'
                               for item in fixed['most_common'])
            fixed_rows.append([TASK_NAMES[task], row[1], model, str(fixed['parsed']), str(fixed['unique']),
                               str(fixed['repeated_samples']), str(fixed['zero_count']), modes or '—'])
    for task in TASKS[:2]:
        for model, data in report['models'].items():
            pair = data['paired'][task]
            delta = pair['mean_control_minus_direct_deg']
            pair_rows.append([TASK_NAMES[task], model, *(str(pair[k]) for k in
                              ('both_valid', 'control', 'direct', 'tie', 'control_only', 'direct_only', 'both_invalid')),
                              f'{delta:+.2f}' if delta is not None else '—'])
    return [
        ('任务指标', ['任务', '格式', '模型', 'n', *(label for label, _ in METRICS)], metric_rows),
        ('二维与直接 PT 的配对比较', ['任务', '模型', '双有效', '二维胜', 'PT 胜', '持平',
                                 '仅二维有效', '仅 PT 有效', '均无效', '平均误差差值 2D − PT (°)'], pair_rows),
        ('重复坐标与动作', ['任务', '格式', '模型', '可提取坐标', '不同坐标', '重复输出样本',
                            '(0,0) 次数', '前三常见坐标及次数'], fixed_rows),
    ]


def model_label(config):
    if config.get('scoring_policy') == 'single_object_2d_v1':
        return 'Qwen4-Max JSON（离线重评分）'
    return 'Qwen4-Max JSON' if config.get('response_format') == JSON_RESPONSE else 'Qwen4-Max'


def write_comparison(output, report):
    output.mkdir(exist_ok=True)
    write_json(output / 'summary.json', report)
    remote_label = next(name for name in report['models'] if name != 'Base 4B')
    json_mode = report['decode'][remote_label].get('response_format') == JSON_RESPONSE
    budget = 'Base 4B 上限 64 tokens。Qwen4-Max 使用 JSON 对象模式，上限 128 tokens。' if json_mode else '两模型均使用 64 个输出 token 的上限。'
    lines = [f'# APRS Spherical Bench v1 · Base 4B / {remote_label}', '',
             f'同一组 300 条样本。{budget}误差统计使用有效输出，准确率将无效输出计作失败。物体定位仍为初步结果。', '',
             '重复统计按数值坐标精确计数。直接 PT 和相对动作包含能提取但超出合法范围的数值，二维统计使用转换成功的 PT。']
    if report['remote_scoring_policy'] == 'single_object_2d_v1':
        lines += ['', 'Qwen4-Max 二维物体定位从既有原始回复离线重评分，支持单目标 x/y、point_2d 和 point 格式。'
                  '多候选输出仍判无效，Base 4B 和其余任务沿用原评分。']
    if json_mode:
        shapes = report['models'][remote_label]['raw_json_shapes']
        lines += ['', f'Qwen4-Max 原始回复包含 {shapes.get("objects", 0)} 个 JSON 对象、'
                  f'{shapes.get("other_json_values", 0)} 个其他 JSON 值和 '
                  f'{shapes.get("not_raw_json", 0)} 条非原生 JSON 文本。']
    for title, columns, rows in table_data(report):
        lines += ['', f'## {title}', '', '| ' + ' | '.join(columns) + ' |',
                  '| ' + ' | '.join(['---'] * len(columns)) + ' |']
        lines.extend('| ' + ' | '.join(row) + ' |' for row in rows)
    lines += ['', '## 同样本失败案例', '']
    for task, case in report['examples'].items():
        lines += [f'- {TASK_NAMES[task]} · {case["id"]} · 标签 `{json.dumps(case["remote"]["label"])}`']
        for name in ('base', 'remote'):
            item = case[name]
            error = item['score']['mean_spherical_angular_error']
            outcome = f'{error:.2f}°' if error is not None else '无效'
            lines += [f'  - {name} · {outcome}', '', '        ' + json.dumps(item['raw_output'], ensure_ascii=False), '']
    (output / 'comparison.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=OUTPUT / 'spherical_bench_v1')
    parser.add_argument('--json-mode', action='store_true')
    args = parser.parse_args()
    remote_name = 'qwen4-max-json' if args.json_mode else 'qwen4-max'
    output = args.root / ('base4b_vs_qwen4_max_json' if args.json_mode else 'base4b_vs_qwen4_max')
    write_comparison(output, compare(args.root / 'base4b', args.root / remote_name))


if __name__ == '__main__':
    main()
