"""Compare the four point-localization conditions across Base 4B and Qwen4-Max."""
import argparse
import json
from pathlib import Path

from evaluation import OUTPUT, write_json
from evaluation.spherical_bench import BENCH
from evaluation.spherical_conversion import CONDITIONS, load_records, local_setup, paired, setup


def completed_run(folder, samples, expected_config):
    actual = json.loads((folder / 'run.json').read_text())
    if actual != expected_config:
        raise ValueError(f'Run settings differ: {folder}')
    records = load_records(folder / 'samples', samples)
    if len(records) != 100:
        raise ValueError(f'Incomplete conversion run: {folder}')
    return records, json.loads((folder / 'summary.json').read_text())


def compare(root, dataset):
    remote_config, remote_groups, samples = setup(dataset, root / 'qwen4-max-json')
    local_config, local_groups, local_samples = local_setup(dataset, root / 'base4b', root / 'qwen4-max-json', require_device=False)
    if samples != local_samples:
        raise ValueError('The formula experiment inputs differ')
    remote, remote_summary = completed_run(root / 'qwen4-max-json-conversion', samples, remote_config)
    local, local_summary = completed_run(root / 'base4b-conversion', samples, local_config)
    for name in ('image_pt', 'image_2d'):
        if remote_groups[name].keys() != local_groups[name].keys():
            raise ValueError(f'Baseline sample IDs differ for {name}')
        for sid, row in local_groups[name].items():
            other = remote_groups[name][sid]
            keys = ('id', 'task', 'variant', 'images', 'question', 'label', 'start', 'xy_label', 'source_id')
            if any(row.get(key) != other.get(key) for key in keys):
                raise ValueError(f'Baseline inputs differ for {sid}')
    for name in ('image_formula', 'gold_formula'):
        for group, records in ((local_groups, local), (remote_groups, remote)):
            group[name] = {r['source_id']: r for r in records.values() if r['condition'] == name}
    comparisons = {name: paired(local_groups[name], remote_groups[name]) for name in CONDITIONS}
    summaries = {'Base 4B': local_summary, 'Qwen4-Max': remote_summary}
    output = root / 'base4b_vs_qwen4_max_conversion'
    output.mkdir(exist_ok=True)
    write_json(output / 'summary.json', dict(models=summaries, paired_base_to_qwen4=comparisons,
               settings=dict(base_new_max_tokens=128, base_original_max_tokens=64, qwen4_max_tokens=128)))
    lines = ['# Base 4B 与 Qwen4-Max 球面坐标转换对照', '',
             '四种条件均使用同一组 50 个点。误差只统计有效输出，准确率将无效输出计为失败。',
             '两组公式条件都使用 128-token 上限。Base 4B 的两组历史基线上限为 64 tokens。'
             'Base 4B 采用本地贪心解码并按相同 JSON 规则解析，Qwen4-Max 同时使用服务端 JSON 模式。', '',
             '| 条件 | 模型 | 有效/样本 | Pan MAE (°) | Tilt MAE (°) | 平均球面误差 (°) | Acc@0.1° | Acc@5° | Acc@10° | Acc@15° |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for name, title in CONDITIONS.items():
        for model, summary in summaries.items():
            m = summary['metrics'][name]
            values = [title, model, f'{m["valid_count"]}/{m["count"]}']
            for key in ('yaw_mae', 'pitch_mae', 'mean_spherical_angular_error',
                        'acc_at_0_1', 'acc_at_5', 'acc_at_10', 'acc_at_15'):
                v = m[key]
                values.append('—' if v is None else f'{v:.1%}' if key.startswith('acc') else f'{v:.3f}')
            lines.append('| ' + ' | '.join(values) + ' |')
    lines += ['', '## 按样本比较两个模型', '']
    for name, value in comparisons.items():
        delta = value['mean_after_minus_before_deg']
        change = '—' if delta is None else f'{delta:+.3f}°'
        lines.append(f'- {CONDITIONS[name]} · 双有效 {value["both_valid"]}/50，'
                     f'Qwen4-Max 误差较低 {value["improved"]}，Base 4B 较低 {value["worse"]}，'
                     f'持平 {value["tied"]}。仅 Base 有效 {value["valid_only_before"]}，'
                     f'仅 Qwen4-Max 有效 {value["valid_only_after"]}，均无效 {value["both_invalid"]}。'
                     f'双有效样本平均 Qwen4-Max 减 Base 误差 {change}。')
    (output / 'comparison.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=OUTPUT / 'spherical_bench_v1')
    parser.add_argument('--dataset', type=Path, default=BENCH)
    args = parser.parse_args()
    compare(args.root.resolve(), args.dataset.resolve())


if __name__ == '__main__':
    main()
