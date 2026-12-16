"""Offline rescoring of single-object 2D predictions from Qwen4-Max JSON."""
import argparse
from pathlib import Path

from evaluation import OUTPUT, write_json
from evaluation.compare_spherical_bench import compare, load_run, write_comparison
from evaluation.spherical_bench import JSON_RESPONSE, TASKS, evaluate, save_result_table


def rescore(root):
    source = root / 'qwen4-max-json'
    config, original, before = load_run(source)
    if config.get('response_format') != JSON_RESPONSE or config.get('scoring_policy'):
        raise ValueError('Expected the unmodified Qwen4-Max JSON run')
    output = root / 'qwen4-max-json-rescored'
    records = output / 'samples'
    records.mkdir(parents=True, exist_ok=False)
    rescored = {}
    recovered, still_invalid = [], []
    for sid, row in original.items():
        result = dict(row)
        if row['task'] == TASKS[1] and row['variant'] == '2d':
            result.update(evaluate(row, row['raw_output'], compatible_object_2d=True))
            if not result['score']['valid_count']:
                still_invalid.append(sid)
            elif not row['score']['valid_count']:
                recovered.append(sid)
        rescored[sid] = result
        write_json(records / f'{sid}.json', result)
    write_json(output / 'run.json', dict(config, scoring_policy='single_object_2d_v1',
                                         rescored_from=str(source.resolve()), api_requests=0))
    save_result_table(output, rescored, 'Qwen4-Max JSON · 离线重评分')
    _, _, after = load_run(output)
    group = f'{TASKS[1]}/2d'
    write_json(output / 'rescoring.json', dict(task=group, before=before['groups'][group],
               after=after['groups'][group], recovered=recovered, still_invalid=still_invalid))
    report = output / 'comparison.md'
    with report.open('a', encoding='utf-8') as stream:
        stream.write('\n## 离线修正范围\n\n'
                     '只重评分二维物体定位。接受一个 x/y 对象，或含一个 point/point_2d 坐标对的对象。'
                     '也接受只包含一个对象的数组。候选多于一个、字段歧义或越界坐标均判无效。\n\n'
                     f'原始有效 {before["groups"][group]["valid_count"]}/50，'
                     f'修正后有效 {after["groups"][group]["valid_count"]}/50。'
                     f'仍无效的样本为 {", ".join(still_invalid) or "无"}。\n')
    write_comparison(root / 'base4b_vs_qwen4_max_json_rescored', compare(root / 'base4b', output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=OUTPUT / 'spherical_bench_v1')
    rescore(parser.parse_args().root)


if __name__ == '__main__':
    main()
