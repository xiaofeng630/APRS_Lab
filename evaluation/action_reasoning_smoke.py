"""Evaluate the frozen paired action-reasoning smoke set with local Base 4B."""
import argparse
import csv
import json
import math
import random
import re
import time
from pathlib import Path
from statistics import mean

from data_builder.action_reasoning_smoke import OUTPUT as DATASET, VARIANTS
from data_builder.prepare import read_jsonl
from data_builder.spatial_smoke import sha
from data_builder.teacher import lock_directory
from evaluation import OUTPUT, positive_int, write_json
from evaluation.spherical_bench import MODEL, load_model
from models.inference import IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS


def fingerprints(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob('*')) if p.is_file()}


def read_samples(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    tables = {v: read_jsonl(root / f'{v}.jsonl') for v in VARIANTS}
    if len(manifest['samples']) != 50 or any(len(t) != 50 for t in tables.values()):
        raise ValueError('Expected exactly 50 paired states')
    samples = []
    for item in manifest['samples']:
        m = json.loads((root / item['metadata']).read_text())
        scores = [c['new_fraction'] for c in m['candidates']]
        if len(scores) != 4 or int(m['answer']) != max(range(4), key=scores.__getitem__)+1:
            raise ValueError('Invalid candidate labels')
        for v in VARIANTS:
            row = tables[v][item['row']]
            question, answer = [c['value'] for c in row['conversations']]
            if answer != m['answer'] or question.count('<image>') != len(row['images']) or len(row['images']) != 1:
                raise ValueError('Invalid paired row')
            path = (root / row['images'][0]).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError('Invalid image path')
            samples.append(dict(id=item['id']+'-'+v, state_id=item['id'], variant=v,
                                images=row['images'], question=question, label=int(answer), gains=scores,
                                actions=[c['action'] for c in m['candidates']]))
    if len({s['id'] for s in samples}) != 100:
        raise ValueError('Duplicate sample IDs')
    return samples


def score(raw, label, gains):
    valid = bool(re.fullmatch(r'[1-4]', raw.strip()))
    selected = int(raw.strip()) if valid else None
    selected_gain = gains[selected-1] if valid else 0.0
    return dict(prediction=selected, valid=valid, correct=selected == label,
                selected_gain=selected_gain, optimal_gain=max(gains), regret=max(gains)-selected_gain)


def aggregate(rows):
    valid = [r for r in rows if r['valid']]
    return dict(count=len(rows), valid_count=len(valid), correct_count=sum(r['correct'] for r in rows),
                accuracy=mean(r['correct'] for r in rows), valid_output_rate=len(valid)/len(rows),
                mean_selected_gain=mean(r['selected_gain'] for r in rows), mean_regret=mean(r['regret'] for r in rows),
                valid_only_mean_selected_gain=mean(r['selected_gain'] for r in valid) if valid else None,
                valid_only_mean_regret=mean(r['regret'] for r in valid) if valid else None)


def baselines(samples):
    states = [s for s in samples if s['variant'] == 'plain']
    rng = random.Random(42)
    records = []
    for s in states:
        largest = max(range(4), key=lambda k: sum(x*x for x in s['actions'][k]))+1
        random_option = rng.randrange(1, 5)
        records.append(dict(state_id=s['state_id'], actions=s['actions'], gains=s['gains'],
                            random_option=random_option, random_seed42=score(str(random_option), s['label'], s['gains']),
                            largest_rotation_option=largest, largest_rotation=score(str(largest), s['label'], s['gains'])))
    expected_gain = mean(mean(s['gains']) for s in states)
    optimal = mean(max(s['gains']) for s in states)
    return dict(random_exact_expectation=dict(count=50, accuracy=.25, valid_output_rate=1.0,
                mean_selected_gain=expected_gain, mean_regret=optimal-expected_gain),
                random_seed42=aggregate([r['random_seed42'] for r in records]),
                largest_rotation=aggregate([r['largest_rotation'] for r in records])), records


def report(output, samples, results):
    groups = {v: aggregate([r for r in results.values() if r['variant'] == v])
              for v in VARIANTS if any(r['variant'] == v for r in results.values())}
    base, baseline_records = baselines(samples)
    pairs = []
    for s in samples:
        if s['variant'] != 'plain':
            continue
        sid = s['state_id']
        a,b = (results.get(sid+'-'+v) for v in VARIANTS)
        if a is None or b is None:
            continue
        pairs.append(dict(state_id=sid, label=s['label'], actions=s['actions'], gains=s['gains'],
                          plain={k:a[k] for k in ('prediction','valid','correct','selected_gain','regret','raw_output')},
                          candidate_fov={k:b[k] for k in ('prediction','valid','correct','selected_gain','regret','raw_output')},
                          fov_minus_plain_gain=b['selected_gain']-a['selected_gain'],
                          fov_minus_plain_regret=b['regret']-a['regret']))
    paired = dict(count=len(pairs), both_correct=sum(p['plain']['correct'] and p['candidate_fov']['correct'] for p in pairs),
                  plain_only_correct=sum(p['plain']['correct'] and not p['candidate_fov']['correct'] for p in pairs),
                  fov_only_correct=sum(not p['plain']['correct'] and p['candidate_fov']['correct'] for p in pairs),
                  neither_correct=sum(not p['plain']['correct'] and not p['candidate_fov']['correct'] for p in pairs))
    if pairs:
        paired.update(mean_fov_minus_plain_gain=mean(p['fov_minus_plain_gain'] for p in pairs),
                      mean_fov_minus_plain_regret=mean(p['fov_minus_plain_regret'] for p in pairs))
    summary = dict(completed=len(results), expected=100, groups=groups, baselines=base, paired=paired,
                   scoring='Strict whitespace-trimmed single digit 1–4; invalid outputs fail accuracy and receive zero gain. Regret = optimal new fraction minus selected new fraction. Valid-only means also supplied.',
                   baseline_protocol='50 unique states; identical baseline choices for both image variants. Uniform random exact expectation plus seed42 realization. Largest rotation uses delta_pan²+delta_tilt², ties lowest option number.')
    write_json(output / 'summary.json', summary)
    write_json(output / 'paired_results.json', pairs)
    write_json(output / 'baseline_results.json', baseline_records)
    fields=['state_id','label','plain_prediction','fov_prediction','plain_valid','fov_valid','plain_correct','fov_correct','plain_gain','fov_gain','plain_regret','fov_regret','fov_minus_plain_gain','plain_raw','fov_raw']
    with (output / 'paired_results.csv').open('w', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for p in pairs:
            a,b=p['plain'],p['candidate_fov']
            writer.writerow(dict(zip(fields,[p['state_id'],p['label'],a['prediction'],b['prediction'],a['valid'],b['valid'],a['correct'],b['correct'],a['selected_gain'],b['selected_gain'],a['regret'],b['regret'],p['fov_minus_plain_gain'],a['raw_output'],b['raw_output']])))
    lines = ["# APRS Action Reasoning Smoke v1 · Qwen3-VL-4B-Instruct Base", "",
             f"完成 {len(results)}/100 条，配对 {len(pairs)}/50 组。", "",
             "复用项目本地 Base 加载与图像预处理；BF16、贪心解码、64新token、每批2条（以run.json为准）。",
             "先完成4条烟测并要求4条均返回有效编号，再继续其余96条；烟测记录计入正式100条，不重复推理。", ""]
    for name, metrics in [*groups.items(), *base.items()]:
        lines.append(f"- {name}: 准确率 {metrics['accuracy']:.2%}；有效输出率 {metrics['valid_output_rate']:.2%}；"
                     f"平均所选新观测比例 {metrics['mean_selected_gain']:.4f}；平均最优差距 {metrics['mean_regret']:.4f}。")
    lines += ["", "新观测比例使用数据集球面面积加权标签。最优差距=最优动作新观测比例−所选动作新观测比例，越低越好。",
              "仅接受去除首尾空白后的单个编号1–4；无效输出准确率记失败，所选比例记0，同时另存仅有效输出的均值。",
              "随机精确期望是每个候选均匀1/4概率的解析均值；seed42结果为50组独立状态各抽一次，同一选择用于两种输入。",
              "最大幅度按 delta_pan²+delta_tilt² 排序，并列取最小选项编号，不参考标签。两个基线在两版输入上的成绩相同。", "",
              "配对结果：" + json.dumps(paired, ensure_ascii=False), "",
              "最大幅度基线在此集合上很强，说明存在幅度线索；不能仅据本集合准确率判断模型掌握了历史球面覆盖推理。",
              "原始回复与逐条评分见 samples/；逐状态对比见 paired_results.json/csv；基线逐状态结果见 baseline_results.json。",
              "run.json 记录全部数据文件与模型权重指纹；integrity.json 记录评测前后数据内容核验。"]
    (output / 'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return summary


def run(args):
    import torch
    import transformers
    root, output = args.dataset.resolve(), args.output.resolve()
    if output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError('Keep results separate from dataset')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this local BF16 run')
    samples = read_samples(root)
    smoke = [s for s in samples if s['state_id'] in ('action-reasoning-003','action-reasoning-004')]
    config = dict(model=str(MODEL), adapter=None, dataset=str(root), files=fingerprints(root),
                  model_files={p.name:sha(p) for p in sorted(MODEL.iterdir()) if p.suffix in ('.json','.safetensors')},
                  device='cuda', gpu=torch.cuda.get_device_name(0), dtype='bfloat16', do_sample=False,
                  max_new_tokens=64, batch_size=args.batch_size, threads=8, image_budget=[IMAGE_MIN_PIXELS,IMAGE_MAX_PIXELS],
                  torch=torch.__version__, transformers=transformers.__version__, smoke_ids=[s['id'] for s in smoke],
                  parser='strict_single_option_v1', random_seed=42)
    with lock_directory(output):
        path=output/'run.json'
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError('Run config changed; use new output directory')
        write_json(path,config)
        folder=output/'samples';folder.mkdir(exist_ok=True)
        results={p.stem:json.loads(p.read_text()) for p in folder.glob('*.json')}
        if not results.keys() <= {s['id'] for s in samples}:
            raise ValueError('Unexpected saved records')
        for s in samples:
            if s['id'] in results:
                saved=results[s['id']]
                if any(saved[k]!=v for k,v in s.items()) or any(saved[k]!=v for k,v in score(saved['raw_output'],s['label'],s['gains']).items()):
                    raise ValueError('Saved record mismatch')
        infer=None
        phases=[smoke] if args.smoke_only else [smoke,[s for s in samples if s not in smoke]]
        for phase_index,phase in enumerate(phases):
            pending=[s for s in phase if s['id'] not in results]
            for i in range(0,len(pending),args.batch_size):
                batch=pending[i:i+args.batch_size]
                if infer is None:
                    infer=load_model('cuda',8)
                start=time.monotonic()
                replies=infer(batch,root)
                seconds=time.monotonic()-start
                for s,raw in zip(batch,replies,strict=True):
                    result=dict(s,raw_output=raw,**score(raw,s['label'],s['gains']),batch_elapsed_seconds=seconds)
                    write_json(folder/(s['id']+'.json'),result);results[s['id']]=result
                    print(f"{len(results)}/100 {s['id']} raw={raw!r} correct={result['correct']}",flush=True)
                report(output,samples,results)
            if phase_index==0:
                smoke_rows=[results[s['id']] for s in smoke]
                if len(smoke_rows)!=4 or not all(r['valid'] for r in smoke_rows):
                    raise RuntimeError('Smoke failed: require all four valid option outputs before formal evaluation')
                for s in smoke:
                    if not score(str(s['label']),s['label'],s['gains'])['correct']:
                        raise RuntimeError('Scoring self-check failed')
                write_json(output/'smoke.json',dict(passed=True,ids=[s['id'] for s in smoke],**aggregate(smoke_rows)))
                print('Smoke passed: 4/4 valid; image processing and scoring verified.',flush=True)
        summary=report(output,samples,results)
        if fingerprints(root)!=config['files']:
            raise RuntimeError('Dataset changed during evaluation')
        write_json(output/'integrity.json',dict(dataset_unchanged=True,files_checked=len(config['files']),completed=len(results)))
        print(json.dumps(summary,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=DATASET)
    p.add_argument('--output',type=Path,default=OUTPUT/'action_reasoning_smoke_v1/base4b')
    p.add_argument('--batch-size',type=positive_int,default=2)
    p.add_argument('--smoke-only',action='store_true')
    run(p.parse_args())

if __name__=='__main__':
    main()
