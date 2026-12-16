"""Evaluate all 300 v2 inputs with the frozen v1 Base 4B inference settings."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import time

from data_builder.action_reasoning_smoke import VARIANTS
from data_builder.action_reasoning_v2 import OUTPUT as DATASET, TASKS
from data_builder.prepare import read_jsonl
from data_builder.spatial_smoke import sha
from data_builder.teacher import lock_directory
from data_builder.validate_action_reasoning_v2 import check_pair
from evaluation import OUTPUT, write_json
from evaluation.action_reasoning_smoke import aggregate, fingerprints, score
from evaluation.spherical_bench import MODEL, load_model
from models.inference import IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS

V1_RUN = OUTPUT/'action_reasoning_smoke_v1/base4b/run.json'
SETTINGS = ('model', 'adapter', 'model_files', 'device', 'gpu', 'dtype', 'do_sample',
            'max_new_tokens', 'batch_size', 'threads', 'image_budget', 'torch',
            'transformers', 'parser', 'random_seed')


def read_samples(root):
    manifest = json.loads((root/'manifest.json').read_text())
    tables = {v:read_jsonl(root/f'{v}.jsonl') for v in VARIANTS}
    items = manifest['samples']
    if (len(items)!=150 or len({s['id'] for s in items})!=150
            or sorted(s['row'] for s in items)!=list(range(150))
            or Counter(s['task'] for s in items)!={TASKS[0]:50,TASKS[1]:100}
            or any(len(rows)!=150 for rows in tables.values())):
        raise ValueError('Expected 50 direction states and 100 history states')
    metas, samples = {}, []
    for item in items:
        m = json.loads((root/item['metadata']).read_text())
        metas[m['id']] = m
        gains = [c['new_fraction'] for c in m['candidates']]
        if m['id']!=item['id'] or m['task']!=item['task'] or m['pair_id']!=item['pair_id']:
            raise ValueError('Manifest/metadata mismatch')
        if (len(gains)!=4 or int(m['answer'])!=max(range(4),key=gains.__getitem__)+1
                or sorted(gains)[-1]-sorted(gains)[-2]<.15):
            raise ValueError('Invalid label or ambiguous winner')
        for v in VARIANTS:
            row = tables[v][item['row']]
            question,answer = [c['value'] for c in row['conversations']]
            expected_image = m['egosphere'] if v=='plain' else m['candidate_fov']
            if (row['images']!=[expected_image] or question.count('<image>')!=1
                    or answer!=m['answer'] or question!=m['questions'][v]):
                raise ValueError('Input row mismatch')
            path = (root/expected_image).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError('Invalid image path')
            samples.append(dict(id=m['id']+'-'+v, state_id=m['id'], task=m['task'],
                                pair_id=m['pair_id'], variant=v, images=row['images'], question=question,
                                label=int(answer), gains=gains, actions=[c['action'] for c in m['candidates']]))
    pairs = json.loads((root/'pairs.json').read_text())
    if len(pairs)!=50 or len({p['id'] for p in pairs})!=50:
        raise ValueError('Expected 50 history pairs')
    covered = []
    for pair in pairs:
        a,b = [metas[s] for s in pair['states']]
        check_pair(a,b)
        if a['task']!=TASKS[1] or b['task']!=TASKS[1] or a['pair_id']!=pair['id']:
            raise ValueError('Invalid history pair')
        covered.extend(pair['states'])
    if len(set(covered))!=100 or set(covered)!={s['id'] for s in items if s['task']==TASKS[1]}:
        raise ValueError('Incomplete or duplicate history pairing')
    return samples,pairs


def pair_score(a,b):
    """A decision change requires two valid actions, never invalid-to-valid text."""
    if a['label']==b['label'] or a['actions']!=b['actions']:
        raise ValueError('History pair must share candidate actions and have different gold labels')
    valid = a['valid'] and b['valid']
    changed = valid and a['prediction']!=b['prediction']
    both_correct = a['correct'] and b['correct']
    return dict(both_valid=valid, decision_changed=changed, both_correct=both_correct,
                correct_decision_changed=changed and both_correct)


def pair_summary(rows):
    n = len(rows)
    changed = sum(r['decision_changed'] for r in rows)
    correct_changes = sum(r['correct_decision_changed'] for r in rows)
    return dict(count=n, both_valid_count=sum(r['both_valid'] for r in rows),
                both_correct_count=sum(r['both_correct'] for r in rows), changed_count=changed,
                correct_change_count=correct_changes,
                paired_accuracy=sum(r['both_correct'] for r in rows)/n,
                decision_change_rate=changed/n, correct_decision_change_rate=correct_changes/n,
                correct_among_changed_rate=correct_changes/changed if changed else None)


def save_csv(path,rows):
    if not rows:
        return
    with path.open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(output,samples,pairs,results,*,model_name='Qwen3-VL-4B-Instruct Base',inference_description=None,
           smoke_description='8条烟测覆盖两类任务和两个标注条件，包含一对完整历史对照；全部有效才进入正式阶段，烟测计入300条、不重复推理。'):
    groups = {}
    for task in TASKS:
        for variant in VARIANTS:
            rows = [r for r in results.values() if r['task']==task and r['variant']==variant]
            if rows:
                groups[task+'/'+variant] = aggregate(rows)
    paired_rows = []
    detail_keys = ('id','label','prediction','valid','correct','selected_gain','optimal_gain','regret','raw_output')
    for pair in pairs:
        for variant in VARIANTS:
            a,b = [results.get(s+'-'+variant) for s in pair['states']]
            if a is None or b is None:
                continue
            paired_rows.append(dict(pair_id=pair['id'],variant=variant,
                                    a={k:a[k] for k in detail_keys},b={k:b[k] for k in detail_keys},
                                    **pair_score(a,b)))
    paired_metrics = {v:pair_summary([r for r in paired_rows if r['variant']==v])
                      for v in VARIANTS if any(r['variant']==v for r in paired_rows)}
    annotations = []
    for s in samples:
        if s['variant']!='plain':
            continue
        a,b = [results.get(s['state_id']+'-'+v) for v in VARIANTS]
        if a is not None and b is not None:
            annotations.append(dict(state_id=s['state_id'],task=s['task'],label=s['label'],
                plain_prediction=a['prediction'],fov_prediction=b['prediction'],
                plain_correct=a['correct'],fov_correct=b['correct'],
                fov_minus_plain_gain=b['selected_gain']-a['selected_gain']))
    summary = dict(completed=len(results),expected=300,groups=groups,history_pairs=paired_metrics,
        scoring='Same as v1: strict trimmed single digit 1–4; invalid outputs fail accuracy and receive zero selected gain. Regret = optimal gain minus selected gain. Valid-only means are also reported.',
        pair_protocol='Per variant, denominator is all 50 history pairs. Decision changes require both outputs valid and different choices. Correct change / all pairs equals paired accuracy because every gold pair flips. Correct change / changed pairs is additionally reported as correct_among_changed_rate.',
        annotation_comparison={t:dict(pairs=len([r for r in annotations if r['task']==t]),
            fov_only_correct=sum(r['fov_correct'] and not r['plain_correct'] for r in annotations if r['task']==t),
            plain_only_correct=sum(r['plain_correct'] and not r['fov_correct'] for r in annotations if r['task']==t))
            for t in TASKS})
    write_json(output/'summary.json',summary)
    write_json(output/'history_pairs.json',paired_rows)
    write_json(output/'annotation_pairs.json',annotations)
    save_csv(output/'annotation_pairs.csv',annotations)
    flat_pairs = []
    for p in paired_rows:
        row = {k:v for k,v in p.items() if k not in ('a','b')}
        for side in ('a','b'):
            row.update({side+'_'+k:v for k,v in p[side].items()})
        flat_pairs.append(row)
    save_csv(output/'history_pairs.csv',flat_pairs)
    sample_rows = []
    for s in samples:
        if s['id'] in results:
            r = results[s['id']]
            sample_rows.append({k:r[k] for k in ('id','state_id','task','pair_id','variant','label','prediction','valid','correct','selected_gain','optimal_gain','regret','raw_output')})
    save_csv(output/'sample_scores.csv',sample_rows)
    lines = [f'# APRS Action Reasoning Smoke v2 · {model_name}','',
             f'完成 {len(results)}/300 条；历史对照每个标注条件应包含50对。','',
             inference_description or '与v1相同：原始Base、无Adapter、CUDA BF16、贪心解码、64新token、batch=2、8线程，图像预算65536–737280像素；按run.json核对v1权重指纹与推理配置。',
             smoke_description,'']
    for name,m in groups.items():
        lines.append(f"- {name}（{m['count']}条）：准确率 {m['accuracy']:.2%}；有效输出率 {m['valid_output_rate']:.2%}；平均新观测比例 {m['mean_selected_gain']:.4f}；最优收益差距 {m['mean_regret']:.4f}。")
    lines += ['','新观测比例来自数据集球面面积加权标签；最优收益差距=最优新观测比例−所选比例，越低越好。',
              '沿用v1严格编号解析，无效输出计失败、所选收益0，同时报告有效输出均值。','']
    for variant,m in paired_metrics.items():
        conditional = '未定义（没有有效改变）' if m['correct_among_changed_rate'] is None else f"{m['correct_among_changed_rate']:.2%}"
        lines.append(f"- 历史对照 {variant}：成对正确 {m['both_correct_count']}/{m['count']}（{m['paired_accuracy']:.2%}）；决策改变 {m['changed_count']}/{m['count']}（{m['decision_change_rate']:.2%}）；正确改变/全部对 {m['correct_change_count']}/{m['count']}（{m['correct_decision_change_rate']:.2%}）；正确改变/已改变对 {conditional}。")
    lines += ['','决策改变要求两条均为有效选项，且选项不同；配对中的候选顺序完全一致，因此选项变化就是动作变化。',
              '本数据所有标准答案逐对翻转，所以成对正确率与“正确改变/全部对”相等，并非两个独立证据。',
              '结果来自50对、共享文字上下文及保留全景池的小型诊断集，不据此推断新场景泛化。','',
              '原始回复及逐条评分：samples/*.json、sample_scores.csv；历史配对明细：history_pairs.json/csv；标注条件逐状态对照：annotation_pairs.json/csv。',
              'run.json保存模型、数据及参考运行配置指纹；integrity.json记录完整数据集前后内容核验。未修改数据集、未训练。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return summary


def run(args):
    import torch
    import transformers
    root,output = args.dataset.resolve(),args.output.resolve()
    if output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError('Results must be separate from dataset')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required to match v1')
    baseline = json.loads(args.v1_run.read_text())
    expected = dict(model=str(MODEL),adapter=None,device='cuda',gpu=torch.cuda.get_device_name(0),
        dtype='bfloat16',do_sample=False,max_new_tokens=64,batch_size=2,threads=8,
        image_budget=[IMAGE_MIN_PIXELS,IMAGE_MAX_PIXELS],torch=torch.__version__,transformers=transformers.__version__,
        parser='strict_single_option_v1',random_seed=42,
        model_files={p.name:sha(p) for p in sorted(MODEL.iterdir()) if p.suffix in ('.json','.safetensors')})
    for key in SETTINGS:
        if baseline[key]!=expected[key]:
            raise ValueError(f'v1 inference setting changed: {key}')
    samples,pairs = read_samples(root)
    direction_states = [s['state_id'] for s in samples if s['task']==TASKS[0] and s['variant']=='plain'][:2]
    smoke_states = set(direction_states+pairs[0]['states'])
    smoke = [s for s in samples if s['state_id'] in smoke_states]
    if len(smoke)!=8:
        raise ValueError('Expected exactly eight smoke inputs')
    config = dict(expected,dataset=str(root),files=fingerprints(root),
        v1_run=str(args.v1_run.resolve()),v1_run_sha256=sha(args.v1_run),v1_settings_match=True,
        smoke_ids=[s['id'] for s in smoke],pair_scoring='valid_changes_and_two_correct_v1')
    with lock_directory(output):
        path = output/'run.json'
        if path.exists() and json.loads(path.read_text())!=config:
            raise ValueError('Run configuration changed; use new output directory')
        write_json(path,config)
        folder = output/'samples'
        folder.mkdir(exist_ok=True)
        results = {p.stem:json.loads(p.read_text()) for p in folder.glob('*.json')}
        if not results.keys()<={s['id'] for s in samples}:
            raise ValueError('Unexpected saved sample IDs')
        for s in samples:
            if s['id'] in results:
                saved = results[s['id']]
                if any(saved[k]!=v for k,v in s.items()) or any(saved[k]!=v for k,v in score(saved['raw_output'],s['label'],s['gains']).items()):
                    raise ValueError('Saved result failed scoring replay')
        phases = [smoke] if args.smoke_only else [smoke,[s for s in samples if s['state_id'] not in smoke_states]]
        infer = None
        for phase_index,phase in enumerate(phases):
            pending = [s for s in phase if s['id'] not in results]
            for i in range(0,len(pending),config['batch_size']):
                batch = pending[i:i+config['batch_size']]
                if infer is None:
                    infer = load_model(config['device'],config['threads'],max_new_tokens=config['max_new_tokens'])
                start = time.monotonic()
                outputs = infer(batch,root)
                seconds = time.monotonic()-start
                for s,raw in zip(batch,outputs,strict=True):
                    row = dict(s,raw_output=raw,**score(raw,s['label'],s['gains']),batch_elapsed_seconds=seconds)
                    write_json(folder/(s['id']+'.json'),row)
                    results[s['id']] = row
                    print(f"{len(results)}/300 {s['task']}/{s['variant']} {s['id']} raw={raw!r} correct={row['correct']}",flush=True)
                report(output,samples,pairs,results)
            if phase_index==0:
                smoke_rows = [results[s['id']] for s in smoke]
                if not all(r['valid'] for r in smoke_rows):
                    raise RuntimeError('Smoke failed: require all 8 replies valid before formal evaluation')
                for s in smoke:
                    if not score(str(s['label']),s['label'],s['gains'])['correct']:
                        raise RuntimeError('Scoring self-check failed')
                write_json(output/'smoke.json',dict(passed=True,ids=config['smoke_ids'],**aggregate(smoke_rows)))
                print('Smoke passed: 8/8 valid; both tasks/variants and a full history pair covered.',flush=True)
        summary = report(output,samples,pairs,results)
        if fingerprints(root)!=config['files']:
            raise RuntimeError('Dataset changed during evaluation')
        write_json(output/'integrity.json',dict(dataset_unchanged=True,files_checked=len(config['files']),
            completed=len(results),v1_inference_settings_match=True))
        print(json.dumps(summary,indent=2),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=DATASET)
    p.add_argument('--output',type=Path,default=OUTPUT/'action_reasoning_smoke_v2/base4b')
    p.add_argument('--v1-run',type=Path,default=V1_RUN)
    p.add_argument('--smoke-only',action='store_true')
    run(p.parse_args())

if __name__=='__main__':
    main()
