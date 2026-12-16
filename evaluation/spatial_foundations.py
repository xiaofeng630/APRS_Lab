"""Evaluate the frozen binary spatial diagnostics with the two prior backends."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import time

from data_builder.prepare import read_jsonl
from data_builder.spatial_foundations import OUTPUT as DATASET, TASKS
from data_builder.spatial_smoke import sha
from data_builder.teacher import lock_directory
from data_builder.token_plan import BASE_URL, MODEL as REMOTE_MODEL, token_plan_client
from evaluation import OUTPUT, write_json
from evaluation.action_reasoning_smoke import fingerprints
from evaluation.action_reasoning_v2 import SETTINGS, pair_summary, save_csv
from evaluation.spherical_bench import MODEL, load_model, load_remote
from models.client import load_api_key
from models.inference import IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS

ROOT = OUTPUT/'spatial_foundations_smoke_v1'
PREVIOUS = OUTPUT/'action_reasoning_smoke_v2'
PARSER = 'strict_binary_option_v1'


def score(raw,label):
    valid=bool(re.fullmatch('[12]',raw.strip()))
    prediction=int(raw.strip()) if valid else None
    return dict(prediction=prediction,valid=valid,correct=prediction==label)


def read_samples(root):
    manifest=json.loads((root/'manifest.json').read_text())
    items=manifest['samples']
    tables={t:read_jsonl(root/f'{t}.jsonl') for t in TASKS}
    if (len(items)!=100 or len({s['id'] for s in items})!=100 or
        Counter(s['task'] for s in items)!=dict.fromkeys(TASKS,50) or any(len(t)!=50 for t in tables.values())):
        raise ValueError('Expected 100 inputs, 50 per task')
    samples=[]
    metas={}
    for item in items:
        m=json.loads((root/item['metadata']).read_text())
        row=tables[item['task']][item['row']]
        if (m['id']!=item['id'] or m['task']!=item['task'] or m['pair_id']!=item['pair_id'] or
            row!={'images':[m['region_image']],'conversations':[{'from':'human','value':m['question']},{'from':'gpt','value':m['answer']}]}):
            raise ValueError('Input metadata mismatch')
        path=(root/m['region_image']).resolve()
        if not path.is_relative_to(root) or not path.is_file() or m['question'].count('<image>')!=1 or m['answer'] not in ('1','2'):
            raise ValueError('Invalid image, prompt or binary label')
        regions=[dict(name=r['name'],bbox=r['bbox']) for r in m['regions']]
        if m['task']==TASKS[0]:
            r=m['regions'][0]
            if (m['answer']=='1' and r['observed_fraction']<.99) or (m['answer']=='2' and r['unobserved_fraction']<.99):
                raise ValueError('Ambiguous observation label')
        else:
            areas=[r['unobserved_area_sr'] for r in m['regions']]
            if len(areas)!=2 or str(max(range(2),key=areas.__getitem__)+1)!=m['answer']:
                raise ValueError('Comparison label mismatch')
        sample=dict(id=m['id'],task=m['task'],pair_id=m['pair_id'],source_state_id=m['source_state_id'],
                    question=m['question'],images=row['images'],label=int(m['answer']),regions=regions)
        samples.append(sample)
        metas[m['id']]=m
    pairs=json.loads((root/'matched_contexts.json').read_text())
    if len(pairs)!=50 or len({p['id'] for p in pairs})!=50 or Counter(p['task'] for p in pairs)!=dict.fromkeys(TASKS,25):
        raise ValueError('Expected 25 matched history pairs per task')
    covered=[]
    for p in pairs:
        a,b=[metas[s] for s in p['states']]
        if (a['pair_id']!=b['pair_id'] or a['pair_id']!=p['id'] or a['task']!=b['task'] or a['task']!=p['task']
                or a['question']!=b['question'] or a['answer']==b['answer'] or a['source']!=b['source']
                or a['initial_yaw']!=b['initial_yaw'] or a['current_pose']!=b['current_pose']
                or [(r['name'],r['bbox']) for r in a['regions']]!=[(r['name'],r['bbox']) for r in b['regions']]):
            raise ValueError('Matched history invariant failed')
        covered.extend(p['states'])
    if len(set(covered))!=100 or set(covered)!=set(metas):
        raise ValueError('Incomplete matched histories')
    return samples,pairs


def load_records(folder,samples,complete=False):
    records={p.stem:json.loads(p.read_text()) for p in folder.glob('*.json')}
    ids={s['id'] for s in samples}
    if not records.keys()<=ids or (complete and records.keys()!=ids):
        raise ValueError('Unexpected or incomplete saved records')
    for s in samples:
        if s['id'] in records:
            r=records[s['id']]
            if any(r[k]!=v for k,v in s.items()) or any(r[k]!=v for k,v in score(r['raw_output'],s['label']).items()):
                raise ValueError('Saved input or scoring mismatch: '+s['id'])
    return records


def aggregate(rows):
    n=len(rows)
    counts=Counter(str(r['prediction']) if r['valid'] else 'invalid' for r in rows)
    return dict(count=n,valid_count=sum(r['valid'] for r in rows),correct_count=sum(r['correct'] for r in rows),
        accuracy=sum(r['correct'] for r in rows)/n,valid_output_rate=sum(r['valid'] for r in rows)/n,
        answer_counts={k:counts[k] for k in ('1','2','invalid')},answer_proportions={k:counts[k]/n for k in ('1','2','invalid')},
        gold_counts={str(k):sum(r['label']==k for r in rows) for k in (1,2)})


def pair_score(a,b):
    if a['label']==b['label'] or a['regions']!=b['regions'] or a['question']!=b['question']:
        raise ValueError('Matched geometry/question or flipped labels differ')
    both_valid=a['valid'] and b['valid']
    changed=both_valid and a['prediction']!=b['prediction']
    correct=a['correct'] and b['correct']
    return dict(both_valid=both_valid,decision_changed=changed,both_correct=correct,correct_decision_changed=changed and correct)


def summarize(records,pairs):
    groups={}
    values=list(records.values())
    for task,rows in [('all',values),*[(t,[r for r in values if r['task']==t]) for t in TASKS]]:
        if rows: groups[task]=aggregate(rows)
    paired=[]
    keys=('id','label','prediction','valid','correct','raw_output')
    for p in pairs:
        a,b=[records.get(sid) for sid in p['states']]
        if a is not None and b is not None:
            paired.append(dict(pair_id=p['id'],task=p['task'],a={k:a[k] for k in keys},b={k:b[k] for k in keys},**pair_score(a,b)))
    metrics={t:pair_summary([r for r in paired if r['task']==t]) for t in TASKS if any(r['task']==t for r in paired)}
    return dict(completed=len(records),expected=100,groups=groups,history_pairs=metrics,
        scoring='Strict trimmed single digit 1 or 2. All other outputs invalid and accuracy failures.',
        pair_protocol='25 matched history pairs per task. Both replies must be correct for pair accuracy. Changes require two valid different choices. Gold labels flip, so correct-change/all-pairs equals paired accuracy.'),paired


def report(output,records,pairs,backend):
    summary,paired=summarize(records,pairs)
    write_json(output/'summary.json',summary)
    write_json(output/'history_pairs.json',paired)
    save_csv(output/'sample_scores.csv',[{k:r[k] for k in ('id','task','pair_id','label','prediction','valid','correct','raw_output')} for r in records.values()])
    flat=[]
    for p in paired:
        row={k:v for k,v in p.items() if k not in ('a','b')}
        row.update({side+'_'+k:v for side in ('a','b') for k,v in p[side].items()})
        flat.append(row)
    save_csv(output/'history_pairs.csv',flat)
    lines=[f'# APRS Spatial Foundations Smoke v1 · {backend}','',f"完成 {len(records)}/100 条。",'',
        'Base沿用本地BF16、贪心、64新token、batch=2、8线程；Qwen4-Max沿用Token Plan非思考、temperature=0、64输出token、并发4。图像预算均为65536–737280像素。',
        '两模型均先跑同8条烟测（每任务两对完整历史），全部有效后继续92条。问题和数据不改，按原题只接受单个编号1或2。','']
    for task,m in summary['groups'].items():
        lines.append(f"- {task}：n={m['count']}，准确率 {m['accuracy']:.2%}；有效率 {m['valid_output_rate']:.2%}；答案数量1/2/无效={m['answer_counts']}；占比={m['answer_proportions']}。")
    lines.append('')
    for task,m in summary['history_pairs'].items():
        lines.append(f"- {task}历史对照：成对正确 {m['both_correct_count']}/{m['count']}（{m['paired_accuracy']:.2%}）；决策改变 {m['changed_count']}/{m['count']}（{m['decision_change_rate']:.2%}）；正确改变/全部对 {m['correct_decision_change_rate']:.2%}。")
    lines+=['','单区域1=已观测、2=未观测；双区域1=A、2=B。无效输出计准确率失败，不把无效转有效算作决策改变。',
        '各任务50条、25对匹配历史；因标准答案翻转，成对正确率等于正确改变/全部对数。固定保留历史的小型诊断集不证明新场景泛化。',
        '原始回复与输入见samples/*.json；逐样本及历史配对评分见CSV与JSON；run.json保存参考配置及数据指纹，integrity.json记录评测前后核验。未训练。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return summary


def setup(root,backend,previous):
    prior_path=previous/backend/'run.json'
    prior=json.loads(prior_path.read_text())
    if backend=='base4b':
        import torch
        import transformers
        if not torch.cuda.is_available(): raise RuntimeError('CUDA required to match previous Base run')
        config=dict(model=str(MODEL),adapter=None,device='cuda',gpu=torch.cuda.get_device_name(0),dtype='bfloat16',
            do_sample=False,max_new_tokens=64,batch_size=2,threads=8,image_budget=[IMAGE_MIN_PIXELS,IMAGE_MAX_PIXELS],
            torch=torch.__version__,transformers=transformers.__version__,random_seed=42,
            model_files={p.name:sha(p) for p in sorted(MODEL.iterdir()) if p.suffix in ('.json','.safetensors')})
        keys=[k for k in SETTINGS if k!='parser']
    else:
        config=dict(model=REMOTE_MODEL,endpoint=BASE_URL,max_new_tokens=64,temperature=0,enable_thinking=False,
                    image_budget=[IMAGE_MIN_PIXELS,IMAGE_MAX_PIXELS],concurrency=4,batch_size=4,json_mode=False)
        keys=list(config)
    if any(prior.get(k)!=config[k] for k in keys): raise ValueError('Inference configuration differs from previous run')
    samples,pairs=read_samples(root)
    smoke_ids={sid for t in TASKS for p in [p for p in pairs if p['task']==t][:2] for sid in p['states']}
    smoke=[s for s in samples if s['id'] in smoke_ids]
    if len(smoke)!=8: raise ValueError('Expected eight matched smoke inputs')
    config.update(backend=backend,dataset=str(root),files=fingerprints(root),parser=PARSER,
                  reference_run=str(prior_path),reference_run_sha256=sha(prior_path),
                  inference_settings_match=True,smoke_ids=[s['id'] for s in smoke])
    return config,samples,pairs


def run(args):
    root=args.dataset.resolve()
    output=(args.output or ROOT/args.backend).resolve()
    if output.is_relative_to(root) or root.is_relative_to(output): raise ValueError('Keep results separate from dataset')
    config,samples,pairs=setup(root,args.backend,args.previous.resolve())
    smoke_ids=set(config['smoke_ids'])
    smoke=[s for s in samples if s['id'] in smoke_ids]
    phases=[smoke] if args.smoke_only else [smoke,[s for s in samples if s['id'] not in smoke_ids]]
    with lock_directory(output):
        path=output/'run.json'
        if path.exists() and json.loads(path.read_text())!=config: raise ValueError('Run changed; use new output directory')
        write_json(path,config)
        folder=output/'samples';folder.mkdir(exist_ok=True)
        records=load_records(folder,samples)
        pending=any(s['id'] not in records for phase in phases for s in phase)
        client=None;infer=None
        if args.backend=='qwen4-max' and pending:
            key=os.environ.get('DASHSCOPE_API_KEY') or load_api_key(args.credentials,'remote')
            client=token_plan_client(key,90)
            infer=load_remote(client,key,json_mode=False)
        try:
            for phase_index,phase in enumerate(phases):
                todo=[s for s in phase if s['id'] not in records]
                for i in range(0,len(todo),config['batch_size']):
                    batch=todo[i:i+config['batch_size']]
                    if infer is None: infer=load_model(config['device'],config['threads'],max_new_tokens=config['max_new_tokens'])
                    start=time.monotonic()
                    for s,raw in zip(batch,infer(batch,root),strict=True):
                        row=dict(s,raw_output=raw,**score(raw,s['label']),batch_elapsed_seconds=time.monotonic()-start)
                        write_json(folder/(s['id']+'.json'),row);records[s['id']]=row
                        print(f"{len(records)}/100 {args.backend} {s['task']} {s['id']} raw={raw!r} correct={row['correct']}",flush=True)
                    report(output,records,pairs,args.backend)
                if phase_index==0:
                    smoke_rows=[records[s['id']] for s in smoke]
                    if not all(r['valid'] for r in smoke_rows): raise RuntimeError('Smoke failed: require eight valid binary answers')
                    write_json(output/'smoke.json',dict(passed=True,ids=config['smoke_ids'],**aggregate(smoke_rows)))
                    print(f'{args.backend}: smoke passed, 8/8 valid.',flush=True)
            summary=report(output,records,pairs,args.backend)
            if fingerprints(root)!=config['files']: raise RuntimeError('Dataset changed')
            write_json(output/'integrity.json',dict(dataset_unchanged=True,files_checked=len(config['files']),completed=len(records),inference_settings_match=True))
            print(json.dumps(summary,indent=2),flush=True)
        finally:
            if client is not None: client.close()


def compare(root,output):
    if output.is_relative_to(root) or root.is_relative_to(output): raise ValueError('Keep comparison separate from dataset')
    samples,pairs=read_samples(root)
    hashes=fingerprints(root)
    models={};records={};configs={};pair_results={}
    for name in ('base4b','qwen4-max'):
        path=ROOT/name
        if output.is_relative_to(path) or path.is_relative_to(output): raise ValueError('Comparison output overlaps source run')
        configs[name]=json.loads((path/'run.json').read_text())
        c=configs[name]
        if c['files']!=hashes or c['dataset']!=str(root) or c['parser']!=PARSER: raise ValueError('Inputs/scoring differ')
        records[name]=load_records(path/'samples',samples,complete=True)
        models[name],pair_results[name]=summarize(records[name],pairs)
    a,b=configs['base4b'],configs['qwen4-max']
    if (a['max_new_tokens']!=b['max_new_tokens'] or a['image_budget']!=b['image_budget'] or a['smoke_ids']!=b['smoke_ids']
            or b['enable_thinking'] is not False or b['json_mode'] is not False):
        raise ValueError('Inference budget, smoke inputs or non-thinking mode differ')
    sample_rows=[]
    for s in samples:
        a,b=records['base4b'][s['id']],records['qwen4-max'][s['id']]
        row={k:s[k] for k in ('id','task','pair_id','label')}
        for name,r in (('base',a),('qwen',b)):
            row.update({name+'_'+k:r[k] for k in ('prediction','valid','correct','raw_output')})
        sample_rows.append(row)
    pair_rows=[]
    for a,b in zip(pair_results['base4b'],pair_results['qwen4-max'],strict=True):
        assert a['pair_id']==b['pair_id'] and a['task']==b['task']
        row=dict(pair_id=a['pair_id'],task=a['task'],label_a=a['a']['label'],label_b=a['b']['label'])
        for name,p in (('base',a),('qwen',b)):
            row.update({name+'_'+k:p[k] for k in ('both_valid','both_correct','decision_changed','correct_decision_changed')})
            for side in ('a','b'):
                row.update({name+'_'+side+'_'+k:p[side][k] for k in ('id','prediction','raw_output')})
        pair_rows.append(row)
    deltas={t:dict(accuracy=models['qwen4-max']['groups'][t]['accuracy']-models['base4b']['groups'][t]['accuracy'],
        valid_output_rate=models['qwen4-max']['groups'][t]['valid_output_rate']-models['base4b']['groups'][t]['valid_output_rate'],
        paired_accuracy=models['qwen4-max']['history_pairs'][t]['paired_accuracy']-models['base4b']['history_pairs'][t]['paired_accuracy'],
        decision_change_rate=models['qwen4-max']['history_pairs'][t]['decision_change_rate']-models['base4b']['history_pairs'][t]['decision_change_rate']) for t in TASKS}
    result=dict(models=models,qwen_minus_base=deltas,dataset=str(root),same_inputs_and_scoring=True,dataset_files_checked=len(hashes),
        source_run_sha256={n:sha(ROOT/n/'run.json') for n in models})
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/'comparison.json',result)
    save_csv(output/'sample_comparison.csv',sample_rows)
    save_csv(output/'history_pair_comparison.csv',pair_rows)
    metric_rows=[]
    for name,summary in models.items():
        for task,m in summary['groups'].items():
            row=dict(model=name,task=task,**{k:m[k] for k in ('count','accuracy','valid_output_rate')},
                     answer_1=m['answer_counts']['1'],answer_2=m['answer_counts']['2'],invalid=m['answer_counts']['invalid'])
            if task!='all': row.update({k:summary['history_pairs'][task][k] for k in ('paired_accuracy','decision_change_rate','correct_among_changed_rate')})
            metric_rows.append(row)
    fields=list(dict.fromkeys(k for row in metric_rows for k in row))
    save_csv(output/'metrics.csv',[{k:row.get(k) for k in fields} for row in metric_rows])
    lines=['# APRS Spatial Foundations Smoke v1 · Base 4B vs Qwen4-Max','',
        '两模型各100条，相同标注历史图、原始问题及严格二选一评分；先通过同8条烟测，再完成其余92条。',
        '沿用既有推理配置：Base为BF16贪心、batch=2；Qwen4-Max为Token Plan非思考、temperature=0、并发4。均64输出token、65536–737280像素预算。','']
    for task in TASKS:
        lines += [f'## {task}','']
        for name,m in models.items():
            g,p=m['groups'][task],m['history_pairs'][task]
            lines.append(f"- {name}：准确率 {g['accuracy']:.2%}；有效输出率 {g['valid_output_rate']:.2%}；答案1/2/无效数量 {g['answer_counts']}；占比 {g['answer_proportions']}；成对正确 {p['both_correct_count']}/25（{p['paired_accuracy']:.2%}）；决策改变 {p['changed_count']}/25（{p['decision_change_rate']:.2%}）。")
        d=deltas[task]
        lines += [f"- Qwen减Base：准确率 {d['accuracy']*100:+.2f}个百分点；成对正确率 {d['paired_accuracy']*100:+.2f}个百分点；决策改变率 {d['decision_change_rate']*100:+.2f}个百分点。",'']
    lines += ['单区域答案1=已观测、2=未观测；双区域答案1=A、2=B。各任务标准答案25/25。',
        '有效输出仅为去除首尾空白后的1或2，所有其他格式或编号均无效且计准确率失败。成对正确要求两端均正确；改变率要求两端均有效且答案不同，以每任务全部25对为分母。',
        '标准答案均翻转，所以成对正确率等于正确改变/全部对数；JSON另给出正确改变/已改变对数。',
        '全部原始回复保存在各模型samples目录；对比CSV也保留双方原文。comparison.json含整体及分任务分布、成对指标；metrics.csv提供可读数字汇总。',
        '仅是固定保留历史上的描述性诊断；远端内部版本和处理不可完全控制，结果不证明新场景泛化。未修改数据集、未训练。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if fingerprints(root)!=hashes: raise RuntimeError('Dataset changed during comparison')
    print(json.dumps(dict(output=str(output),samples=100,history_pairs=50,result='passed'),indent=2))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--backend',choices=('base4b','qwen4-max'))
    mode.add_argument('--compare',action='store_true')
    p.add_argument('--dataset',type=Path,default=DATASET)
    p.add_argument('--output',type=Path)
    p.add_argument('--previous',type=Path,default=PREVIOUS)
    p.add_argument('--credentials',type=Path,default=Path('configs/token_plan.local.json'))
    p.add_argument('--smoke-only',action='store_true')
    a=p.parse_args()
    if a.compare: compare(a.dataset.resolve(),(a.output or ROOT/'base4b_vs_qwen4_max').resolve())
    else: run(a)

if __name__=='__main__':
    main()
