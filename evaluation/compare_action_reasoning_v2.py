"""Compare fully scored Base 4B and Qwen4-Max v2 runs without new inference."""
import argparse
from collections import Counter
import json
from pathlib import Path

from data_builder.action_reasoning_smoke import VARIANTS
from data_builder.action_reasoning_v2 import OUTPUT as DATASET, TASKS
from data_builder.spatial_smoke import sha
from evaluation import OUTPUT, write_json
from evaluation.action_reasoning_smoke import aggregate, fingerprints
from evaluation.action_reasoning_v2 import pair_score, pair_summary, read_samples, save_csv
from evaluation.action_reasoning_v2_remote import BASELINE, load_records

ROOT = OUTPUT/'action_reasoning_smoke_v2'


def distribution(rows):
    counts = Counter(str(r['prediction']) if r['valid'] else 'invalid' for r in rows)
    labels = Counter(str(r['label']) for r in rows)
    return dict(counts={k:counts[k] for k in ('1','2','3','4','invalid')},
                proportions={k:counts[k]/len(rows) for k in ('1','2','3','4','invalid')},
                gold_counts={str(k):labels[str(k)] for k in range(1,5)},
                most_selected_option_share=max(counts[str(k)] for k in range(1,5))/len(rows))


def summarize(records,pairs):
    groups = {}
    rows = list(records.values())
    for name,subset in [('all',rows),*[(t+'/'+v,[r for r in rows if r['task']==t and r['variant']==v]) for t in TASKS for v in VARIANTS]]:
        groups[name] = dict(**aggregate(subset),prediction_distribution=distribution(subset))
    pair_rows = []
    for pair in pairs:
        for v in VARIANTS:
            a,b = [records[s+'-'+v] for s in pair['states']]
            pair_rows.append(dict(pair_id=pair['id'],variant=v,**pair_score(a,b)))
    metrics = {v:pair_summary([r for r in pair_rows if r['variant']==v]) for v in VARIANTS}
    return dict(groups=groups,history_pairs=metrics),pair_rows


def compare(samples,pairs,base,qwen):
    models = {}
    history = {}
    for name,records in (('base4b',base),('qwen4-max',qwen)):
        models[name],history[name] = summarize(records,pairs)
    deltas = {}
    for group in models['base4b']['groups']:
        a,b = [models[m]['groups'][group] for m in ('base4b','qwen4-max')]
        deltas[group] = {f'qwen_minus_base_{k}':b[k]-a[k] for k in ('accuracy','valid_output_rate','mean_selected_gain','mean_regret')}
    sample_rows = []
    for s in samples:
        a,b = base[s['id']],qwen[s['id']]
        sample_rows.append(dict(id=s['id'],task=s['task'],variant=s['variant'],state_id=s['state_id'],pair_id=s['pair_id'],label=s['label'],
            base_prediction=a['prediction'],qwen_prediction=b['prediction'],base_valid=a['valid'],qwen_valid=b['valid'],
            base_correct=a['correct'],qwen_correct=b['correct'],base_gain=a['selected_gain'],qwen_gain=b['selected_gain'],
            base_regret=a['regret'],qwen_regret=b['regret'],qwen_minus_base_gain=b['selected_gain']-a['selected_gain'],
            base_raw=a['raw_output'],qwen_raw=b['raw_output']))
    paired_comparison = []
    for p in pairs:
        for v in VARIANTS:
            a,b = [base[s+'-'+v] for s in p['states']]
            c,d = [qwen[s+'-'+v] for s in p['states']]
            first,second = pair_score(a,b),pair_score(c,d)
            row = dict(pair_id=p['id'],variant=v,state_a=p['states'][0],state_b=p['states'][1],label_a=a['label'],label_b=b['label'])
            for name,x,y,metric in (('base',a,b,first),('qwen',c,d,second)):
                row.update({name+'_'+key:value for key,value in metric.items()})
                row.update({name+'_prediction_a':x['prediction'],name+'_prediction_b':y['prediction'],
                            name+'_raw_a':x['raw_output'],name+'_raw_b':y['raw_output']})
            paired_comparison.append(row)
    matched = {}
    for group in deltas:
        subset = sample_rows if group=='all' else [r for r in sample_rows if r['task']+'/'+r['variant']==group]
        matched[group] = dict(count=len(subset),both_correct=sum(r['base_correct'] and r['qwen_correct'] for r in subset),
            base_only_correct=sum(r['base_correct'] and not r['qwen_correct'] for r in subset),
            qwen_only_correct=sum(r['qwen_correct'] and not r['base_correct'] for r in subset),
            neither_correct=sum(not r['base_correct'] and not r['qwen_correct'] for r in subset),
            same_valid_prediction=sum(r['base_valid'] and r['qwen_valid'] and r['base_prediction']==r['qwen_prediction'] for r in subset))
    annotation_effects = {name:{t:{'fov_minus_plain_'+k:summary['groups'][t+'/candidate_fov'][k]-summary['groups'][t+'/plain'][k]
        for k in ('accuracy','mean_selected_gain','mean_regret')} for t in TASKS} for name,summary in models.items()}
    return dict(models=models,deltas=deltas,matched_samples=matched,annotation_effects=annotation_effects),sample_rows,paired_comparison


def run(dataset,baseline,remote,output):
    for protected in (dataset,baseline,remote):
        if output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError('Comparison output must be separate from source data/runs')
    samples,pairs = read_samples(dataset)
    hashes = fingerprints(dataset)
    configs = {name:json.loads((path/'run.json').read_text()) for name,path in (('base4b',baseline),('qwen4-max',remote))}
    if any(c['files']!=hashes or c['dataset']!=str(dataset) for c in configs.values()):
        raise ValueError('Models did not use the same unchanged dataset')
    a,b = configs['base4b'],configs['qwen4-max']
    if (a['max_new_tokens']!=b['max_new_tokens'] or a['image_budget']!=b['image_budget']
            or a['parser']!=b['parser'] or a['pair_scoring']!=b['pair_scoring']
            or b['model']!='qwen4-max' or b['enable_thinking'] is not False or b['json_mode'] is not False):
        raise ValueError('Model input/scoring or non-thinking configuration mismatch')
    base = load_records(baseline/'samples',samples,require_complete=True)
    qwen = load_records(remote/'samples',samples,require_complete=True)
    result,matched,history = compare(samples,pairs,base,qwen)
    result['provenance'] = dict(dataset=str(dataset),dataset_files_checked=len(hashes),
        base_run=str(baseline),remote_run=str(remote),base_config_sha256=sha(baseline/'run.json'),
        remote_config_sha256=sha(remote/'run.json'),same_inputs_and_scoring=True,
        remote_settings={k:b[k] for k in ('model','endpoint','enable_thinking','temperature','max_new_tokens','image_budget','parser')})
    result['definitions'] = dict(gain='Selected candidate new spherical fraction; invalid outputs receive zero.',
        regret='Optimal fraction minus selected fraction; lower is better. Differences are absolute fractions, not relative changes.',
        pairs='50 history pairs per annotation condition. Two correct implies a correct change because gold options always flip.',
        distributions='Counts and proportions over every input, including an explicit invalid bin; gold option counts shown.',
        limitation='Shared panorama/text contexts and small sample counts. Remote internal revision, precision and image handling are not fully controlled; differences are descriptive, not causal architecture attribution.')
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/'comparison.json',result)
    save_csv(output/'sample_comparison.csv',matched)
    save_csv(output/'history_pair_comparison.csv',history)
    distribution_rows = []
    metric_rows = []
    for model,summary in result['models'].items():
        for group,m in summary['groups'].items():
            metric_rows.append(dict(model=model,group=group,**{k:m[k] for k in ('count','accuracy','valid_output_rate','mean_selected_gain','mean_regret')}))
            d = m['prediction_distribution']
            distribution_rows.append(dict(model=model,group=group,**d['counts'],**{'gold_'+k:v for k,v in d['gold_counts'].items()}))
    save_csv(output/'metrics.csv',metric_rows)
    save_csv(output/'prediction_distribution.csv',distribution_rows)
    lines = ['# APRS Action Reasoning Smoke v2 · Base 4B vs Qwen4-Max','',
        '两模型均完成相同300条；两类任务、两种视野标注条件。数据、问题、预处理图像预算、64输出token及严格编号评分一致。',
        'Base使用本地BF16贪心解码；Qwen4-Max使用之前的Token Plan端点，temperature=0、enable_thinking=false，无JSON模式。',
        '每组以下依次为准确率、有效输出率、平均所选新观测比例、最优收益差距。','']
    overall = result['deltas']['all']
    lines += ['## 主要发现','',f"Qwen4-Max相对Base整体准确率变化 {overall['qwen_minus_base_accuracy']*100:+.2f}个百分点，平均探索收益变化 {overall['qwen_minus_base_mean_selected_gain']*100:+.2f}个百分点。"]
    lines.append('')
    for name in ('base4b','qwen4-max'):
        d=result['models'][name]['groups']['all']['prediction_distribution']
        option=max(('1','2','3','4'),key=lambda k:d['counts'][k])
        lines.append(f"- {name}最高频预测为选项{option}：{d['counts'][option]}/300（{d['proportions'][option]:.2%}）；该选项标准答案仅{d['gold_counts'][option]}/300。")
    lines += ['','预测变化本身不等于正确历史推理，需与下面的成对正确及改变内正确率一起看。','']
    for group,delta in result['deltas'].items():
        lines += [f'## {group}','']
        for model in ('base4b','qwen4-max'):
            m = result['models'][model]['groups'][group]
            lines.append(f"- {model}（{m['count']}条）：{m['accuracy']:.2%}；{m['valid_output_rate']:.2%}；{m['mean_selected_gain']:.4f}；{m['mean_regret']:.4f}。")
            d=m['prediction_distribution']
            lines.append(f"  预测选项分布（1/2/3/4/无效）：{[d['counts'][k] for k in ('1','2','3','4','invalid')]}；标准答案分布：{d['gold_counts']}。")
            lines.append('  预测占比：'+str([f"{d['proportions'][k]:.2%}" for k in ('1','2','3','4','invalid')])+'。')
        lines += [f"- Qwen减Base：准确率 {delta['qwen_minus_base_accuracy']*100:+.2f}个百分点；新观测比例 {delta['qwen_minus_base_mean_selected_gain']*100:+.2f}个百分点；收益差距 {delta['qwen_minus_base_mean_regret']*100:+.2f}个百分点（负值代表差距缩小）。",'']
    lines += ['## 历史状态成对指标','']
    for v in VARIANTS:
        lines += [f'### {v}','']
        for model in ('base4b','qwen4-max'):
            m=result['models'][model]['history_pairs'][v]
            conditional='未定义' if m['correct_among_changed_rate'] is None else f"{m['correct_among_changed_rate']:.2%}"
            lines.append(f"- {model}：成对正确 {m['both_correct_count']}/50（{m['paired_accuracy']:.2%}）；决策改变 {m['changed_count']}/50（{m['decision_change_rate']:.2%}）；正确改变/全部对 {m['correct_decision_change_rate']:.2%}；正确改变/已改变对 {conditional}。")
        lines.append('')
    lines += ['## 视野标注的影响','']
    for name,effects in result['annotation_effects'].items():
        for task,d in effects.items():
            lines.append(f"- {name} / {task}：有标注减无标注，准确率 {d['fov_minus_plain_accuracy']*100:+.2f}个百分点，平均新观测比例 {d['fov_minus_plain_mean_selected_gain']*100:+.2f}个百分点。")
    lines += ['','所有标准答案逐对翻转，所以成对正确率与正确改变/全部对数相等；决策改变要求两条均有效且动作不同。',
        '预测选项分布以所有输入为分母并保留无效项；与标准答案分布并列，避免把选项偏好误认为推理能力。','',
        'comparison.json含所有指标、差值、选项分布及两模型逐样本胜负统计；CSV保存完整逐样本、逐历史对照和预测分布。原始回复保留在两个源运行的samples目录，逐样本对比也保留两边原文。',
        '仅是小型保留全景诊断集的描述性对比；共享场景/文字上下文及远端不可控内部实现限制了泛化和因果结论。',
        '未修改数据集、未训练。']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    if fingerprints(dataset)!=hashes:
        raise RuntimeError('Dataset changed during comparison')
    print(json.dumps({'result':'passed','samples':len(matched),'history_pair_conditions':len(history),'output':str(output)},indent=2))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=DATASET)
    p.add_argument('--baseline',type=Path,default=BASELINE)
    p.add_argument('--remote',type=Path,default=ROOT/'qwen4-max')
    p.add_argument('--output',type=Path,default=ROOT/'base4b_vs_qwen4_max')
    a=p.parse_args()
    run(*(path.resolve() for path in (a.dataset,a.baseline,a.remote,a.output)))

if __name__=='__main__':
    main()
