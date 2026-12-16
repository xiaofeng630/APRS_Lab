"""Recompute labels, source isolation, paired controls and SFT format offline."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image

from camera.hikvision import pan_delta
from data_builder.action_reasoning_v2 import direction, history_mask
from data_builder.spatial_foundations import quadrant, region_mask, region_stats
from data_builder.spatial_sft import BOUNDARIES, COUNTS, OUTPUT, TASKS, gain_level
from data_builder.spatial_smoke import sha, write_json
from data_builder.spatial_smoke_geometry import gain, pixel_areas, view_mask
from tools.aprs_annotator.geometry import HFOV, VFOV


def require(condition,message):
    if not condition:
        raise ValueError(message)


def array(root,path):
    with Image.open(root/path) as im:
        return np.asarray(im)>0


def validate(root):
    root=root.resolve()
    manifest=json.loads((root/'manifest.json').read_text())
    exclusion=json.loads((root/'exclusions.json').read_text())
    sources=json.loads((root/'panorama_split.json').read_text())
    items=manifest['samples']
    require(len(items)==1200,'Expected 1200 total records')
    require(len({i['id'] for i in items})==1200,'Duplicate record IDs')
    blocked_ids=set().union(*(set(v['ids']) for v in exclusion['identities'].values()))
    blocked_hashes=set().union(*(set(v['sha256']) for v in exclusion['identities'].values()))
    all_sources=[s for part in sources.values() for s in part]
    require(len(all_sources)==120,'Expected 120 source panoramas')
    require(len({s['id'] for s in all_sources})==120,'Panorama ID split leakage')
    require(len({s['sha256'] for s in all_sources})==120,'Panorama content split leakage')
    for split,part in sources.items():
        for s in part:
            require(s['id'] not in blocked_ids and s['sha256'] not in blocked_hashes,'Evaluation panorama leakage')
            require(sha(Path(s['path']))==s['sha256'],'Source panorama changed')
            require(split!='validation' or not s['previous_training'],'Prior APRS training leaked into validation')
    changed=[p for p,d in exclusion['protected_files'].items() if sha(Path(p))!=d]
    require(not changed,'Existing evaluation artifacts changed')
    metas=[json.loads((root/i['metadata']).read_text()) for i in items]
    groups=defaultdict(list)
    records={}
    for split in COUNTS:
        rows=[json.loads(line) for line in (root/f'{split}.jsonl').read_text().splitlines()]
        require(len(rows)==sum(COUNTS[split].values()),'Wrong split size')
        records[split]=rows
        require(dict(Counter(m['task'] for m in metas if m['split']==split))==COUNTS[split],'Wrong task counts')
    source_by_id={s['id']:(split,s) for split,part in sources.items() for s in part}
    low_cache={};high_cache={};last_source=None
    visual_hashes=defaultdict(set)
    content_rows=set()
    region_gaps=[];decision_gaps=[];boundary_margins=[]
    for n,m in enumerate(sorted(metas,key=lambda m:m['source']['id'])):
        require((m['hfov'],m['vfov'])==(HFOV,VFOV),'Camera FOV drift')
        sid=m['source']['id']
        require(source_by_id[sid]==(m['split'],m['source']),'Unregistered source')
        require(m['initial_yaw']==m['poses'][0][0] and m['current_pose']==m['poses'][-1],'Coordinate origin drift')
        for a,b in zip(m['poses'],m['poses'][1:]):
            dy,dp=pan_delta(b[0],a[0]),b[1]-a[1]
            require((dy or dp) and dy%5==0 and dp%5==0 and abs(dy)<=50 and abs(dp)<=30,'Illegal history transition')
            require(-90<=b[1]<=90,'Tilt outside camera range')
        row=records[m['split']][next(i['row'] for i in items if i['id']==m['id'])]
        require(row==dict(images=[m['input_image']],conversations=[{'from':'human','value':m['question']},{'from':'gpt','value':m['answer']}]),'SFT row/metadata mismatch')
        require(m['question'].count('<image>')==1,'Wrong image placeholder count')
        require(m['answer'] in ('12345' if m['task']==TASKS[2] else '1234' if m['task']==TASKS[3] else '12'),'Invalid answer')
        rel=Path(m['input_image'])
        require(not rel.is_absolute() and '..' not in rel.parts,'Nonportable image path')
        with Image.open(root/rel) as im:
            require(im.size==(1920,960) and im.mode=='RGB','Image size/mode drift')
            im.verify()
        digest=sha(root/rel)
        visual_hashes[m['split']].add(digest)
        key=(digest,m['question'])
        require(key not in content_rows,'Duplicate image/question training record')
        content_rows.add(key)
        if last_source!=sid:
            low_cache.clear();high_cache.clear();last_source=sid
        poses=tuple(map(tuple,m['poses']))
        if poses not in low_cache:
            low_cache[poses]=history_mask(m['poses'])
            high_cache[poses]=history_mask(m['poses'],(1920,960))
        low,high=low_cache[poses],high_cache[poses]
        require(np.array_equal(array(root,m['history_mask']),low),'Saved history mask mismatch')
        if m['task'] in TASKS[:2]:
            fs=[];hs=[]
            for r in m['regions']:
                require(r['quadrant']==quadrant(r['bbox']),'Region quadrant mismatch')
                require(np.array_equal(array(root,r['mask']),region_mask(r['bbox'])),'Region mask mismatch')
                for mask,saved in ((low,r),(high,r['high_resolution'])):
                    scores=region_stats(mask,r['bbox'])
                    require(all(abs(scores[k]-saved[k])<1e-10 for k in scores),'Stored region score mismatch')
                fs.append(r['unobserved_fraction']);hs.append(r['high_resolution']['unobserved_fraction'])
            if m['task']==TASKS[0]:
                box=np.asarray(m['regions'][0]['bbox'])+[-2,-2,2,2]
                guarded=region_stats(low,box)['unobserved_fraction']
                require(guarded<1e-9 if m['answer']=='1' else guarded>1-1e-9,'Unsafe single-region boundary')
                require(max(fs+hs)<=.01 if m['answer']=='1' else min(fs+hs)>=.99,'Ambiguous observation label')
                # Verify visible known content and a two-cell safety ring.
                if m['answer']=='1':
                    with Image.open(root/m['egosphere']) as im:
                        small=np.asarray(im.resize((480,240),Image.Resampling.BOX))
                    mask=region_mask(m['regions'][0]['bbox'])
                    weights=mask*pixel_areas(480,240)
                    require(float((weights*(small.max(axis=2)>18)).sum()/weights.sum())>=.8,'Observed region too dark to inspect')
            else:
                require(str(np.argmax(fs)+1)==m['answer']==str(np.argmax(hs)+1),'Region comparison label mismatch')
                require(abs(fs[0]-fs[1])>=.35 and abs(hs[0]-hs[1])>=.35,'Region margin too small')
                region_gaps.append(abs(hs[0]-hs[1]))
        else:
            scores=[]
            for c in m['candidates']:
                dy,dp=c['action']
                require((dy or dp) and dy%5==0 and dp%5==0 and abs(dy)<=50 and abs(dp)<=30,'Illegal target action')
                require(c['pose']==[pan_delta(m['current_pose'][0]+dy,0),m['current_pose'][1]+dp],'Action target mismatch')
                mask=view_mask(*c['pose'],m['initial_yaw'],480,240)
                require(np.array_equal(mask,array(root,c['mask'])),'Target mask mismatch')
                for hist,v,saved in ((low,mask,c),(high,view_mask(*c['pose'],m['initial_yaw'],1920,960),c['high_resolution'])):
                    values=gain(hist,v)
                    require(all(abs(values[k]-saved[k])<1e-10 for k in values),'Stored gain mismatch')
                scores.append(c['high_resolution']['new_fraction'])
            if m['task']==TASKS[2]:
                require(m.get('visible_observed_future_fraction',0)>=.8,'Gain context must pass visible-content filtering')
                from data_builder.spatial_sft_visibility import visible_fraction
                with Image.open(root/m['egosphere']) as im:clean=np.asarray(im.convert('RGB'))
                visible=visible_fraction(clean,low,view_mask(*m['candidates'][0]['pose'],m['initial_yaw'],480,240))
                require(abs(visible-m['visible_observed_future_fraction'])<1e-10 and visible>=.8,'Gain visibility audit mismatch')
                require(gain_level(scores[0])==m['answer']==gain_level(m['candidates'][0]['new_fraction']),'Gain class mismatch')
                margin=min(abs(scores[0]-b) for b in BOUNDARIES)
                require(margin>=.025,'Gain too close to bin boundary')
                boundary_margins.append(margin)
            else:
                require(len(set(tuple(c['action']) for c in m['candidates']))==4,'Duplicate candidates')
                require(len(set(sum(v*v for v in c['action']) for c in m['candidates']))==1,'Decision magnitude shortcut')
                ordered=sorted(scores,reverse=True)
                require(str(np.argmax(scores)+1)==m['answer'],'Decision winner mismatch')
                require(ordered[0]-ordered[1]>=.13,'Decision margin too small')
                decision_gaps.append(ordered[0]-ordered[1])
        groups[m['group_id']].append(m)
        if (n+1)%100==0:
            print(f'Validated geometry {n+1}/1200',flush=True)
    require(not visual_hashes['train'] & visual_hashes['validation'],'Input image content split leakage')
    for group,part in groups.items():
        require(len({m['split'] for m in part})==1 and len({m['source']['sha256'] for m in part})==1,'History group crossed panoramas/splits')
        task=part[0]['task'];size=2 if task in TASKS[:2] else 5 if task==TASKS[2] else 4
        require(len(part)==size and len({m['answer'] for m in part})==size,'Incomplete or unchanged counterfactual group')
        require(len({m['question'] for m in part})==1,'Paired question changed')
        require(len({(m['initial_yaw'],tuple(m['current_pose'])) for m in part})==1,'Paired coordinate frame changed')
        require({m['mate_id'] for m in part}=={m['id'] for m in part},'Broken group links')
        if task in TASKS[:2]:
            require(len({json.dumps([r['bbox'] for r in m['regions']]) for m in part})==1,'Paired region bounds changed')
        else:
            require(len({json.dumps([c['action'] for c in m['candidates']]) for m in part})==1,'Paired candidate actions changed')
    stats={}
    for split in COUNTS:
        stats[split]={}
        for task in TASKS:
            part=[m for m in metas if m['split']==split and m['task']==task]
            labels=Counter(m['answer'] for m in part)
            expected=len(part)//(5 if task==TASKS[2] else 4 if task==TASKS[3] else 2)
            require(set(labels.values())=={expected},'Unbalanced labels')
            text=defaultdict(Counter)
            for m in part:
                text[m['question']][m['answer']]+=1
            oracle=sum(max(v.values()) for v in text.values())/len(part)
            chance=1/len(labels)
            require(abs(oracle-chance)<1e-12,'Text-only shortcut detected')
            d=dict(records=len(part),answer_distribution=dict(labels),groups=len({m['group_id'] for m in part}),
                counterfactual_record_fraction=1.0,random_expected_accuracy=chance,
                exact_question_label_aware_oracle_accuracy=oracle,
                constant_answer_accuracy={k:v/len(part) for k,v in labels.items()})
            if task in TASKS[:2]:
                names=('R',) if task==TASKS[0] else ('A','B')
                d['region_position_by_answer']={answer:{name:dict(Counter(
                    r['quadrant'] for m in part if m['answer']==answer
                    for r in m['regions'] if r['name']==name)) for name in names} for answer in labels}
            if task==TASKS[2]:
                d['actions_by_level']={answer:dict(Counter(str(m['action']) for m in part if m['answer']==answer)) for answer in labels}
            if task==TASKS[3]:
                d['winning_directions']=dict(Counter(direction(m['candidates'][int(m['answer'])-1]['action']) for m in part))
                d['input_variants']=dict(Counter(m['variant'] for m in part))
                d['largest_rotation_accuracy']=sum(str(max(m['candidates'],key=lambda c:sum(v*v for v in c['action']))['option'])==m['answer'] for m in part)/len(part)
                d['fixed_direction_accuracy']={di:sum(direction(m['candidates'][int(m['answer'])-1]['action'])==di for m in part)/len(part) for di in ('right','left','up','down')}
            stats[split][task]=d
    result=dict(passed=True,records=1200,training_records=1000,validation_records=200,
        source_panoramas={s:len(v) for s,v in sources.items()},source_overlap=0,input_image_overlap=0,
        overall_answer_distribution={split:dict(Counter(m['answer'] for m in metas if m['split']==split)) for split in COUNTS},
        evaluation_panorama_overlap=0,protected_files_checked=len(exclusion['protected_files']),
        changed_protected_files=changed,counterfactual_groups=len(groups),statistics=stats,
        minimum_high_resolution_region_fraction_gap=min(region_gaps),
        minimum_high_resolution_decision_gain_gap=min(decision_gaps),
        minimum_high_resolution_gain_bin_boundary_distance=min(boundary_margins),
        no_model_inference=True,no_training=True,
        exclusion_inventory_coverage=exclusion['inventories'],
        minimum_gain_visible_observed_fraction=min(m['visible_observed_future_fraction'] for m in metas if m['task']==TASKS[2]))
    write_json(root/'validation.json',result)
    coverage_notes=[]
    for name,scope in exclusion['inventories'].items():
        if 'raw_originals_absent' in scope:
            coverage_notes.append(f"{name}：{len(scope['raw_originals_absent'])} 个场景缺少原图，其中旧验证/测试 {len(scope['heldout_raw_originals_absent'])} 个；仅按场景 ID 排除，无法核对缺失原图内容哈希。")
        if scope.get('absent_image_files'):
            coverage_notes.append(f"{name}：{scope['panoramas']} 个源场景按 ID 排除，本地可用图像 {scope['available_image_files']} 张已核对哈希，缺失 {scope['absent_image_files']} 张无法核对。")
    lines=['# APRS_Spatial_SFT_v1 数据构建报告','',
        '仅构建与离线几何验证；未训练、未运行模型评测。','',
        '训练 1000 条（100/200/300/400），独立验证 200 条（20/40/60/80）。训练使用 100 张、验证使用 20 张原始全景，按文件主干及 SHA-256 隔离。',
        '验证全景额外排除可追溯的既有 APRS SFT 和 GRPO 训练池。官方 Test、SmallFOV Test/200/400、RL val、全部既有空间 Smoke/Bench 均按整张全景排除；HOS/DOG 全部原始全景作保守排除超集。详见 exclusions.json。','',
        f'固定实机 FOV {HFOV}° × {VFOV}°，RGB 1920×1080；EgoSphere 1920×960，初始 pan 居中，pan 向右、tilt 向上。所有轨迹与候选均为 5° 步长，单步 pan≤50°、tilt≤30°。',
        '球面像素使用精确纬度带立体角权重；480×240 标签计算与 1920×960 独立重算一致。',
        '单区域标签为已观测/未观测；双区域比较“未观测比例”，区域面积差≤3%。已观测区域要求足够可见，单区域边缘有 2 个掩码单元安全间隔。',
        '单动作额外检查下一视野内已观测内容的可见性：在480×240检查图上，已观测球面像素中至少80%的最大RGB通道值大于18。对于过暗组，整体旋转初始/当前/历史/目标pan，保留初始居中的几何与全部五级标签；不修改原始全景像素。详见visibility_audit.json。',
        '单动作收益五档：[0,.2)、[.2,.4)、[.4,.6)、[.6,.8)、[.8,1]。边界不取模糊样本。',
        '四候选使用等幅的右/左/上/下动作（25°或30°），各历史赢家不同；候选视野标注与无标注各占一半。单动作包含左右50°、上下30°，每个收益档的动作分布完全一致。','',
        f'全部记录属于 {len(groups)} 个历史对照组：区域二元组、收益五元组、决策四元组。组内同全景、同初始坐标、同当前姿态、同问题及区域/动作，仅改变历史轨迹。',
        f'最小双区域比例差 {min(region_gaps):.6f}；最小决策收益差 {min(decision_gaps):.6f}；收益档离内部边界至少 {min(boundary_margins):.6f}。','',
        '答案均衡按任务分别检查；混合数据全局1/2比3/4/5多，原因是二分类任务占比固定，不宣称全局五类均匀。每个任务、每个划分的答案完全均衡；区域位置按配对答案均衡。问题全文查表的标签知情上限与随机准确率相同：50% / 50% / 20% / 25%。最大转动幅度及固定方向策略在决策任务均为25%。详情见 validation.json。','',
        'ShareGPT 单图输入：train.jsonl / validation.jsonl；dataset_info.json 已注册。只输出选项编号，不含答案解释、轨迹文字或离线得分。',
        'sft_data_overrides.yaml 提供现有 aprs_qwen3_vl 模板及不变的 737280/65536 图像像素预算；未改动训练入口与配置。','',
        '查看器：python -m tools.action_reasoning_smoke_viewer --dataset datasets/APRS_Spatial_SFT_v1 --port 8771。支持训练/验证、四类任务、历史组跳转；标签和掩码只显示在离线检查区。','',
        '附加来源覆盖局限：'+' '.join(coverage_notes)+' APRS 空间及搜索测试原图清单完整；未将缺失原图哈希核对计为通过，详见 exclusions.json。',
        '局限：这是小规模模板化空间增强数据，动作仅覆盖基数方向，尚不覆盖斜向、多步规划或开放问答。全量配对控制阻止了已审计的无图策略，不代表真实场景泛化能力；未宣称感知哈希或跨数据源重编码去重。'
    ]
    (root/'DATASET_REPORT.md').write_text('\n\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='statistics'},ensure_ascii=False,indent=2),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,default=OUTPUT)
    validate(p.parse_args().dataset)

if __name__=='__main__':main()
