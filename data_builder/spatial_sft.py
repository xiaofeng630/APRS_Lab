"""Build 1000 train + 200 validation spatial SFT records; no model calls."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image

from data_builder.action_reasoning_smoke import candidate_overlay, question as decision_question
from data_builder.action_reasoning_v2 import history_mask, make_context, render_history
from data_builder.action_spatial_smoke import pose_after
from data_builder.spatial_foundations import (QUADS, annotate, box_geometry, question as region_question,
    quadrant, region_mask, region_options, region_stats)
from data_builder.spatial_sft_sources import inventory, select
from data_builder.spatial_smoke import DEFAULT_SOURCE, write_image, write_json
from data_builder.spatial_smoke_geometry import gain, view_mask
from data_builder.spherical_bench import SIZE, jsonl
from tools.aprs_annotator.geometry import HFOV, VFOV

OUTPUT = Path('datasets/APRS_Spatial_SFT_v1')
TASKS = ('region_observation_status','unobserved_region_comparison',
         'observation_gain_prediction','candidate_action_comparison')
COUNTS = {'train':dict(zip(TASKS,(100,200,300,400))),
          'validation':dict(zip(TASKS,(20,40,60,80)))}
BOUNDARIES = (.2,.4,.6,.8)


def gain_level(value):
    if not 0 <= value <= 1:
        raise ValueError('Gain outside [0,1]')
    return str(min(4,int(value*5))+1)


def gain_context(rng, action):
    # Up at -15 degrees / down at +15 degrees allows high gains even with
    # legal +/-50 pan, +/-30 tilt transitions and the real camera FOV.
    pitch = -15 if action[1]>0 else 15 if action[1]<0 else rng.choice((-15,0,15))
    current = [rng.randrange(-180,180,5),pitch]
    initial = pose_after(current,[-5*np.sign(action[0]).item(),-5*np.sign(action[1]).item()])
    target = pose_after(current,action)
    choices = defaultdict(list)
    for shift in range(-30 if action[0] else -50,31 if action[0] else 51,5):
        visit = pose_after(current,[action[0],shift] if action[0] else [shift,action[1]])
        poses = [initial,current,visit,current]
        fraction = gain(history_mask(poses),view_mask(*target,initial[0],*SIZE))['new_fraction']
        if min(abs(fraction-b) for b in BOUNDARIES)>=.035:
            choices[gain_level(fraction)].append((fraction,poses))
    if len(choices)!=5:
        raise ValueError('Five robust gain levels unavailable')
    histories=[]
    for level in range(1,6):
        f,poses = min(choices[str(level)],key=lambda p:abs(p[0]-(level-.5)/5))
        histories.append(dict(poses=poses,action=action,pose=target,answer=str(level),new_fraction=f))
    return histories


def gain_question(m):
    return ('<image>\nHistorical EgoSphere in equirectangular projection, centered on initial yaw '
        f"{m['initial_yaw']}°. Pan increases right and wraps; tilt increases up. Grid spacing 30°. "
        f"Current absolute [pan,tilt] = {m['current_pose']} degrees. Camera FOV = [{HFOV},{VFOV}] degrees. "
        'Unknown areas are black; observed pixels may also be black. '
        f"Relative action [delta_pan,delta_tilt] = {m['action']} degrees. "
        'Estimate the spherical area of newly observed rays divided by the spherical area of the next field of view. '
        'Choose its level: 1 = [0%,20%); 2 = [20%,40%); 3 = [40%,60%); '
        '4 = [60%,80%); 5 = [80%,100%]. Output only the level number (1, 2, 3, 4 or 5).')


def options(histories,images,boxes,single_quad):
    for a,b in combinations(range(4),2):
        p = region_options([history_mask(histories[k]['poses']) for k in (a,b)],
                           [np.asarray(Image.fromarray(images[k]).resize(SIZE,Image.Resampling.BOX)) for k in (a,b)],boxes)
        if p['doubles'] and (single_quad is None or p['singles'][single_quad]):
            return a,b,p
    return None


def build(out, source, seed=20261218):
    cv2.setNumThreads(2)
    out,source = out.resolve(),source.resolve()
    if out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('Keep output separate from original panoramas')
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Output must be empty: {out}')
    groups,audit,protected = inventory(source)
    sources,selection = select(source,groups,seed)
    print(f'Excluded {len(groups)} inventories; selected 100 train / 20 validation panoramas',flush=True)
    out.mkdir(parents=True,exist_ok=True)
    (out/'metadata').mkdir()
    write_json(out/'exclusions.json',dict(inventories=audit,
        identities={k:dict(ids=sorted(v[0]),sha256=sorted(v[1])) for k,v in groups.items()},
        protected_files=protected,selection=selection))
    write_json(out/'panorama_split.json',sources)
    boxes = box_geometry()
    rng = random.Random(seed)
    metas=[]
    def uid(prefix):
        return prefix+'-'+f'{rng.getrandbits(64):016x}'
    def save(m):
        m['dataset_name']=OUTPUT.name; m['dataset_kind']='spatial_sft'
        m['hfov']=HFOV; m['vfov']=VFOV
        m['mask_size']=list(SIZE)
        write_json(out/f'metadata/{m["id"]}.json',m)
        metas.append(m)
    def state(pano,poses,cache):
        clean,high = render_history(pano,poses,cache)
        low = history_mask(poses)
        if not np.array_equal(high,history_mask(poses,(1920,960))):
            raise ValueError('Rendered/geometric masks disagree')
        return clean,low,high
    def base(source,split,poses,sid,group):
        return dict(id=sid,split=split,source=source,poses=poses,initial_yaw=poses[0][0],
                    current_pose=poses[-1],context_id=group,group_id=group)
    def assets(m,clean,low):
        m['egosphere']=write_image(out,f'images/{m["id"]}-history.png',clean)
        m['history_mask']=write_image(out,f'masks/{m["id"]}-history.png',low.astype(np.uint8)*255)
    for split,panoramas in sources.items():
        positions=Counter()
        for index,s in enumerate(panoramas):
            with Image.open(s['path']) as im:
                pano=np.asarray(im.convert('RGB'))
            single_quad=QUADS[(index//2)%4] if index%2==0 else None
            cache={}
            for attempt in range(80):
                histories=list(make_context(rng).values())
                # Cheap geometry preflight; rendering/brightness remains authoritative.
                dummy=[np.repeat((history_mask(h['poses'])*255).astype(np.uint8)[:,:,None],3,axis=2) for h in histories]
                if options(histories,dummy,boxes,single_quad) is None:
                    continue
                rendered=[state(pano,h['poses'],cache) for h in histories]
                selected=options(histories,[r[0] for r in rendered],boxes,single_quad)
                if selected is not None:
                    break
                cache.clear()
            else:
                raise ValueError(f'No unambiguous visible region contexts: {s["id"]}')
            a,b,p=selected
            variant='plain' if index%2==0 else 'candidate_fov'
            group=uid('decision'); ids=[uid('sample') for _ in range(4)]
            for j,(h,(clean,low,high)) in enumerate(zip(histories,rendered)):
                m=base(s,split,h['poses'],ids[j],group)
                m.update(task=TASKS[3],answer=h['answer'],variant=variant,mate_id=ids[(j+1)%4])
                assets(m,clean,low)
                candidates=[]
                for c in h['candidates']:
                    mask=view_mask(*c['pose'],m['initial_yaw'],*SIZE)
                    candidates.append(dict(c,mask=write_image(out,f'masks/{m["id"]}-candidate-{c["option"]}.png',mask.astype(np.uint8)*255),
                        high_resolution=gain(high,view_mask(*c['pose'],m['initial_yaw'],1920,960))))
                m['candidates']=candidates
                high_scores=[c['high_resolution']['new_fraction'] for c in candidates]
                scores=sorted(high_scores,reverse=True)
                if str(np.argmax(high_scores)+1)!=m['answer'] or scores[0]-scores[1]<.13:
                    raise ValueError('Decision label unstable or ambiguous')
                m['high_resolution_winner_gap']=scores[0]-scores[1]
                m['candidate_fov']=write_image(out,f'images/{m["id"]}-fov.png',candidate_overlay(clean,candidates,m['initial_yaw']))
                m['input_image']=m['egosphere'] if variant=='plain' else m['candidate_fov']
                m['question']=decision_question(m,variant)
                save(m)
            # One counterfactual pair per panorama, with identical region bounds.
            mode=min(p['doubles'],key=lambda q:(positions[('A',q[0])]+positions[('B',q[1])],rng.random()))
            positions[('A',mode[0])]+=1; positions[('B',mode[1])]+=1
            region_jobs=[(TASKS[1],list(rng.choice(p['doubles'][mode])))]
            if single_quad is not None:
                region_jobs.append((TASKS[0],[rng.choice(p['singles'][single_quad])]))
            for task,selected_boxes in region_jobs:
                group=uid('region'); ids=[uid('sample') for _ in range(2)]
                for side,j in enumerate((a,b)):
                    h=histories[j]; clean,low,high=rendered[j]
                    m=base(s,split,h['poses'],ids[side],group)
                    m.update(task=task,mate_id=ids[1-side],regions=[])
                    assets(m,clean,low)
                    for name,k in zip(['R'] if task==TASKS[0] else ['A','B'],selected_boxes):
                        box=boxes[k].tolist()
                        m['regions'].append(dict(name=name,bbox=box,quadrant=quadrant(box),
                            mask=write_image(out,f'masks/{m["id"]}-{name}.png',region_mask(box).astype(np.uint8)*255),
                            **region_stats(low,box),high_resolution=region_stats(high,box)))
                    fs=[r['unobserved_fraction'] for r in m['regions']]
                    hs=[r['high_resolution']['unobserved_fraction'] for r in m['regions']]
                    if task==TASKS[0]:
                        if max(fs+hs)<=.01: answer='1'
                        elif min(fs+hs)>=.99: answer='2'
                        else: raise ValueError('Ambiguous single-region label')
                    else:
                        answer=str(np.argmax(fs)+1)
                        if str(np.argmax(hs)+1)!=answer or abs(hs[0]-hs[1])<.35:
                            raise ValueError('Ambiguous or unstable region comparison')
                    m['answer']=answer
                    m['region_image']=write_image(out,f'images/{m["id"]}-regions.png',annotate(clean,m['regions']))
                    m['input_image']=m['region_image']
                    m['question']=region_question(task)
                    if task==TASKS[1]:
                        m['question']=m['question'].replace('contains more unobserved spherical area','has the greater unobserved spherical area fraction')
                    save(m)
            # 60/12 five-way matched gain contexts give exactly 300/60 examples.
            if index < len(panoramas)*3//5:
                action=([50,0],[-50,0],[0,30],[0,-30])[index%4]
                group=uid('gain'); ids=[uid('sample') for _ in range(5)]
                for j,h in enumerate(gain_context(rng,action)):
                    m=base(s,split,h['poses'],ids[j],group)
                    m.update(task=TASKS[2],action=action,answer=h['answer'],mate_id=ids[(j+1)%5])
                    clean,low,high=state(pano,h['poses'],cache)
                    assets(m,clean,low)
                    mask=view_mask(*h['pose'],m['initial_yaw'],*SIZE)
                    m['candidates']=[dict(option=1,action=action,pose=h['pose'],**gain(low,mask),
                        high_resolution=gain(high,view_mask(*h['pose'],m['initial_yaw'],1920,960)),
                        mask=write_image(out,f'masks/{m["id"]}-future.png',mask.astype(np.uint8)*255))]
                    high_gain=m['candidates'][0]['high_resolution']['new_fraction']
                    if gain_level(high_gain)!=m['answer'] or min(abs(high_gain-b) for b in BOUNDARIES)<.025:
                        raise ValueError('Gain bin unstable or ambiguous')
                    m['input_image']=m['egosphere']; m['question']=gain_question(m)
                    # FOV overlay is available only in the viewer's offline panel.
                    m['candidate_fov']=write_image(out,f'images/{m["id"]}-fov.png',candidate_overlay(clean,m['candidates'],m['initial_yaw']))
                    save(m)
            print(f'Rendered {split} panorama {index+1}/{len(panoramas)}; records={len(metas)}',flush=True)
    from data_builder.spatial_sft_visibility import ensure_gain_visibility
    ensure_gain_visibility(out,metas)
    for split,counts in COUNTS.items():
        if dict(Counter(m['task'] for m in metas if m['split']==split))!=counts:
            raise ValueError(f'Wrong task counts in {split}')
    rng.shuffle(metas)
    items=[]
    for split in COUNTS:
        part=[m for m in metas if m['split']==split]
        rows=[]
        for i,m in enumerate(part):
            rows.append(dict(images=[m['input_image']],conversations=[
                dict(**{'from':'human'},value=m['question']),dict(**{'from':'gpt'},value=m['answer'])]))
            items.append(dict(id=m['id'],split=split,task=m['task'],row=i,group_id=m['group_id'],metadata=f'metadata/{m["id"]}.json'))
        jsonl(out/f'{split}.jsonl',rows)
    write_json(out/'dataset_info.json',{f'spatial_sft_v1_{s}':dict(file_name=f'{s}.jsonl',formatting='sharegpt',
        columns=dict(messages='conversations',images='images')) for s in COUNTS})
    write_json(out/'manifest.json',dict(dataset=OUTPUT.name,seed=seed,samples=items,counts=COUNTS,
        image_size=[1920,960],mask_size=list(SIZE),hfov=HFOV,vfov=VFOV,
        gain_bins=[0,.2,.4,.6,.8,1],gain_visible_observed_fraction_minimum=.8,source_split='whole original panorama and content SHA-256',
        inference=False,training=False))
    (out/'sft_data_overrides.yaml').write_text(f'dataset_dir: {out}\ndataset: spatial_sft_v1_train\neval_dataset: spatial_sft_v1_validation\ntemplate: aprs_qwen3_vl\nimage_max_pixels: 737280\nimage_min_pixels: 65536\n')
    changed=[p for p,digest in protected.items() if sha(Path(p))!=digest]
    if changed:
        raise ValueError(f'Existing protected datasets changed: {changed[:3]}')
    write_json(out/'preservation.json',dict(files_checked=len(protected),changed_files=changed))
    from data_builder.validate_spatial_sft import validate
    validate(out)
    print(f'Built and validated: {out}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUTPUT)
    p.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    p.add_argument('--seed',type=int,default=20261218)
    a=p.parse_args();build(a.output,a.source,a.seed)

if __name__=='__main__':
    main()
