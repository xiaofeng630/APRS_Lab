"""Validate every region, answer, source history and matched-position control."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image

from data_builder.action_reasoning_v2 import file_hashes
from data_builder.spatial_foundations import (OUTPUT, TASKS, QUADS, SIZE, GUARD, AREA_TOLERANCE,
    annotate, quadrant, question, region_mask)
from data_builder.spatial_smoke import sha, write_json
from data_builder.spatial_smoke_geometry import gain, pixel_areas, view_mask


def validate(root):
    manifest = json.loads((root/'manifest.json').read_text())
    source = Path(manifest['source_dataset'])
    assert file_hashes(source)==manifest['source_files'], 'Source v2 changed'
    source_manifest = json.loads((source/'manifest.json').read_text())
    source_pairs = {p['id']:p for p in json.loads((source/'pairs.json').read_text())}
    assert manifest['sources']==source_manifest['sources']
    assert json.loads((root/'panorama_reservation.json').read_text())==json.loads((source/'panorama_reservation.json').read_text())
    items = manifest['samples']
    assert len(items)==len({s['id'] for s in items})==100
    assert Counter(s['task'] for s in items)==dict.fromkeys(TASKS,50)
    rows = {t:[json.loads(s) for s in (root/f'{t}.jsonl').read_text().splitlines()] for t in TASKS}
    assert all(len(r)==50 for r in rows.values())
    assert [json.loads(s) for s in (root/'all.jsonl').read_text().splitlines()]==sum(rows.values(),[])
    metas = {}
    labels = {t:Counter() for t in TASKS}
    positions = {t:defaultdict(Counter) for t in TASKS}
    answer_positions = {t:defaultdict(Counter) for t in TASKS}
    single_purities,double_gaps,absolute_gaps,area_diffs,resolution_errors = [],[],[],[],[]
    history_ids = set()
    def image(relative,size):
        path=(root/relative).resolve()
        assert path.is_relative_to(root)
        with Image.open(path) as im:
            assert im.size==size
            return np.array(im)
    for number,item in enumerate(items):
        m=json.loads((root/item['metadata']).read_text())
        metas[m['id']]=m
        assert m['id']==item['id'] and m['task']==item['task'] and m['pair_id']==item['pair_id']
        assert m['dataset_kind']=='spatial_foundations' and m['dataset_name']==OUTPUT.name
        original_path=source/'metadata'/f"{m['source_state_id']}.json"
        original=json.loads(original_path.read_text())
        assert sha(original_path)==m['source_metadata_sha256']
        assert m['source_state_id'] not in history_ids
        history_ids.add(m['source_state_id'])
        for key in ('source','poses','initial_yaw','current_pose'):
            assert m[key]==original[key]
        assert sha(root/m['egosphere'])==sha(source/original['egosphere'])
        assert sha(root/m['history_mask'])==sha(source/original['history_mask'])
        assert m['mask_size']==list(SIZE)
        hist=image(m['history_mask'],SIZE)>0
        computed=np.zeros(SIZE[::-1],bool)
        high=np.zeros((960,1920),bool)
        for pose in m['poses']:
            computed|=view_mask(*pose,m['initial_yaw'],*SIZE)
            high|=view_mask(*pose,m['initial_yaw'],1920,960)
        assert np.array_equal(hist,computed)
        base=image(m['egosphere'],(1920,960))
        small=np.array(Image.fromarray(base).resize(SIZE,Image.Resampling.BOX))
        assert len(m['regions'])==(1 if m['task']==TASKS[0] else 2)
        expected_names=['R'] if m['task']==TASKS[0] else ['A','B']
        assert [r['name'] for r in m['regions']]==expected_names
        for region in m['regions']:
            box=region['bbox']
            a,b,c,d=box
            assert all(type(v) is int for v in box) and 0<=a<c<=SIZE[0] and 0<=b<d<=SIZE[1]
            assert d-b==12
            assert quadrant(box)==region['quadrant'] and region['quadrant'] in QUADS
            positions[m['task']][region['name']][region['quadrant']]+=1
            mask=region_mask(box)
            assert np.array_equal(image(region['mask'],SIZE)>0,mask)
            for h,size,stored in ((hist,SIZE,region),(high,(1920,960),region['high_resolution'])):
                rmask=region_mask(box,size)
                values=gain(h,rmask)
                area=float((rmask*pixel_areas(*size)).sum())
                for key,value in dict(area_sr=area,unobserved_fraction=values['new_fraction'],
                    observed_fraction=values['overlap_fraction'],unobserved_area_sr=values['new_area_sr']).items():
                    assert abs(stored[key]-value)<1e-12
            resolution_errors.append(abs(region['unobserved_fraction']-region['high_resolution']['unobserved_fraction']))
            known=mask & hist
            known_area=float((known*pixel_areas(*SIZE)).sum())
            if known_area>1e-12:
                visible=float(((known & (small.max(axis=2)>18))*pixel_areas(*SIZE)).sum())/known_area
                assert visible>=.8-1e-10
        if m['task']==TASKS[0]:
            region=m['regions'][0]
            for frac in (region['unobserved_fraction'],region['high_resolution']['unobserved_fraction']):
                assert frac<=.01 if m['answer']=='1' else frac>=.99
                single_purities.append(1-frac if m['answer']=='1' else frac)
            expanded=[a-GUARD,b-GUARD,c+GUARD,d+GUARD]
            guarded=gain(hist,region_mask(expanded))['new_fraction']
            assert guarded<1e-9 if m['answer']=='1' else guarded>1-1e-9
        else:
            a,b=m['regions']
            assert (a['bbox'][2]+6<=b['bbox'][0] or b['bbox'][2]+6<=a['bbox'][0] or
                    a['bbox'][3]+6<=b['bbox'][1] or b['bbox'][3]+6<=a['bbox'][1])
            low_fracs=sorted(r['unobserved_fraction'] for r in m['regions'])
            assert .1-1e-12<=low_fracs[0]<=.3+1e-12 and .7-1e-12<=low_fracs[1]<=.9+1e-12
            for key in (None,'high_resolution'):
                rs=m['regions'] if key is None else [r[key] for r in m['regions']]
                areas=[r['area_sr'] for r in rs]
                unknown=[r['unobserved_area_sr'] for r in rs]
                fracs=[r['unobserved_fraction'] for r in rs]
                assert max(areas)>0 and abs(areas[0]-areas[1])/max(areas)<=AREA_TOLERANCE+1e-12
                assert str(np.argmax(unknown)+1)==m['answer']==str(np.argmax(fracs)+1)
                assert all(0<f<1 for f in fracs)
                if key:
                    gap=abs(fracs[0]-fracs[1])
                    assert gap>=.35 and abs(unknown[0]-unknown[1])/max(areas)>=.30
                    double_gaps.append(gap);absolute_gaps.append(abs(unknown[0]-unknown[1])/max(areas))
                    area_diffs.append(abs(areas[0]-areas[1])/max(areas))
        assert np.array_equal(image(m['region_image'],(1920,960)),annotate(base,m['regions']))
        row=rows[m['task']][item['row']]
        assert row=={'images':[m['region_image']],'conversations':[{'from':'human','value':question(m['task'])},{'from':'gpt','value':m['answer']}]}
        assert m['question']==question(m['task'])
        labels[m['task']][m['answer']]+=1
        target=m['regions'][0] if m['task']==TASKS[0] else m['regions'][int(m['answer'])-1]
        answer_positions[m['task']][m['answer']][target['quadrant']]+=1
        if (number+1)%25==0: print(f'Validated {number+1}/100',flush=True)
    contexts=json.loads((root/'matched_contexts.json').read_text())
    assert len(contexts)==len({p['id'] for p in contexts})==50
    assert Counter(p['task'] for p in contexts)==dict.fromkeys(TASKS,25)
    assert {p['source_pair_id'] for p in contexts}==set(source_pairs)
    covered=[]
    for p in contexts:
        a,b=[metas[s] for s in p['states']]
        assert a['mate_id']==b['id'] and b['mate_id']==a['id']
        assert a['task']==b['task']==p['task'] and a['pair_id']==b['pair_id']==p['id']
        assert a['source_pair_id']==b['source_pair_id']==p['source_pair_id']
        assert a['source']==b['source'] and a['question']==b['question']
        assert a['initial_yaw']==b['initial_yaw'] and a['current_pose']==b['current_pose']
        assert a['poses'][0]==b['poses'][0]
        assert {a['source_state_id'],b['source_state_id']}==set(source_pairs[p['source_pair_id']]['states'])
        assert {a['answer'],b['answer']}=={'1','2'}
        assert [(r['name'],r['bbox']) for r in a['regions']]==[(r['name'],r['bbox']) for r in b['regions']]
        assert sha(root/a['egosphere'])!=sha(root/b['egosphere'])
        covered.extend(p['states'])
    assert len(set(covered))==100 and set(covered)==set(metas)
    expected_histories={sid for p in source_pairs.values() for sid in p['states']}
    assert history_ids==expected_histories
    audits={}
    for task in TASKS:
        assert labels[task]=={'1':25,'2':25}
        text=defaultdict(Counter);geometry=defaultdict(Counter)
        for m in metas.values():
            if m['task']!=task: continue
            text[m['question']][m['answer']]+=1
            signature=tuple((r['name'],tuple(r['bbox'])) for r in m['regions'])
            geometry[signature][m['answer']]+=1
        text_bound=sum(max(v.values()) for v in text.values())/50
        geometry_bound=sum(max(v.values()) for v in geometry.values())/50
        assert text_bound==geometry_bound==.5
        for counts in positions[task].values():
            assert set(counts)==set(QUADS) and max(counts.values())-min(counts.values())<=2
        audits[task]=dict(text_only_oracle_accuracy_upper_bound=text_bound,box_geometry_only_oracle_accuracy_upper_bound=geometry_bound)
    assert answer_positions[TASKS[0]]['1']==answer_positions[TASKS[0]]['2']
    winner_positions=sum(answer_positions[TASKS[1]].values(),Counter())
    assert set(winner_positions)==set(QUADS) and max(winner_positions.values())-min(winner_positions.values())<=1
    assert file_hashes(source)==manifest['source_files']
    result=dict(result='passed',records=100,source_states=100,source_panorama_count=len({m['source']['id'] for m in metas.values()}),
        task_counts=dict(Counter(m['task'] for m in metas.values())),answers={t:dict(c) for t,c in labels.items()},
        region_position_quadrants={t:{name:dict(c) for name,c in regions.items()} for t,regions in positions.items()},
        target_position_by_answer={t:{label:dict(c) for label,c in groups.items()} for t,groups in answer_positions.items()},
        comparison_winner_quadrants=dict(winner_positions),matched_contexts=50,minimum_single_region_purity=min(single_purities),
        high_resolution_minimum_comparison_fraction_gap=min(double_gaps),
        high_resolution_minimum_normalized_area_gap=min(absolute_gaps),maximum_pair_area_difference=max(area_diffs),
        maximum_resolution_fraction_difference=max(resolution_errors),source_v2_unchanged=True,source_files_checked=len(manifest['source_files']),
        shortcut_audit=audits,model_inference_or_training=False,
        checks=['all 100 original histories/images and masks reused exactly','all region masks and spherical labels at 480x240 and 1920x960',
                'uniform annotation reconstruction on all images','single-region guard purity and visible observed-content filter',
                'two partially observed regions with near-equal area, clear comparison gap and nonoverlap',
                'balanced labels/positions and identical-geometry opposite-label controls','source v2 SHA-256 preservation'],
        limitations=['ERP rectangle boundaries use a raster grid; history boundary labels are resolution-checked.',
                     'Only these retained histories; no claim about unseen-scene or pretraining isolation.',
                     'The matched context and common source panoramas must remain together in any future split.'])
    write_json(root/'validation.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=OUTPUT)
    validate(p.parse_args().dataset.resolve())

if __name__=='__main__':
    main()
