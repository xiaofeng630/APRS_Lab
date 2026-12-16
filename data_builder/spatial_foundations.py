"""Build 100 mask-labelled basic spatial diagnostics from frozen v2 histories."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import shutil

import cv2
import numpy as np
from PIL import Image

from data_builder.action_reasoning_v2 import OUTPUT as V2, file_hashes, history_mask
from data_builder.spatial_smoke import sha, write_image, write_json
from data_builder.spatial_smoke_geometry import gain, pixel_areas
from data_builder.spherical_bench import SIZE, jsonl

OUTPUT = Path('datasets/APRS_Spatial_Foundations_Smoke_v1')
TASKS = ('region_observation_status', 'unobserved_region_comparison')
QUADS = ('NW','NE','SW','SE')
COLOR = (255,190,40)
GUARD = 2
AREA_TOLERANCE = .03


def box_geometry():
    """9-degree-high ERP rectangles, with longitude width adjusted for area."""
    xx,yy = np.meshgrid(np.arange(150,331,2),np.arange(36,205,2))
    x,y = xx.ravel(),yy.ravel()
    rows = pixel_areas(*SIZE)[:,0]
    sums = np.cumsum(np.r_[0,rows])
    y0,y1 = y-6,y+6
    target = 12*(sums[126]-sums[114])
    width = np.rint(target/(sums[y1]-sums[y0])).astype(int)
    x0 = x-width//2
    return np.array([x0,y0,x0+width,y1]).T


def rectangle_areas(values,boxes):
    integral = np.pad(values,((1,0),(1,0))).cumsum(0).cumsum(1)
    a,b,c,d = boxes.T
    return integral[d,c]-integral[b,c]-integral[d,a]+integral[b,a]


def pool_fractions(history,boxes):
    rows = pixel_areas(history.shape[1],history.shape[0])[:,0]
    sums = np.cumsum(np.r_[0,rows])
    a,b,c,d = boxes.T
    areas = (sums[d]-sums[b])*(c-a)
    observed = rectangle_areas(history*rows[:,None],boxes)
    return np.clip(1-observed/areas,0,1),areas


def quadrant(box):
    x0,y0,x1,y1 = box
    if x1<=SIZE[0]//2: horizontal='W'
    elif x0>=SIZE[0]//2: horizontal='E'
    else: return None
    if y1<=SIZE[1]//2: vertical='N'
    elif y0>=SIZE[1]//2: vertical='S'
    else: return None
    return vertical+horizontal


def region_mask(box,size=SIZE):
    if size[0]%SIZE[0] or size[1]%SIZE[1]:
        raise ValueError('Region grids must be integer multiples of 480x240')
    sx,sy = size[0]//SIZE[0],size[1]//SIZE[1]
    x0,y0,x1,y1 = box
    mask = np.zeros(size[::-1],bool)
    mask[y0*sy:y1*sy,x0*sx:x1*sx] = True
    return mask


def region_stats(history,box):
    mask = region_mask(box,(history.shape[1],history.shape[0]))
    values = gain(history,mask)
    area = float((mask*pixel_areas(history.shape[1],history.shape[0])).sum())
    return dict(area_sr=area,unobserved_fraction=values['new_fraction'],
                observed_fraction=values['overlap_fraction'],unobserved_area_sr=values['new_area_sr'])


def annotate(image,regions):
    rgb = image.copy()
    sx,sy = rgb.shape[1]//SIZE[0],rgb.shape[0]//SIZE[1]
    for region in regions:
        a,b,c,d = region['bbox']
        cv2.rectangle(rgb,(a*sx,b*sy),(c*sx-1,d*sy-1),COLOR,2,cv2.LINE_AA)
        cv2.putText(rgb,region['name'],(a*sx,b*sy-7),cv2.FONT_HERSHEY_SIMPLEX,.75,COLOR,2,cv2.LINE_AA)
    return rgb


def question(task):
    prefix = ('<image>\nThis is an equirectangular historical image. Unknown areas are black; '
              'observed pixels may also be dark. Ignore the gray grid, colored outlines and letters; '
              'judge the image content inside the outlined regions. ')
    if task==TASKS[0]:
        return prefix+'Is region R already observed? Output only 1 for observed or 2 for unobserved.'
    return prefix+('Which region contains more unobserved spherical area, A or B? '
                   'The two regions have nearly equal spherical areas. Output only 1 for A or 2 for B.')


def pair_options(root,pair,boxes):
    metas = [json.loads((root/'metadata'/f'{sid}.json').read_text()) for sid in pair['states']]
    histories, images = [], []
    for m in metas:
        with Image.open(root/m['history_mask']) as im:
            histories.append(np.array(im)>0)
        with Image.open(root/m['egosphere']) as im:
            images.append(np.array(im.convert('RGB').resize(SIZE,Image.Resampling.BOX)))
    return dict(pair=pair,metas=metas,**region_options(histories,images,boxes))


def region_options(histories, images, boxes):
    """Find robust matched regions in two masks and their rendered histories."""
    fractions,guards,visibility = [],[],[]
    expanded = boxes+np.array([-GUARD,-GUARD,GUARD,GUARD])
    for hist,small in zip(histories,images):
        frac,areas = pool_fractions(hist,boxes)
        fractions.append(frac)
        guards.append(pool_fractions(hist,expanded)[0])
        observed = rectangle_areas(hist*pixel_areas(*SIZE),boxes)
        bright = rectangle_areas((hist & (small.max(axis=2)>18))*pixel_areas(*SIZE),boxes)
        visibility.append(np.divide(bright,observed,out=np.zeros_like(bright),where=observed>1e-12))
    f,g = fractions
    fg,gg = guards
    visible0,visible1 = visibility
    quads = np.array([quadrant(b) or '' for b in boxes])
    single = (((fg<1e-9)&(gg>1-1e-9)&(visible0>=.8)) |
              ((gg<1e-9)&(fg>1-1e-9)&(visible1>=.8)))
    singles = {q:np.flatnonzero(single & (quads==q)).tolist() for q in QUADS}
    aa = np.flatnonzero((f>=.70)&(f<=.90)&(g>=.10)&(g<=.30)&(visible0>=.8)&(visible1>=.8)&(quads!=''))
    bb = np.flatnonzero((g>=.70)&(g<=.90)&(f>=.10)&(f<=.30)&(visible0>=.8)&(visible1>=.8)&(quads!=''))
    doubles = defaultdict(list)
    if len(aa) and len(bb):
        a,b = boxes[aa],boxes[bb]
        separate = ((a[:,None,2]+6<=b[None,:,0]) | (b[None,:,2]+6<=a[:,None,0]) |
                    (a[:,None,3]+6<=b[None,:,1]) | (b[None,:,3]+6<=a[:,None,1]))
        equal_area = np.abs(areas[aa,None]-areas[bb][None,:])/np.maximum(areas[aa,None],areas[bb][None,:]) <= AREA_TOLERANCE
        ia,ib = np.where(separate & equal_area)
        for i,j in zip(aa[ia],bb[ib]):
            doubles[(quads[i],quads[j])].append((int(i),int(j)))
            doubles[(quads[j],quads[i])].append((int(j),int(i)))
    return dict(singles=singles,doubles=dict(doubles))


def plan(pools,rng):
    """Assign 25 single-region contexts and 25 two-region contexts with quotas."""
    targets = {('S',q):n for q,n in zip(QUADS,(7,6,6,6))}
    targets.update({('A',q):n for q,n in zip(QUADS,(7,6,6,6))})
    targets.update({('B',q):n for q,n in zip(QUADS,(6,7,6,6))})
    modes = {}
    for i,p in enumerate(pools):
        modes[i] = [(('S',q),) for q,indices in p['singles'].items() if indices]
        modes[i] += [(('A',qa),('B',qb)) for (qa,qb),indices in p['doubles'].items() if indices]
    for attempt in range(2000):
        remaining = targets.copy()
        unused = set(modes)
        chosen = []
        while unused:
            feasible = {i:[m for m in modes[i] if all(remaining[k]>0 for k in m)] for i in unused}
            if any(not options for options in feasible.values()): break
            constraints = []
            for k,n in remaining.items():
                if n:
                    candidates = [i for i,options in feasible.items() if any(k in m for m in options)]
                    if len(candidates)<n: break
                    constraints.append((len(candidates)/n,rng.random(),k,candidates))
            else:
                _,_,key,candidates = min(constraints)
                # Prefer histories with fewer remaining uses; randomize ties.
                rng.shuffle(candidates)
                i = min(candidates,key=lambda i:len(feasible[i]))
                options = [m for m in feasible[i] if key in m]
                mode = rng.choice(options)
                chosen.append((i,mode))
                unused.remove(i)
                for k in mode: remaining[k]-=1
                continue
            break
        if not unused and not any(remaining.values()):
            return chosen,attempt+1
    raise ValueError('Could not balance region-position quotas across retained histories')


def build(out,source):
    if out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError('Keep output separate from frozen v2 source')
    if out.exists() and any(out.iterdir()):
        raise ValueError(f'Output must be empty: {out}')
    before = file_hashes(source)
    pairs = json.loads((source/'pairs.json').read_text())
    if len(pairs)!=50:
        raise ValueError('Expected 50 frozen v2 history pairs')
    boxes = box_geometry()
    pools = [pair_options(source,p,boxes) for p in pairs]
    rng = random.Random(20261217)
    choices,attempts = plan(pools,rng)
    out.mkdir(parents=True,exist_ok=True)
    (out/'metadata').mkdir()
    metas,matched = [],[]
    for number,(index,mode) in enumerate(choices):
        p = pools[index]
        task = TASKS[0] if mode[0][0]=='S' else TASKS[1]
        if task==TASKS[0]:
            selected = [rng.choice(p['singles'][mode[0][1]])]
        else:
            selected = list(rng.choice(p['doubles'][(mode[0][1],mode[1][1])]))
        names = ['R'] if task==TASKS[0] else ['A','B']
        group_id = 'regions-'+f'{rng.getrandbits(64):016x}'
        ids = ['spatial-'+f'{rng.getrandbits(64):016x}' for _ in range(2)]
        matched.append(dict(id=group_id,task=task,states=ids,source_pair_id=p['pair']['id']))
        for side,m in enumerate(p['metas']):
            sid = ids[side]
            with Image.open(source/m['history_mask']) as im: hist = np.array(im)>0
            high = history_mask(m['poses'],(1920,960))
            regions = []
            for name,k in zip(names,selected):
                box = boxes[k].tolist()
                mask = write_image(out,f'masks/{sid}-{name}.png',region_mask(box).astype(np.uint8)*255)
                regions.append(dict(name=name,bbox=box,quadrant=quadrant(box),mask=mask,
                                    **region_stats(hist,box),high_resolution=region_stats(high,box)))
            if task==TASKS[0]:
                f,fh = regions[0]['unobserved_fraction'],regions[0]['high_resolution']['unobserved_fraction']
                if max(f,fh)<=.01: answer='1'
                elif min(f,fh)>=.99: answer='2'
                else: raise ValueError('Ambiguous single-region label')
            else:
                areas = [r['unobserved_area_sr'] for r in regions]
                high_areas = [r['high_resolution']['unobserved_area_sr'] for r in regions]
                if np.argmax(areas)!=np.argmax(high_areas): raise ValueError('Region comparison label changed at high resolution')
                answer = str(np.argmax(areas)+1)
                if abs(regions[0]['high_resolution']['unobserved_fraction']-regions[1]['high_resolution']['unobserved_fraction'])<.35:
                    raise ValueError('Ambiguous double-region margin')
            base = f'images/{sid}-history.png'
            (out/'images').mkdir(exist_ok=True)
            shutil.copyfile(source/m['egosphere'],out/base)
            hp = f'masks/{sid}-history.png'
            shutil.copyfile(source/m['history_mask'],out/hp)
            with Image.open(out/base) as im: rgb = np.array(im.convert('RGB'))
            marked = write_image(out,f'images/{sid}-regions.png',annotate(rgb,regions))
            meta = dict(id=sid,dataset_name=OUTPUT.name,dataset_kind='spatial_foundations',task=task,
                pair_id=group_id,mate_id=ids[1-side],source_pair_id=p['pair']['id'],source_state_id=m['id'],
                source_metadata_sha256=sha(source/'metadata'/f'{m["id"]}.json'),source=m['source'],
                poses=m['poses'],initial_yaw=m['initial_yaw'],current_pose=m['current_pose'],
                mask_size=list(SIZE),egosphere=base,region_image=marked,history_mask=hp,regions=regions,
                question=question(task),answer=answer)
            write_json(out/f'metadata/{sid}.json',meta)
            metas.append(meta)
        print(f'Built matched context {number+1}/50',flush=True)
    rng.shuffle(metas)
    rows = {t:[] for t in TASKS}
    items = []
    for m in metas:
        row = {'images':[m['region_image']],'conversations':[{'from':'human','value':m['question']},
                {'from':'gpt','value':m['answer']}]}
        items.append(dict(id=m['id'],task=m['task'],pair_id=m['pair_id'],row=len(rows[m['task']]),metadata=f'metadata/{m["id"]}.json'))
        rows[m['task']].append(row)
    for task in TASKS: jsonl(out/f'{task}.jsonl',rows[task])
    jsonl(out/'all.jsonl',sum(rows.values(),[]))
    write_json(out/'dataset_info.json',{t:{'file_name':t+'.jsonl','formatting':'sharegpt','columns':{'messages':'conversations','images':'images'}} for t in (*TASKS,'all')})
    write_json(out/'matched_contexts.json',matched)
    manifest = json.loads((source/'manifest.json').read_text())
    write_json(out/'panorama_reservation.json',json.loads((source/'panorama_reservation.json').read_text()))
    if before!=file_hashes(source): raise ValueError('Source v2 changed during construction')
    write_json(out/'manifest.json',dict(name=OUTPUT.name,seed=20261217,source_dataset=str(source),source_files=before,
        sources=manifest['sources'],samples=items,states=100,records=100,matched_contexts=50,selection_attempts=attempts,
        single_observed_threshold=.99,single_unobserved_threshold=.99,guard_cells=GUARD,
        double_unknown_fraction_ranges=[[.10,.30],[.70,.90]],high_resolution_minimum_fraction_gap=.35,area_tolerance=AREA_TOLERANCE))
    (out/'README.md').write_text('APRS Spatial Foundations Smoke v1\n\n100 existing v2 history states from all 50 retained history pairs; '
        '50 single-region decisions and 50 two-region comparisons. One annotated history image per input. '
        'Single answers: 1 observed, 2 unobserved; double answers: 1 A, 2 B. '
        'Each task is balanced 25/25. Matched contexts reuse identical boxes and questions on opposite historical states '
        'with flipped labels, blocking text/box-geometry-only strategies. Clean source histories are copied unchanged; '
        'only uniform outlines and R/A/B letters are added to model inputs. Labels use geometric masks and spherical areas, '
        'not RGB blackness. Dark observed regions are filtered for visible-content clarity. '
        'Single regions are pure on a two-cell guard at 480x240, and >=99% observed or unobserved at both resolutions. '
        'Double regions are both partially observed, with new fractions .10-.30 vs .70-.90 at 480x240 and a >=.35 gap '
        'at 1920x960. Region areas differ by <=3%; labels rank absolute new spherical area and agree with fractions. '
        'Boxes are ERP rectangles about 9 degrees high, width adjusted by latitude for area; margins are rasterized. '
        'Masks/metadata/clean histories/matched context information are offline inspection only. '
        'Never split the two histories of a matched context or shared source panoramas across train/test. '
        'All source v2 files are SHA-256 checked before/after. No training or model inference.\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=OUTPUT)
    p.add_argument('--source',type=Path,default=V2)
    a=p.parse_args()
    build(a.output.resolve(),a.source.resolve())

if __name__=='__main__':
    main()
