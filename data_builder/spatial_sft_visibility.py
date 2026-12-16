"""Reject poorly visible gain contexts while preserving matched text controls."""
from collections import defaultdict
from copy import deepcopy
import random

import numpy as np
from PIL import Image

from camera.hikvision import pan_delta
from data_builder.action_reasoning_smoke import candidate_overlay
from data_builder.action_reasoning_v2 import history_mask, render_history
from data_builder.spatial_smoke import write_image, write_json
from data_builder.spatial_smoke_geometry import pixel_areas, view_mask


def visible_fraction(clean,history,future):
    small=np.asarray(Image.fromarray(clean).resize((480,240),Image.Resampling.BOX))
    weights=(history & future)*pixel_areas(480,240)
    return float((weights*(small.max(axis=2)>18)).sum()/weights.sum())


def ensure_gain_visibility(root,metas,threshold=.8):
    """Rotate whole five-way contexts, never change actions/labels/source split."""
    from data_builder.spatial_sft import gain_question
    groups=defaultdict(list)
    for m in metas:
        if m['task']=='observation_gain_prediction':groups[m['group_id']].append(m)
    changed=0;minimum=1.0
    for number,(gid,part) in enumerate(sorted(groups.items())):
        values=[]
        for m in part:
            with Image.open(root/m['egosphere']) as im:clean=np.asarray(im.convert('RGB'))
            h=history_mask(m['poses'])
            values.append(visible_fraction(clean,h,view_mask(*m['candidates'][0]['pose'],m['initial_yaw'],480,240)))
        accepted=None
        if min(values)<threshold:
            with Image.open(part[0]['source']['path']) as im:pano=np.asarray(im.convert('RGB'))
            offsets=list(range(5,360,5));random.Random(gid).shuffle(offsets)
            for offset in offsets:
                trial=deepcopy(part);rendered=[];trial_values=[];cache={}
                for m in trial:
                    m['poses']=[[pan_delta(p[0]+offset,0),p[1]] for p in m['poses']]
                    m['initial_yaw']=m['poses'][0][0];m['current_pose']=m['poses'][-1]
                    c=m['candidates'][0];c['pose']=[pan_delta(c['pose'][0]+offset,0),c['pose'][1]]
                    clean,_=render_history(pano,m['poses'],cache)
                    h=history_mask(m['poses'])
                    value=visible_fraction(clean,h,view_mask(*c['pose'],m['initial_yaw'],480,240))
                    rendered.append(clean);trial_values.append(value)
                    if value<threshold:break
                if len(trial_values)==5 and min(trial_values)>=threshold:
                    accepted=trial,rendered;values=trial_values;break
            if accepted is None:
                raise ValueError(f'No visually clear gain context on panorama {part[0]["source"]["id"]}')
            trial,rendered=accepted
            for old,m,clean in zip(part,trial,rendered):
                # A global yaw rotation must leave the initial-centered geometry invariant.
                if not np.array_equal(history_mask(old['poses']),history_mask(m['poses'])):
                    raise ValueError('Yaw rotation changed relative history geometry')
                write_image(root,m['egosphere'],clean)
                write_image(root,m['candidate_fov'],candidate_overlay(clean,m['candidates'],m['initial_yaw']))
                m['question']=gain_question(m)
                old.clear();old.update(m)
            changed+=1
        for m,value in zip(part,values):
            m['visible_observed_future_fraction']=value
            write_json(root/f'metadata/{m["id"]}.json',m)
        minimum=min(minimum,min(values))
        if accepted is not None:
            print(f'Improved gain visibility {number+1}/{len(groups)}; changed groups={changed}',flush=True)
    report=dict(groups=len(groups),rotated_groups=changed,minimum_visible_observed_future_fraction=minimum,
                required_fraction=threshold,brightness_threshold=18)
    write_json(root/'visibility_audit.json',report)
    return report
