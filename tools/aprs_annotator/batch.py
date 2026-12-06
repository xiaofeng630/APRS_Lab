"""Batch construction of independently leveled, flat ERP search samples."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image
from data_builder.teacher import lock_directory, remote_connection, read_attempts, write_attempt
from data_builder.aprs_search import request_once
from models.client import _session
from . import build_dataset as base
from .auto_level import estimate_vertical
from .leveling import save_leveled_erp
from .session import write_json


def link(source, target):
    try: os.link(source, target)
    except OSError: shutil.copyfile(source, target)


def run(args):
    start = time.perf_counter()
    source, output = args.dataset.resolve(), args.output.resolve()
    if source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError('输入和输出目录必须分开')
    images = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in base.IMAGE_FORMATS)
    if args.limit: images = images[:args.limit]
    camera = base.camera_config(args.hfov,args.vfov,args.rgb_width,args.rgb_height,1)
    settings = {'source':str(source),'camera':camera,'threshold':args.min_visible_ratio,
                'model':args.model,'estimator_version':1,'prompt_sha256':sha256(base.PROMPT.encode()).hexdigest()}
    with lock_directory(output), ExitStack() as stack:
        config = output/'config.json'
        if config.exists() and json.loads(config.read_text()) != settings:
            raise ValueError('输出配置已变化，请使用新的输出目录')
        write_json(config, settings)
        for folder in ('samples','panoramas','annotations','failed'): (output/folder).mkdir(exist_ok=True)
        connection = None
        def request(panorama, journal):
            nonlocal connection
            if connection is None:
                endpoint,key = remote_connection(args.api_config or base.TOKEN_PLAN_CONFIG,args.base_url or base.TOKEN_PLAN_URL)
                connection = stack.enter_context(_session(key)),endpoint,key
            for retry in range(args.retries+1):
                path = journal.parent / f'{len(list(journal.parent.glob("*.json")))+1:06d}.json'
                write_attempt(path,{'model':args.model,'requested':True,'usage':None,'elapsed_seconds':None,'status':'in_progress'},None)
                print(f'  教师 API，尝试 {retry+1}',flush=True)
                record,raw = request_once(*connection,base.request_body(panorama,args.model),args.timeout)
                record.pop('analysis',None)
                record['status']='failed' if 'error' in record else 'received'
                write_attempt(path,record,raw)
                if 'error' not in record: return {'record':record,'raw':raw}
                if retry<args.retries: time.sleep(min(2**retry*3,30))
            raise ValueError(record['error'])
        results=[]
        seen_sources=set()
        next_id=max([int(p.name.split('_')[1]) for p in (output/'samples').glob('sample_*')]+[0])+1
        for index,path in enumerate(images,1):
            print(f'[{index}/{len(images)}] {path.name}',flush=True)
            key=sha256(path.read_bytes()).hexdigest()
            if key in seen_sources:
                results.append({'source':str(path),'sha256':key,'status':'duplicate'})
                print('  完全相同的原图，复用既有样本',flush=True)
                continue
            seen_sources.add(key)
            directory=output/'panoramas'/key
            directory.mkdir(exist_ok=True)
            annotations=output/'annotations'/key
            annotations.mkdir(exist_ok=True)
            result={'source':str(path),'sha256':key,'status':'failed'}
            try:
                with Image.open(path) as im:
                    if im.width!=2*im.height: raise ValueError('需要标准 2:1 ERP')
                    panorama=np.array(im.convert('RGB'))
                report_path=directory/'leveling.json'
                report=json.loads(report_path.read_text()) if report_path.exists() else estimate_vertical(panorama)
                report['source_sha256']=key
                write_json(report_path,report)
                result['leveling']=report
                print(f'  水平校正 {report["status"]}，偏差 {report.get("tilt_deg")}，可信度 {report.get("confidence")}',flush=True)
                if report['status']!='accepted':
                    result['status']='review'
                    raise ValueError('竖直结构可信度不足，待人工检查')
                leveled=directory/'panorama.png'
                if not leveled.exists():
                    if report['resampled']: save_leveled_erp(panorama,np.array(report['old_to_leveled_rotation_matrix']),leveled)
                    else: Image.fromarray(panorama).save(leveled,compress_level=3)
                with Image.open(leveled) as im: panorama=np.array(im)
                attempts=read_attempts(annotations)
                (annotations/'attempts').mkdir(exist_ok=True)
                annotation=base.cached_annotations(annotations,panorama.shape[1],panorama.shape[0],attempts,request,panorama)
                print(f'  标注候选 {len(annotation["targets"])+len(annotation["rejected"])}',flush=True)
                exported,_=base.export_views(panorama,path,annotation,directory,camera,args.min_visible_ratio,leveled)
                names=[]
                for old in exported['samples']:
                    staged=directory/'samples'/old
                    identity=key+':'+old
                    existing=next((p for p in (output/'samples').glob('sample_*') if (p/'meta.json').exists() and json.loads((p/'meta.json').read_text()).get('identity')==identity),None)
                    if existing and all((existing/f).is_file() for f in ('panorama.png','initial_rgb.jpg','final_rgb.jpg','prompt.txt','meta.json')):
                        names.append(existing.name); continue
                    final=existing or output/'samples'/f'sample_{next_id:06d}'
                    if not existing: next_id+=1
                    temp=output/'samples'/('.'+final.name)
                    if temp.exists(): shutil.rmtree(temp)
                    temp.mkdir()
                    for f in ('initial_rgb.jpg','final_rgb.jpg','prompt.txt'): link(staged/f,temp/f)
                    link(leveled,temp/'panorama.png')
                    meta=json.loads((staged/'meta.json').read_text())
                    write_json(temp/'meta.json',{**meta,'identity':identity,'sample_id':final.name,'correction':report})
                    if final.exists(): shutil.rmtree(final)
                    temp.rename(final); names.append(final.name)
                reasons=Counter(x['reason'] for x in annotation['rejected']+exported['filtered'])
                result.update(status='completed',candidates=len(annotation['targets'])+len(annotation['rejected']),samples=names,filter_reasons=dict(reasons))
                (output/'failed'/(key+'.json')).unlink(missing_ok=True)
                print(f'  保留 {len(names)}，过滤 {sum(reasons.values())}',flush=True)
            except Exception as error:
                result['error']=str(error)
                write_json(output/'failed'/(key+'.json'),result)
                print(f'  {error}',flush=True)
            results.append(result)
            attempts=[a for d in (output/'annotations').iterdir() for a in read_attempts(d)]
            summary={'original_panoramas':len(images),'successful_leveling':sum(r.get('leveling',{}).get('status')=='accepted' for r in results),
                     'failed_or_review_leveling':sum(r.get('leveling',{}).get('status')!='accepted' and r['status']!='duplicate' for r in results),
                     'elapsed_seconds':time.perf_counter()-start,'candidate_targets':sum(r.get('candidates',0) for r in results),
                     'valid_samples':sum(len(r.get('samples',[])) for r in results),
                     'filter_reasons':dict(sum((Counter(r.get('filter_reasons',{})) for r in results),Counter())),
                     **base.usage_summary(attempts),'images':results}
            write_json(output/'summary.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--model',default=base.DEFAULT_MODEL)
    parser.add_argument('--api-config',type=Path)
    parser.add_argument('--base-url')
    parser.add_argument('--timeout',type=float,default=180)
    parser.add_argument('--retries',type=int,default=2)
    parser.add_argument('--hfov',type=float,default=base.HFOV)
    parser.add_argument('--vfov',type=float,default=base.VFOV)
    parser.add_argument('--rgb-width',type=int,default=1920)
    parser.add_argument('--rgb-height',type=int,default=1080)
    parser.add_argument('--min-visible-ratio',type=float,default=.8)
    args=parser.parse_args()
    if not 0<=args.min_visible_ratio<=1 or args.retries<0 or args.timeout<=0: parser.error('无效阈值或重试参数')
    Image.MAX_IMAGE_PIXELS=None
    run(args)

if __name__=='__main__': main()
