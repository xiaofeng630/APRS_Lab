"""Use the existing Qwen4-Max non-thinking transport on the frozen v2 inputs."""
import argparse
import json
import os
from pathlib import Path
import time

from data_builder.action_reasoning_v2 import OUTPUT as DATASET
from data_builder.spatial_smoke import sha
from data_builder.teacher import lock_directory
from data_builder.token_plan import BASE_URL, MODEL, token_plan_client
from evaluation import OUTPUT, write_json
from evaluation.action_reasoning_smoke import aggregate, fingerprints, score
from evaluation.action_reasoning_v2 import read_samples, report
from evaluation.spherical_bench import load_remote
from models.client import load_api_key
from models.inference import IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS

BASELINE = OUTPUT/'action_reasoning_smoke_v2/base4b'
PREVIOUS = OUTPUT/'spherical_bench_v1/qwen4-max/run.json'
DESCRIPTION = ('Qwen4-Max Token Plan，非思考模式enable_thinking=false、temperature=0、64输出token，'
               '不启用JSON模式。图像预算65536–737280像素，沿用Base的预处理、问题和严格编号评分；并发4。'
               '远端内部版本、精度与图像处理不完全可控。')


def load_records(folder,samples,*,require_complete=False):
    records = {p.stem:json.loads(p.read_text()) for p in folder.glob('*.json')}
    ids = {s['id'] for s in samples}
    if not records.keys() <= ids or (require_complete and records.keys()!=ids):
        raise ValueError('Unexpected or incomplete sample records')
    for s in samples:
        if s['id'] in records:
            row = records[s['id']]
            if (any(row[k]!=v for k,v in s.items())
                    or any(row[k]!=v for k,v in score(row['raw_output'],s['label'],s['gains']).items())):
                raise ValueError('Saved input or scoring mismatch: '+s['id'])
    return records


def setup(root,baseline,previous):
    samples,pairs = read_samples(root)
    base = json.loads((baseline/'run.json').read_text())
    prior = json.loads(previous.read_text())
    hashes = fingerprints(root)
    if base['files']!=hashes or base['dataset']!=str(root):
        raise ValueError('Dataset changed since Base 4B evaluation')
    load_records(baseline/'samples',samples,require_complete=True)
    expected = dict(model=MODEL,endpoint=BASE_URL,max_new_tokens=64,temperature=0,
                    enable_thinking=False,image_budget=[IMAGE_MIN_PIXELS,IMAGE_MAX_PIXELS])
    if any(prior[k]!=v for k,v in expected.items()) or 'response_format' in prior:
        raise ValueError('Previous Qwen4-Max non-thinking configuration differs')
    if base['max_new_tokens']!=64 or base['image_budget']!=expected['image_budget'] or base['parser']!='strict_single_option_v1':
        raise ValueError('Base input/scoring configuration differs')
    smoke_ids = base['smoke_ids']
    if len(smoke_ids)!=8 or not set(smoke_ids)<={s['id'] for s in samples}:
        raise ValueError('Expected the same eight Base smoke inputs')
    config = dict(expected,dataset=str(root),files=hashes,concurrency=4,batch_size=4,
                  baseline=str(baseline),baseline_run_sha256=sha(baseline/'run.json'),
                  previous_qwen4_run=str(previous),previous_qwen4_run_sha256=sha(previous),
                  parser=base['parser'],pair_scoring=base['pair_scoring'],smoke_ids=smoke_ids,
                  transport='evaluation.spherical_bench.load_remote',json_mode=False)
    return config,samples,pairs


def run(args):
    root,output,baseline,previous = (p.resolve() for p in (args.dataset,args.output,args.baseline,args.previous))
    if output.is_relative_to(root) or root.is_relative_to(output) or output.is_relative_to(baseline) or baseline.is_relative_to(output):
        raise ValueError('Keep results separate from dataset and Base results')
    config,samples,pairs = setup(root,baseline,previous)
    by_id = {s['id']:s for s in samples}
    smoke = [by_id[sid] for sid in config['smoke_ids']]
    phases = [smoke] if args.smoke_only else [smoke,[s for s in samples if s['id'] not in config['smoke_ids']]]
    with lock_directory(output):
        path = output/'run.json'
        if path.exists() and json.loads(path.read_text())!=config:
            raise ValueError('Run configuration changed; use new output directory')
        write_json(path,config)
        folder = output/'samples'
        folder.mkdir(exist_ok=True)
        results = load_records(folder,samples)
        pending = any(s['id'] not in results for phase in phases for s in phase)
        key = (os.environ.get('DASHSCOPE_API_KEY') or load_api_key(args.credentials,'remote')) if pending else None
        client = token_plan_client(key,90) if pending else None
        try:
            infer = load_remote(client,key,json_mode=False) if pending else None
            for phase_index,phase in enumerate(phases):
                todo = [s for s in phase if s['id'] not in results]
                for i in range(0,len(todo),config['batch_size']):
                    batch = todo[i:i+config['batch_size']]
                    start = time.monotonic()
                    for s,raw in zip(batch,infer(batch,root),strict=True):
                        row = dict(s,raw_output=raw,**score(raw,s['label'],s['gains']),
                                   batch_elapsed_seconds=time.monotonic()-start)
                        write_json(folder/(s['id']+'.json'),row)
                        results[s['id']] = row
                        print(f"{len(results)}/300 {s['task']}/{s['variant']} {s['id']} raw={raw!r} correct={row['correct']}",flush=True)
                    report(output,samples,pairs,results,model_name='Qwen4-Max (non-thinking)',inference_description=DESCRIPTION)
                if phase_index==0:
                    smoke_rows = [results[s['id']] for s in smoke]
                    if not all(r['valid'] for r in smoke_rows):
                        raise RuntimeError('Smoke failed: all eight outputs must be valid option numbers')
                    write_json(output/'smoke.json',dict(passed=True,ids=config['smoke_ids'],**aggregate(smoke_rows)))
                    print('Qwen4-Max smoke passed: 8/8 valid; prompts/scoring unchanged.',flush=True)
            summary = report(output,samples,pairs,results,model_name='Qwen4-Max (non-thinking)',inference_description=DESCRIPTION)
            if fingerprints(root)!=config['files']:
                raise RuntimeError('Dataset changed during remote evaluation')
            write_json(output/'integrity.json',dict(dataset_unchanged=True,files_checked=len(config['files']),
                       completed=len(results),base_inputs_and_scoring_match=True,previous_non_thinking_mode_match=True))
            print(json.dumps(summary,indent=2),flush=True)
        finally:
            if client is not None:
                client.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=DATASET)
    p.add_argument('--output',type=Path,default=OUTPUT/'action_reasoning_smoke_v2/qwen4-max')
    p.add_argument('--baseline',type=Path,default=BASELINE)
    p.add_argument('--previous',type=Path,default=PREVIOUS)
    p.add_argument('--credentials',type=Path,default=Path('configs/token_plan.local.json'))
    p.add_argument('--smoke-only',action='store_true')
    run(p.parse_args())

if __name__=='__main__':
    main()
