"""Smoke-test candidate adapters and report spatial retention after full evaluation."""
import argparse
import json
from pathlib import Path

from configs.paths import ROOT
from data_builder.spatial_smoke import sha
from data_builder.teacher import lock_directory
from evaluation import OUTPUT, write_json
from evaluation import action_reasoning_v2 as actions, spatial_foundations as regions
from evaluation.action_reasoning_smoke import fingerprints
from evaluation.exp014_spatial import OUT as EXP014_RESULTS
from evaluation.spherical_bench import MODEL, load_model
from models.inference import IMAGE_MAX_PIXELS, IMAGE_MIN_PIXELS
from training.runtime import APRS_SMALL_FOV_V4_CONFIG, EXP015_CONFIG, load_config

OUT = OUTPUT / 'spatial_retention'
MODELS = ('base4b', 'EXP013', 'EXP014', 'EXP015')
PROTOCOLS = {'foundations': (regions, regions.ROOT),
             'action_v2': (actions, OUTPUT / 'action_reasoning_smoke_v2')}
SETTINGS = dict(dtype='bfloat16', do_sample=False, max_new_tokens=64, batch_size=2)


def read(path):
    return json.loads(path.read_text())


def adapter_path(model):
    config = APRS_SMALL_FOV_V4_CONFIG if model == 'EXP013' else EXP015_CONFIG
    run = Path(load_config(config)['output_dir'])
    if (read(run / 'metadata.json')['status'] != 'completed'
            or read(run / 'adapter_verification.json')['status'] != 'passed'):
        raise ValueError(f'{model} requires a verified final adapter')
    return run / 'final_adapter'


def context(name):
    suite, root = PROTOCOLS[name]
    dataset = suite.DATASET.resolve()
    samples, pairs = suite.read_samples(dataset)
    hashes = fingerprints(dataset)
    base = root / 'base4b'
    previous = EXP014_RESULTS / 'related_diagnostics' / dataset.name
    ref = read(base / 'run.json')
    for path in (base, previous):
        cfg = read(path / 'run.json')
        if cfg['files'] != hashes or any(cfg[key] != value for key, value in SETTINGS.items()):
            raise ValueError(f'Historical input or inference settings differ: {path}')
    expected_parser = regions.PARSER if suite is regions else 'strict_single_option_v1'
    if ref['parser'] != expected_parser or ref['dataset'] != str(dataset):
        raise ValueError('Historical scoring or dataset differs')
    return suite, dataset, samples, pairs, hashes, base, previous, ref


def score(suite, sample, raw):
    if suite is regions:
        return regions.score(raw, sample['label'])
    return actions.score(raw, sample['label'], sample['gains'])


def records(suite, samples, folder, *, complete=False):
    found = {p.stem: read(p) for p in folder.glob('*.json')}
    ids = {s['id'] for s in samples}
    if not found.keys() <= ids or (complete and found.keys() != ids):
        raise ValueError(f'Incomplete or unexpected records: {folder}')
    for s in samples:
        if s['id'] not in found:
            continue
        r = found[s['id']]
        if any(r[k] != v for k, v in {**s, **score(suite, s, r['raw_output'])}.items()):
            raise ValueError(f'Saved input or score differs: {s["id"]}')
    return found


def summarize(suite, samples, pairs, result, dest, model):
    if suite is regions:
        summary, paired = regions.summarize(result, pairs)
        write_json(dest / 'summary.json', summary)
        write_json(dest / 'history_pairs.json', paired)
        return summary
    return actions.report(dest, samples, pairs, result, model_name=model,
        inference_description='CUDA BF16 · greedy · max 64 new tokens · batch 2 · original prompts',
        smoke_description='烟测复用 Base 烟测样本及其在 EXP014 批次中的相邻样本。')


def run(model, full):
    import torch
    import transformers

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('Native CUDA BF16 required')
    adapter = adapter_path(model)
    weight_sha = sha(adapter / 'adapter_model.safetensors')
    fingerprint = {p.name: sha(p) for p in sorted(MODEL.iterdir()) if p.suffix in ('.json', '.safetensors')}
    env = dict(model=str(MODEL), model_files=fingerprint, device='cuda', threads=8,
        gpu=torch.cuda.get_device_name(0), torch=torch.__version__, transformers=transformers.__version__,
        image_budget=[IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS])
    infer = None
    for name in PROTOCOLS:
        suite, dataset, samples, pairs, hashes, base, previous, ref = context(name)
        if any(ref[k] != value for k, value in env.items()):
            raise ValueError('Environment differs from Base 4B')
        batches = [samples[i:i+2] for i in range(0, len(samples), 2)]
        # Keep the original EXP014 batch partners, including in the smoke subset.
        smoke_ids = set(ref['smoke_ids'])
        smoke = [batch for batch in batches if any(s['id'] in smoke_ids for s in batch)]
        smoke_samples = [s for batch in smoke for s in batch]
        cfg = dict(**env, **SETTINGS, adapter=str(adapter), adapter_sha256=weight_sha,
            adapter_config_sha256=sha(adapter / 'adapter_config.json'), files=hashes, parser=ref['parser'],
            smoke_ids=[s['id'] for s in smoke_samples], dataset=str(dataset),
            base_run_sha256=sha(base / 'run.json'), exp014_run_sha256=sha(previous / 'run.json'))
        dest = OUT / model / name
        with lock_directory(dest):
            run_path = dest / 'run.json'
            if run_path.exists() and read(run_path) != cfg:
                raise ValueError(f'Run configuration changed: {dest}')
            write_json(run_path, cfg)
            folder = dest / 'samples'
            folder.mkdir(exist_ok=True)
            result = records(suite, samples, folder)
            stages = [smoke, [b for b in batches if b not in smoke]] if full else [smoke]
            for stage_index, stage in enumerate(stages):
                for batch in stage:
                    if all(s['id'] in result for s in batch):
                        continue
                    if infer is None:
                        infer = load_model('cuda', 8, max_new_tokens=64, adapter=adapter)
                    for sample, raw in zip(batch, infer(batch, dataset), strict=True):
                        sid = sample['id']
                        result[sid] = dict(sample, raw_output=raw, **score(suite, sample, raw))
                        write_json(folder / f'{sid}.json', result[sid])
                if stage_index == 0:
                    valid = sum(result[s['id']]['valid'] for s in smoke_samples)
                    passed = valid == len(smoke_samples)
                    write_json(dest / 'smoke.json', dict(passed=passed, valid=valid, count=len(smoke_samples),
                        correct=sum(result[s['id']]['correct'] for s in smoke_samples),
                        invalid_ids=[s['id'] for s in smoke_samples if not result[s['id']]['valid']]))
                    print(f'{model} {name}: smoke {valid}/{len(smoke_samples)} valid', flush=True)
                    if full and not passed:
                        raise RuntimeError(f'Strict smoke gate failed: {dest}')
            summarize(suite, samples, pairs, result, dest, model)
            if fingerprints(dataset) != hashes:
                raise RuntimeError('Dataset changed')


def compare():
    combined, rows, metrics = {}, [], []
    for name in PROTOCOLS:
        suite, dataset, samples, pairs, hashes, base, previous, ref = context(name)
        paths = (base, OUT / 'EXP013' / name, previous, OUT / 'EXP015' / name)
        groups = {}
        raw = {}
        for model, path in zip(MODELS, paths, strict=True):
            cfg = read(path / 'run.json')
            if cfg['files'] != hashes or any(cfg[k] != v for k, v in SETTINGS.items()):
                raise ValueError(f'Protocol or input differs: {path}')
            if model in ('EXP013', 'EXP015'):
                if (cfg['base_run_sha256'] != sha(base / 'run.json')
                        or cfg['exp014_run_sha256'] != sha(previous / 'run.json')
                        or not read(path / 'smoke.json')['passed']):
                    raise ValueError(f'Historical protocol or smoke gate mismatch: {path}')
            raw[model] = records(suite, samples, path / 'samples', complete=True)
            if suite is regions:
                groups[model], _ = regions.summarize(raw[model], pairs)
            else:
                dest = OUT / 'comparison' / model / name
                dest.mkdir(parents=True, exist_ok=True)
                groups[model] = summarize(suite, samples, pairs, raw[model], dest, model)
        combined[name] = groups
        for s in samples:
            row = dict(dataset=name,id=s['id'],task=s['task'],variant=s.get('variant'),label=s['label'])
            for model in MODELS:
                r = raw[model][s['id']]
                row.update({f'{model}_{k}':r.get(k) for k in ('raw_output','prediction','valid','correct','selected_gain','regret')})
            rows.append(row)
        for group in groups['base4b']['groups']:
            metrics.extend((name,group,key) for key in ('accuracy','valid_output_rate','mean_selected_gain','mean_regret')
                           if key in groups['base4b']['groups'][group])
        for group in groups['base4b']['history_pairs']:
            metrics.extend((name,group,key) for key in ('paired_accuracy','decision_change_rate','correct_decision_change_rate'))
    dest = OUT / 'comparison'
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / 'comparison.json', combined)
    actions.save_csv(dest / 'sample_comparison.csv', rows)
    lines = ['# 空间能力保留 · Base 4B / EXP013 / EXP014 / EXP015','',
             '每个模型含区域判断 100 条和动作推理 300 条。无效输出计为答错。成对正确率要求两种历史均答对。动作的 plain 条件不含候选视野标注。','',
             '| 数据 | 范围 | 指标 | Base 4B | EXP013 | EXP014 | EXP015 | EXP015−EXP014 | EXP015−EXP013 |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for name, group, key in metrics:
        area = 'history_pairs' if key in ('paired_accuracy','decision_change_rate','correct_decision_change_rate') else 'groups'
        values = [combined[name][model][area][group][key] for model in MODELS]
        deltas = [(values[3]-values[i])*100 for i in (2,1)]
        lines.append('| ' + ' | '.join([name,group,key,*[f'{v:.1%}' for v in values],
                                       *[f'{v:+.1f} pp' for v in deltas]]) + ' |')
    lines += ['', '## 无标注动作选择与历史条件',
              '', '以下差值均为百分点。EXP015−EXP014 衡量第二阶段后相对第一阶段的变化。EXP015−EXP013 比较在相同主动搜索训练配置下不同初始化的结果。','']
    for task in regions.TASKS:
        for area, key, label in (
            ('groups','accuracy','准确率'), ('history_pairs','paired_accuracy','历史成对正确率'),
        ):
            v = {model:combined['foundations'][model][area][task][key] for model in MODELS}
            lines.append(f"- {task} 的 EXP015 {label}为 {v['EXP015']:.1%}，相对 EXP014 变化 {(v['EXP015']-v['EXP014'])*100:+.1f} pp，相对 EXP013 变化 {(v['EXP015']-v['EXP013'])*100:+.1f} pp。")
    for group in ('direction_selection/plain','history_control/plain'):
        v = {model:combined['action_v2'][model]['groups'][group]['accuracy'] for model in MODELS}
        lines.append(f"- {group} 的 EXP015 准确率为 {v['EXP015']:.1%}，相对 EXP014 变化 {(v['EXP015']-v['EXP014'])*100:+.1f} pp，相对 EXP013 变化 {(v['EXP015']-v['EXP013'])*100:+.1f} pp。")
    for variant in ('plain','candidate_fov'):
        v = {model:combined['action_v2'][model]['history_pairs'][variant]['paired_accuracy'] for model in MODELS}
        lines.append(f"- {variant} 的 EXP015 历史成对正确率为 {v['EXP015']:.1%}，相对 EXP014 变化 {(v['EXP015']-v['EXP014'])*100:+.1f} pp，相对 EXP013 变化 {(v['EXP015']-v['EXP013'])*100:+.1f} pp。")
    (dest / 'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(dest / 'REPORT.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke','full','compare'))
    parser.add_argument('--model', choices=('EXP013','EXP015'))
    args = parser.parse_args()
    if args.mode == 'compare':
        compare()
    else:
        if not args.model:
            parser.error('Specify --model for inference')
        run(args.model, args.mode == 'full')


if __name__ == '__main__':
    main()
