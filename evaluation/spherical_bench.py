"""Evaluate local Qwen3-VL or remote Qwen4-Max on APRS_Spherical_Bench_v1."""
import argparse
import json
import math
import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path
from statistics import mean

from configs.paths import ROOT
from data_builder.prepare import read_jsonl
from data_builder.spatial_smoke import sha
from data_builder.spherical_bench import TASKS
from data_builder.teacher import lock_directory
from evaluation import OUTPUT, positive_int, write_json
from evaluation.spherical_metrics import score
from memory.projection import erp_pixel_to_angles
from models.inference import IMAGE_MAX_PIXELS, IMAGE_MIN_PIXELS, training_image

MODEL = Path('/home/xiaofeng/models/Qwen3-VL-4B-Instruct')
BENCH = ROOT / 'datasets/APRS_Spherical_Bench_v1'
MAX_TOKENS = 64
JSON_MAX_TOKENS = 128
JSON_RESPONSE = {"type": "json_object"}
RELATIVE = TASKS[2]


def read_samples(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    tables = {task: read_jsonl(root / f'{task}.jsonl') for task in TASKS}
    main = {}
    files = {root / 'manifest.json', root / 'paired_2d.jsonl', *(root / f'{task}.jsonl' for task in TASKS)}
    for item in manifest['samples']:
        sid, task = item['id'], item['task']
        if sid in main or sid != f"{task}-{item['row']:03d}":
            raise ValueError(f'Unexpected sample ID: {sid}')
        meta_path = root / item['metadata']
        files.add(meta_path)
        meta = json.loads(meta_path.read_text())
        row = tables[task][item['row']]
        question, answer = (m['value'] for m in row['conversations'])
        if json.loads(answer) != meta['label']:
            raise ValueError(f'Label mismatch: {sid}')
        main[sid] = dict(id=sid, task=task, variant='pt', images=row['images'], question=question,
                         label=meta['label'], start=meta.get('a'), review_status=meta.get('review_status'))
    pairs = {}
    for row in read_jsonl(root / 'paired_2d.jsonl'):
        original = main[row['source_id']]
        question, answer = (m['value'] for m in row['conversations'])
        if (original['images'] != row['images'] or original['task'] not in TASKS[:2]
                or row['id'] != original['id'] + '-2d' or row['id'] in pairs):
            raise ValueError(f"Invalid pair: {row['id']}")
        xy_label = json.loads(answer)
        expected = [original['label'][k] for k in ('pan', 'tilt')]
        actual = erp_pixel_to_angles(xy_label['x'], xy_label['y'], 1000, 1000)
        if any(abs(a - b) > 2e-6 for a, b in zip(expected, actual, strict=True)):
            raise ValueError(f"2D label disagrees with PT label: {row['id']}")
        pairs[row['id']] = dict(original, id=row['id'], source_id=original['id'],
                               variant='2d', question=question, xy_label=xy_label)
    samples = list(main.values()) + list(pairs.values())
    if (Counter(s['task'] for s in main.values()) != dict.fromkeys(TASKS, 50)
            or Counter(s['task'] for s in pairs.values()) != dict.fromkeys(TASKS[:2], 50)):
        raise ValueError('Expected 50 main samples per task and 100 matched controls')
    for sample in samples:
        if sample['question'].count('<image>') != len(sample['images']):
            raise ValueError(f"Image placeholder mismatch: {sample['id']}")
        for rel in sample['images']:
            path = (root / rel).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f'Invalid image: {rel}')
            files.add(path)
    return samples, {str(path.relative_to(root)): sha(path) for path in sorted(files)}


def json_text(raw):
    """Accept a whole JSON response, optionally wrapped in one Markdown fence."""
    lines = raw.strip().splitlines()
    if len(lines) >= 3 and lines[0].lower() in ('```json', '```') and lines[-1] == '```':
        return '\n'.join(lines[1:-1]).strip()
    return raw.strip()


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Duplicate JSON fields')
    return result


def single_object_point(parsed):
    """Normalize one unambiguous point; labels play no role in selection."""
    if isinstance(parsed, list) and len(parsed) == 1:
        parsed = parsed[0]
    if not isinstance(parsed, dict):
        return None
    fields = set(parsed) - {'label'}
    if fields == {'x', 'y'}:
        return {key: parsed[key] for key in ('x', 'y')}
    if fields in ({'point'}, {'point_2d'}):
        point = parsed[next(iter(fields))]
        if isinstance(point, list) and len(point) == 2:
            return dict(zip(('x', 'y'), point))
    return None


def evaluate(sample, raw, *, compatible_object_2d=False):
    cleaned = json_text(raw)
    compatible = (compatible_object_2d and sample['variant'] == '2d' and sample['task'] == TASKS[1])
    try:
        parsed = json.loads(cleaned, object_pairs_hook=unique_object if compatible else None)
    except ValueError:
        parsed = None
    if compatible:
        parsed = single_object_point(parsed)
    xy = sample['variant'] == '2d'
    relative = sample['task'] == RELATIVE
    keys = ('x', 'y') if xy else ('delta_pan', 'delta_tilt') if relative else ('pan', 'tilt')
    prediction = None
    if isinstance(parsed, dict) and set(parsed) == set(keys):
        values = [parsed[k] for k in keys]
        if all(type(v) in (int, float) and -1000 <= v <= 1000 and math.isfinite(v) for v in values):
            prediction = parsed
    pt = prediction
    if xy:
        pt = None
        if prediction and all(0 <= v <= 1000 for v in prediction.values()):
            pt = dict(zip(('pan', 'tilt'), erp_pixel_to_angles(prediction['x'], prediction['y'], 1000, 1000)))
    scoring = dict(prediction=json.dumps(pt), label=sample['label'], start=sample['start'])
    metrics = score([scoring], relative=relative)
    return dict(raw_output=raw, prediction=prediction, prediction_pt=pt if metrics['valid_count'] else None,
                score=metrics, scoring_input=scoring)


def input_parts(sample, root):
    import numpy as np
    from PIL import Image

    parts = []
    for index, segment in enumerate(sample['question'].split('<image>')):
        if segment.strip():
            parts.append({'type': 'text', 'text': segment.strip()})
        if index < len(sample['images']):
            with Image.open(root / sample['images'][index]) as image:
                rgb = training_image(np.asarray(image.convert('RGB')))
            parts.append({'type': 'image', 'image': rgb})
    return parts


def load_remote(client, key, *, json_mode=False):
    import numpy as np
    from openai import APIConnectionError, APIStatusError

    from data_builder.token_plan import MODEL, error_kind
    from models.client import _image_part, _redact

    options = {'temperature': 0, 'max_tokens': JSON_MAX_TOKENS if json_mode else MAX_TOKENS,
               'extra_body': {'enable_thinking': False}}
    if json_mode:
        options['response_format'] = JSON_RESPONSE

    def request(sample, root):
        content = [part if part['type'] == 'text' else _image_part(np.asarray(part['image']))
                   for part in input_parts(sample, root)]
        for attempt in range(3):
            try:
                reply = client.chat.completions.create(
                    model=MODEL, messages=[{'role': 'user', 'content': content}],
                    **options)
                if reply.model != MODEL or len(reply.choices) != 1:
                    raise RuntimeError('Unexpected model or response choice count from Token Plan')
                return _redact(reply.choices[0].message.content or '', key)
            except (APIConnectionError, APIStatusError) as error:
                status = getattr(error, 'status_code', 0)
                detail = _redact(str(error), key)
                kind = error_kind(detail, status, error)
                retryable = isinstance(error, APIConnectionError) or status in (408, 429) or status >= 500
                if attempt == 2 or kind == 'quota' or not retryable:
                    raise RuntimeError(f'{sample["id"]}: {kind} (HTTP {status}) {detail[:300]}') from None
                time.sleep(2 ** attempt)

    def infer(samples, root):
        # Yield each result in order so earlier successes are durable even if a later request fails.
        with ThreadPoolExecutor(max_workers=min(4, len(samples))) as executor:
            yield from executor.map(lambda sample: request(sample, root), samples)

    return infer


def load_model(device, threads, *, max_new_tokens=MAX_TOKENS, adapter=None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

    torch.set_num_threads(threads)
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    dtype = torch.bfloat16 if device == 'cuda' else torch.float32
    model, loading = AutoModelForImageTextToText.from_pretrained(
        MODEL, dtype=dtype, device_map={'': device}, local_files_only=True, output_loading_info=True)
    if any(loading.values()) or getattr(model, 'peft_config', None):
        raise RuntimeError(f'Expected a complete base model without adapters: {loading}')
    if adapter is not None:
        import sys

        # Keep the historical inference Transformers ahead of the training bundle.
        sys.path.append(str(ROOT / '.deps'))
        from peft import PeftModel, get_peft_model_state_dict
        from safetensors.torch import load_file

        metadata = json.loads((adapter / 'adapter_config.json').read_text())
        if metadata['base_model_name_or_path'] != str(MODEL) or metadata['peft_type'] != 'LORA':
            raise ValueError('Adapter must target the same original base model')
        expected = load_file(adapter / 'adapter_model.safetensors')
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
        loaded = get_peft_model_state_dict(model)
        if (not expected or expected.keys() != loaded.keys()
                or any(not torch.isfinite(tensor).all() or not torch.equal(tensor, loaded[key].cpu())
                       for key, tensor in expected.items())):
            raise RuntimeError('Adapter tensor integrity or load verification failed')
        print(f'Verified {len(expected)} finite adapter tensors against loaded values.', flush=True)
    model.eval()
    generation = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens, use_cache=True,
                                  eos_token_id=model.generation_config.eos_token_id,
                                  pad_token_id=processor.tokenizer.pad_token_id)

    @torch.inference_mode()
    def infer(samples, root):
        conversations = [[{'role': 'user', 'content': input_parts(sample, root)}] for sample in samples]
        inputs = processor.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors='pt', processor_kwargs={'padding': True, 'padding_side': 'left'}).to(device)
        if len(inputs.get('image_grid_thw', ())) != sum(len(s['images']) for s in samples):
            raise RuntimeError('Processor image count does not match input')
        output = model.generate(**inputs, generation_config=generation)
        tokens = output[:, inputs['input_ids'].shape[1]:]
        return processor.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    return infer


def summarize(results):
    groups = {}
    pairs = {}
    for task in TASKS:
        for variant in ('pt', '2d'):
            rows = [r for r in results.values() if r['task'] == task and r['variant'] == variant]
            if rows:
                metrics = score([r['scoring_input'] for r in rows], relative=task == RELATIVE)
                metrics.pop('json_valid_rate')  # PT conversion already passed through JSON serialization.
                metrics['valid_output_rate'] = metrics['valid_count'] / len(rows)
                groups[f'{task}/{variant}'] = metrics
        if task not in TASKS[:2]:
            continue
        deltas, wins = [], dict(direct=0, control=0, tie=0, both_invalid=0, direct_only=0, control_only=0)
        for row in results.values():
            if row['task'] != task or row['variant'] != '2d' or row['source_id'] not in results:
                continue
            control = row['score']['mean_spherical_angular_error']
            direct = results[row['source_id']]['score']['mean_spherical_angular_error']
            if control is None or direct is None:
                wins['both_invalid' if control is direct else 'direct_only' if control is None else 'control_only'] += 1
            else:
                deltas.append(control - direct)
                wins['tie' if abs(control - direct) < 1e-9 else 'control' if control < direct else 'direct'] += 1
        if sum(wins.values()):
            pairs[task] = dict(count=sum(wins.values()), both_valid=len(deltas), **wins,
                               mean_control_minus_direct_deg=mean(deltas) if deltas else None)
    return dict(completed=len(results), expected=300, groups=groups, paired=pairs,
                object_localization_status='preliminary_pending_human_review')


def save_result_table(output, results, model_name="Qwen3-VL-4B-Instruct Base", *, expected=300):
    report = summarize(results)
    report['expected'] = expected
    write_json(output / 'summary.json', report)
    columns = (
        ('Pan MAE (deg)', 'yaw_mae'), ('Tilt MAE (deg)', 'pitch_mae'),
        ('Mean angular error (deg)', 'mean_spherical_angular_error'),
        ('Acc@5°', 'acc_at_5'), ('Acc@10°', 'acc_at_10'), ('Acc@15°', 'acc_at_15'),
        ('Valid', 'valid_output_rate'),
    )
    lines = [f"# {model_name} · {report['completed']}/{expected}",
             '', '| Task / format | n | ' + ' | '.join(label for label, _ in columns) + ' |',
             '| ' + ' | '.join(['---'] * (2 + len(columns))) + ' |']
    for name, metrics in report['groups'].items():
        values = []
        for _, key in columns:
            value = metrics[key]
            values.append('—' if value is None else f'{value:.1%}' if key.startswith(('acc_', 'valid_'))
                          else f'{value:.2f}')
        lines.append('| ' + ' | '.join([name, str(metrics['count']), *values]) + ' |')
    lines += ['', 'Object localization is preliminary pending human review.',
              'Errors use scorable outputs. Accuracy counts invalid outputs as failures.']
    if report['paired']:
        lines += ['', '## Paired comparison (2D converted to PT)', '']
        for task, data in report['paired'].items():
            delta = data['mean_control_minus_direct_deg']
            difference = f'{delta:+.2f}°' if delta is not None else '—'
            lines.append(
                f"- {task} · {data['count']} pairs, {data['both_valid']} both valid. "
                f"2D lower error {data['control']}, direct PT lower error {data['direct']}, ties {data['tie']}. "
                f"Valid only in 2D {data['control_only']}, valid only in PT {data['direct_only']}, "
                f"both invalid {data['both_invalid']}. Mean 2D minus PT error {difference}.")
    lines += ['', '## Failure examples', '']
    for task in TASKS:
        failures = []
        for row in results.values():
            if row['task'] != task or row['variant'] != 'pt' or row['score']['acc_at_15']:
                continue
            error = row['score']['mean_spherical_angular_error']
            failures.append((error if error is not None else math.inf, row))
        if failures:
            error, row = max(failures, key=lambda pair: pair[0])
            outcome = f'{error:.2f}°' if math.isfinite(error) else 'invalid'
            raw = json.dumps(row['raw_output'], ensure_ascii=False)
            lines += [f"- {row['id']} · {outcome}. Label {json.dumps(row['label'])}.",
                      '', '      ' + raw, '']
    path = output / 'comparison.md'
    temporary = path.with_suffix('.tmp')
    temporary.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    temporary.replace(path)


def json_smoke_samples(samples, previous_dir, rng):
    """Draw two failures per task, preferring one per format where possible."""
    previous = {p.stem: json.loads(p.read_text()) for p in (previous_dir / 'samples').glob('*.json')}
    if set(previous) != {sample['id'] for sample in samples}:
        raise ValueError('JSON smoke selection requires the completed previous Qwen4-Max run')
    smoke = []
    for task in TASKS:
        failures = [s for s in samples if s['task'] == task and not previous[s['id']]['score']['valid_count']]
        if len(failures) < 2:
            raise ValueError(f'Fewer than two previously invalid outputs for {task}')
        for variant in ('pt', '2d'):
            pool = [s for s in failures if s['variant'] == variant] or failures
            chosen = rng.choice(pool)
            smoke.append(chosen)
            failures.remove(chosen)
    remaining = [s for s in samples if not previous[s['id']]['score']['valid_count'] and s not in smoke]
    return smoke + rng.sample(remaining, 2)


def complete_json_object(raw):
    try:
        return isinstance(json.loads(raw), dict)
    except ValueError:
        return False


def run(args):
    json_mode = args.backend == 'qwen4-max-json'
    remote = args.backend != 'local'
    root, output = args.dataset.resolve(), args.output.resolve()
    if output.is_relative_to(root):
        raise ValueError('Results must be written outside the dataset')
    samples, hashes = read_samples(root)
    if args.main_only:
        samples = [s for s in samples if s['variant'] == 'pt']
    total = len(samples)
    rng = random.Random(42)
    smoke = [s for task in TASKS for s in rng.sample(
        [x for x in samples if x['task'] == task and x['variant'] == 'pt'], 2)]
    if json_mode:
        if any('json' not in s['question'].lower() for s in samples):
            raise ValueError('Every question must contain the JSON keyword')
        smoke = json_smoke_samples(samples, args.previous, random.Random(42))
    smoke_ids = {s['id'] for s in smoke}
    if remote:
        from data_builder.token_plan import BASE_URL, MODEL as REMOTE_MODEL, prompt_key, token_plan_client
        config = dict(model=REMOTE_MODEL, endpoint=BASE_URL, dataset=str(root), files=hashes,
                      max_new_tokens=MAX_TOKENS, temperature=0, enable_thinking=False,
                      image_budget=[IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS], smoke_ids=sorted(smoke_ids))
        if json_mode:
            config.update(max_new_tokens=JSON_MAX_TOKENS, response_format=JSON_RESPONSE)
    else:
        import torch
        import transformers

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if args.adapter and (device != 'cuda' or not torch.cuda.is_bf16_supported(including_emulation=False)):
            raise RuntimeError('Adapter evaluation requires the historical native CUDA BF16 configuration')
        config = dict(model=str(MODEL), adapter=None, dataset=str(root), files=hashes,
                      model_files={p.name: [p.stat().st_size, p.stat().st_mtime_ns]
                                   for p in sorted(MODEL.iterdir()) if p.suffix in ('.safetensors', '.json')},
                      device=device, dtype='bfloat16' if device == 'cuda' else 'float32',
                      threads=args.threads, batch_size=args.batch_size, torch=torch.__version__, transformers=transformers.__version__,
                      max_new_tokens=MAX_TOKENS, do_sample=False, image_budget=[IMAGE_MIN_PIXELS, IMAGE_MAX_PIXELS],
                      smoke_ids=sorted(smoke_ids))
    if args.baseline:
        baseline = json.loads((args.baseline / 'run.json').read_text())
        if config != baseline:
            diff = sorted(k for k in config.keys() | baseline.keys() if config.get(k) != baseline.get(k))
            raise ValueError(f'Baseline settings or dataset differ: {diff}')
    if args.adapter:
        config.update(adapter=str(args.adapter.resolve()), adapter_files={
            name: sha(args.adapter / name) for name in ('adapter_config.json', 'adapter_model.safetensors')})
    if args.main_only:
        config['main_only'] = True
    model_name = args.adapter.name if args.adapter else "Qwen4-Max" if remote else "Qwen3-VL-4B-Instruct Base"
    with lock_directory(output):
        config_path = output / 'run.json'
        records = output / 'samples'
        records.mkdir(exist_ok=True)
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise ValueError('Run configuration changed. Use a new output directory.')
        write_json(config_path, config)
        results = {p.stem: json.loads(p.read_text()) for p in records.glob('*.json')}
        infer = None
        phases = [smoke]
        if not args.smoke_only:
            phases.append([s for s in samples if s['id'] not in smoke_ids])
        for phase_index, phase in enumerate(phases):
            pending = [sample for sample in phase if sample['id'] not in results]
            for index in range(0, len(pending), args.batch_size):
                batch = pending[index:index + args.batch_size]
                if infer is None:
                    print(f'{config["model"]}. Resume: {len(results)}/{total}', flush=True)
                    if remote:
                        key = os.environ.get('DASHSCOPE_API_KEY') or prompt_key()
                        infer = load_remote(token_plan_client(key, 90), key, json_mode=json_mode)
                    else:
                        infer = load_model(device, args.threads, adapter=args.adapter)
                print(f'Running {len(batch)} samples from {batch[0]["id"]}', flush=True)
                start = time.monotonic()
                outputs = infer(batch, root)
                for sample, raw in zip(batch, outputs, strict=True):
                    seconds = time.monotonic() - start
                    sid = sample['id']
                    result = dict(sample, **evaluate(sample, raw), batch_elapsed_seconds=seconds)
                    write_json(records / f'{sid}.json', result)
                    results[sid] = result
                    print(f"{len(results):3}/{total} {sid} valid={bool(result['score']['valid_count'])} "
                          f"(batch {seconds:.1f}s)", flush=True)
                save_result_table(output, results, model_name, expected=total)
            if phase_index == 0 and not (output / 'smoke.json').exists():
                subset = {key: results[key] for key in sorted(smoke_ids)}
                report = summarize(subset)
                report['expected'] = len(smoke)
                for sample in smoke:
                    expected = evaluate(sample, json.dumps(sample.get('xy_label', sample['label'])))
                    saved = subset[sample['id']]
                    replay = evaluate(sample, saved['raw_output'])
                    if (expected['score']['acc_at_5'] != 1 or not saved['raw_output'].strip()
                            or any(saved[k] != v for k, v in replay.items())):
                        raise RuntimeError(f"Smoke pipeline check failed for {sample['id']}")
                report['scorable_count'] = sum(row['score']['valid_count'] for row in subset.values())
                if json_mode:
                    report['complete_json_count'] = sum(
                        complete_json_object(row['raw_output']) for row in subset.values())
                    if report['complete_json_count'] != len(smoke):
                        raise RuntimeError('JSON smoke failed: an API response was not a complete JSON object')
                if not report['scorable_count']:
                    raise RuntimeError('Smoke produced no scorable output')
                write_json(output / 'smoke.json', report)
                print(f"Smoke passed: pipeline verified, {report['scorable_count']}/{len(smoke)} scorable model outputs.",
                      flush=True)
        save_result_table(output, results, model_name, expected=total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=BENCH)
    parser.add_argument('--backend', choices=('local', 'qwen4-max', 'qwen4-max-json'), default='local')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--previous', type=Path, default=OUTPUT / 'spherical_bench_v1/qwen4-max')
    parser.add_argument('--threads', type=positive_int, default=8)
    parser.add_argument('--batch-size', type=positive_int, default=8)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--main-only', action='store_true', help='Run only the 200 main PT samples.')
    parser.add_argument('--baseline', type=Path, help='Require settings and frozen input fingerprints to match this local base run.')
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    if args.backend != 'local' and (args.adapter or args.baseline or args.main_only):
        parser.error('--adapter, --baseline and --main-only require the local backend')
    if (args.adapter or args.baseline or args.main_only) and args.output is None:
        parser.error('Adapter, baseline matching and main-only runs require a separate --output')
    if args.baseline and args.output and args.output.resolve() == args.baseline.resolve():
        parser.error('Use a separate output directory from the baseline')
    if args.output is None:
        name = 'base4b' if args.backend == 'local' else args.backend
        args.output = OUTPUT / 'spherical_bench_v1' / name
    run(args)


if __name__ == '__main__':
    main()
