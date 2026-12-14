"""Register downloaded EXP012 artifacts and reuse the fixed EXP008 Test200 protocol."""

import argparse
import json
import shutil
from pathlib import Path

import yaml

from data_builder.aprs_small_fov_test import sha
from evaluation import aprs_test, write_json
from evaluation.aprs_exp009 import BASELINE, EXP011, SAMPLE, compare
from training.runtime import APRS_SMALL_FOV_V3_CONFIG, load_config

TRAINING = Path('outputs/training/EXP012_qwen3vl4b_aprs_small_fov_v3_lora_r64').resolve()
REGISTRY = Path('outputs/evaluation/aprs-test/EXP012_model').resolve()
RESULT = Path('outputs/evaluation/aprs-test/EXP012_smallfov_test200').resolve()


def selection():
    names = json.loads((SAMPLE / 'sampling.json').read_text())['task_ids']
    reference = json.loads((BASELINE / 'manifest.json').read_text())
    if len(names) != 200 or names != reference['tasks'] or len(set(names)) != 200:
        raise ValueError('Fixed Test200 order differs from EXP008')
    return names


def prepare():
    # CPU-only file inspection; never load a model or contact an inference service.
    import torch
    from safetensors.torch import load_file
    from training.exp001 import dataset_manifest

    config = load_config(APRS_SMALL_FOV_V3_CONFIG)
    server = yaml.safe_load((TRAINING / 'config.yaml').read_text())
    paths = {'model_name_or_path', 'dataset_dir', 'output_dir'}
    if {k: v for k, v in config.items() if k not in paths} != {k: v for k, v in server.items() if k not in paths}:
        raise ValueError('Local EXP012 configuration differs from server beyond paths')
    meta = json.loads((TRAINING / 'metadata.json').read_text())
    verified = json.loads((TRAINING / 'adapter_verification.json').read_text())
    if (meta['experiment_id'] != 'EXP012' or meta['status'] != 'completed'
            or verified['status'] != 'passed' or not all(verified[k] for k in
                ('adapter_reload_verified', 'processor_reload_verified', 'dual_image_forward_verified'))):
        raise ValueError('Training or independent verification incomplete')
    base = Path(config['model_name_or_path'])
    for name, digest in meta['base_model']['sha256'].items():
        if sha(base / name) != digest:
            raise ValueError(f'Local base fingerprint differs from training: {name}')
    manifest = dataset_manifest(Path(config['dataset_dir']), experiment_id='EXP012')
    original = json.loads((TRAINING / 'dataset_manifest.json').read_text())
    strip_paths = lambda doc: {k: v for k, v in doc.items() if k not in ('path', 'dataset_dir')}
    if (strip_paths(manifest['splits']['train']) != strip_paths(original['splits']['train'])
            or any(manifest[k] != original[k] for k in ('dataset_info_sha256', 'metadata_sha256', 'camera'))):
        raise ValueError('Local V3 differs from the server training snapshot')
    if tuple(manifest['splits']['train'][k] for k in ('trajectories', 'samples')) != (253, 1392):
        raise ValueError('Unexpected EXP012 training data size')
    adapter = TRAINING / 'final_adapter'
    weights = load_file(str(adapter / 'adapter_model.safetensors'), device='cpu')
    if (len(weights) != verified['reloaded_lora_tensors'] or len(weights) != 504
            or sum(v.numel() for v in weights.values()) != 132120576
            or any(not torch.isfinite(v).all() for v in weights.values())):
        raise ValueError('Adapter tensors incomplete or nonfinite')
    selection()
    REGISTRY.mkdir(parents=True, exist_ok=True)
    local_adapter = REGISTRY / 'final_adapter'
    local_adapter.mkdir(exist_ok=True)
    for source in adapter.iterdir():
        if source.is_file() and source.name != 'adapter_config.json':
            target = local_adapter / source.name
            if target.is_symlink():
                if target.resolve() != source.resolve():
                    raise ValueError(f'Registered asset changed: {target}')
            elif target.exists():
                raise FileExistsError(target)
            else:
                target.symlink_to(source)
    settings = json.loads((adapter / 'adapter_config.json').read_text())
    settings['base_model_name_or_path'] = str(base)
    write_json(local_adapter / 'adapter_config.json', settings)
    (REGISTRY / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    shutil.copyfile(TRAINING / 'dataset_manifest.json', REGISTRY / 'dataset_manifest.json')
    catalog = aprs_test.load_full_selection(aprs_test.SMALL_FOV_DATASET)
    aprs_test.verify_model(REGISTRY, aprs_test.verify_training(REGISTRY))
    aprs_test.check_training_overlap(REGISTRY, catalog['tasks'])
    report = {'experiment_id': 'EXP012', 'training_completed': True, 'source': str(TRAINING),
              'adapter_sha256': sha(adapter / 'adapter_model.safetensors'),
              'source_config_sha256': sha(TRAINING / 'config.yaml'),
              'base_fingerprints_verified': True, 'training_snapshot_verified': True,
              'finite_adapter_tensors': len(weights), 'adapter_parameters': sum(v.numel() for v in weights.values()),
              'server_config_matches_except_paths': True, 'test200_order_verified': True,
              'source_adapter_config_sha256': sha(adapter / 'adapter_config.json')}
    write_json(REGISTRY / 'registration.json', report)
    print(json.dumps(report, indent=2))


def evaluate():
    registration = json.loads((REGISTRY / 'registration.json').read_text())
    if sha(TRAINING / 'final_adapter/adapter_model.safetensors') != registration['adapter_sha256']:
        raise ValueError('Adapter changed since registration; run prepare again')
    names = selection()
    catalog = aprs_test.load_full_selection(aprs_test.SMALL_FOV_DATASET)
    original_model, original_page = aprs_test.SERVED_MODEL, aprs_test.write_page

    def page(output, view, title):
        original_page(output, view, title.replace('EXP008', 'EXP012'))
        target = output / 'index.html'
        target.write_text(target.read_text().replace('EXP008 · 小 FOV', 'EXP012 · 小 FOV'))
        write_json(output / 'model_registration.json', registration)

    aprs_test.SERVED_MODEL = 'aprs-exp012'
    aprs_test.write_page = page
    try:
        result = aprs_test.run(aprs_test.SMALL_FOV_DATASET, RESULT, REGISTRY,
                               'http://127.0.0.1:9016/v1', aprs_test.BENCHMARK,
                               catalog, {aprs_test.BENCHMARK: names}, 120, concurrency=2)
        aprs_test.print_full_summary(result)
        if not result['complete']:
            raise SystemExit('Incomplete evaluation; rerun the same command to resume')
    finally:
        aprs_test.SERVED_MODEL, aprs_test.write_page = original_model, original_page


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'evaluate', 'compare'))
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare()
    elif args.mode == 'evaluate':
        evaluate()
    else:
        compare(EXP011, exp012=RESULT, destination=RESULT / 'comparison')


if __name__ == '__main__':
    main()
