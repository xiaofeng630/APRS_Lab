"""Register EXP014 or EXP015 and sample five tasks from frozen Test400."""
import argparse
import json
from pathlib import Path
from random import Random

import yaml

from configs.paths import ROOT
from data_builder.hos_fov_pilot import file_hash
from training.runtime import APRS_SPATIAL_SFT_CONFIG, EXP015_CONFIG, load_config

DATASET = Path('/home/xiaofeng/datasets/APRS/APRS_Test_SmallFOV_400')
REFERENCE = ROOT / 'outputs/evaluation/aprs-test/EXP013_smallfov_test400_c8_lightweight/manifest.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', nargs='?', default='EXP014', choices=('EXP014', 'EXP015'))
    experiment = parser.parse_args().experiment
    config = load_config(APRS_SPATIAL_SFT_CONFIG if experiment == 'EXP014' else EXP015_CONFIG)
    run = Path(config['output_dir'])
    source = run
    checkpoint = run / 'checkpoint-375'
    deployment_files = {}
    if experiment == 'EXP015':
        training = json.loads((run / 'metadata.json').read_text())
        verification = json.loads((run / 'adapter_verification.json').read_text())
        if (training['experiment_id'] != experiment or training['status'] != 'completed'
                or verification['status'] != 'passed'):
            raise ValueError('EXP015 final training and adapter verification must be complete')
        source = run / 'final_adapter'
        checkpoint = run / 'checkpoints' / training['attempts'][-1]['attempt'] / 'checkpoint-819'
        config = yaml.safe_load((run / 'config.yaml').read_text())
        deployment_files['dataset_manifest.json'] = (run / 'dataset_manifest.json').read_text()
    base = Path(config['model_name_or_path'])
    fixed = DATASET / 'subsets/all_400.json'
    names = json.loads(fixed.read_text())
    reference = json.loads(REFERENCE.read_text())
    if len(set(names)) != 400 or names != reference['tasks']:
        raise ValueError('Fixed Test400 selection differs from historical EXP013')
    if file_hash(source / 'adapter_model.safetensors') != file_hash(checkpoint / 'adapter_model.safetensors'):
        raise ValueError(f'Final adapter differs from {checkpoint.name}')
    registry = ROOT / 'outputs/deployment/Test400_models' / experiment
    adapter_link = registry / 'final_adapter'
    if (adapter_link.exists() or adapter_link.is_symlink()) and adapter_link.resolve() != source.resolve():
        raise ValueError('Existing deployment points to another adapter')
    metadata = {
        'experiment_id': experiment,
        'base_model': {'sha256': {name: file_hash(base / name)
                                  for name in reference['base_model_fingerprints']}},
    }
    files = {
        **deployment_files,
        'config.yaml': yaml.safe_dump(config, sort_keys=False),
        'metadata.json': json.dumps(metadata, indent=2) + '\n',
        'smoke5.json': json.dumps(Random(42).sample(names, 5), indent=2) + '\n',
    }
    if metadata['base_model']['sha256'] != reference['base_model_fingerprints']:
        raise ValueError('Local base model fingerprints differ from historical EXP013')
    for name, content in files.items():
        path = registry / name
        if path.exists() and path.read_text() != content:
            raise ValueError(f'Existing registration differs: {path}')
    registry.mkdir(parents=True, exist_ok=True)
    if not adapter_link.is_symlink():
        adapter_link.symlink_to(source, target_is_directory=True)
    for name, content in files.items():
        path = registry / name
        if not path.exists():
            path.write_text(content)
    print(registry)
    print(files['smoke5.json'], end='')


if __name__ == '__main__':
    main()
