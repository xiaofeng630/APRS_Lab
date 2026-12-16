"""Register the local EXP014 adapter and sample five tasks from frozen Test400."""
import json
from pathlib import Path
from random import Random

import yaml

from configs.paths import ROOT
from data_builder.hos_fov_pilot import file_hash
from training.runtime import APRS_SPATIAL_SFT_CONFIG, load_config

DATASET = Path('/home/xiaofeng/datasets/APRS/APRS_Test_SmallFOV_400')
REGISTRY = ROOT / 'outputs/deployment/Test400_models/EXP014'
REFERENCE = ROOT / 'outputs/evaluation/aprs-test/EXP013_smallfov_test400_c8_lightweight/manifest.json'


def main():
    config = load_config(APRS_SPATIAL_SFT_CONFIG)
    source = Path(config['output_dir'])
    base = Path(config['model_name_or_path'])
    fixed = DATASET / 'subsets/all_400.json'
    names = json.loads(fixed.read_text())
    reference = json.loads(REFERENCE.read_text())
    if len(set(names)) != 400 or names != reference['tasks']:
        raise ValueError('Fixed Test400 selection differs from historical EXP013')
    if file_hash(source / 'adapter_model.safetensors') != file_hash(source / 'checkpoint-375/adapter_model.safetensors'):
        raise ValueError('Final adapter differs from checkpoint-375')
    adapter_link = REGISTRY / 'final_adapter'
    if (adapter_link.exists() or adapter_link.is_symlink()) and adapter_link.resolve() != source.resolve():
        raise ValueError('Existing deployment points to another adapter')
    metadata = {
        'experiment_id': 'EXP014',
        'base_model': {'sha256': {name: file_hash(base / name)
                                  for name in reference['base_model_fingerprints']}},
    }
    files = {
        'config.yaml': yaml.safe_dump(config, sort_keys=False),
        'metadata.json': json.dumps(metadata, indent=2) + '\n',
        'smoke5.json': json.dumps(Random(42).sample(names, 5), indent=2) + '\n',
    }
    if metadata['base_model']['sha256'] != reference['base_model_fingerprints']:
        raise ValueError('Local base model fingerprints differ from historical EXP013')
    for name, content in files.items():
        path = REGISTRY / name
        if path.exists() and path.read_text() != content:
            raise ValueError(f'Existing registration differs: {path}')
    REGISTRY.mkdir(parents=True, exist_ok=True)
    if not adapter_link.is_symlink():
        adapter_link.symlink_to(source, target_is_directory=True)
    for name, content in files.items():
        path = REGISTRY / name
        if not path.exists():
            path.write_text(content)
    print(REGISTRY)
    print(files['smoke5.json'], end='')


if __name__ == '__main__':
    main()
