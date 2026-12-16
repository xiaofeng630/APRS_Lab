"""Whole-panorama exclusion inventory for the spatial SFT dataset."""
import json
from pathlib import Path
import random

import pyarrow.parquet as pq

from data_builder.aprs_small_fov_sft import holdout_index, panorama_id
from data_builder.spatial_smoke import sha
from data_builder.spherical_bench import training_inventory


def inventory(dataset, local=Path('datasets')):
    aprs = dataset.parent
    roots = [(aprs/name, split) for name,split in (
        ('APRS_RL_SmallFOV','val'), ('APRS_Test_SmallFOV','test'),
        ('APRS_Test_SmallFOV_200','test'), ('APRS_Test_SmallFOV_400','test'))]
    groups, audit = holdout_index(dataset, roots, task_level=False)
    protected = {str(dataset/'data/test.parquet'):sha(dataset/'data/test.parquet')}
    protected.update({str(r/f'tasks/{s}.json'):sha(r/f'tasks/{s}.json') for r,s in roots})
    # Every existing spatial diagnostic/benchmark is excluded, including smoke
    # sets whose source split was originally named "train".
    for root in sorted(local.glob('APRS_*')):
        if not root.is_dir() or not any(t in root.name for t in ('Smoke','Bench')):
            continue
        sources = {}
        for p in sorted((root/'metadata').glob('*.json')):
            m = json.loads(p.read_text())
            if 'source' in m and 'path' in m['source']:
                sources[m['source']['path']] = m['source']
        ids, digests = set(), set()
        for name,s in sources.items():
            path = Path(name)
            digest = sha(path)
            if s.get('sha256',digest) != digest:
                raise ValueError(f'Changed evaluation panorama: {path}')
            ids.add(panorama_id(path.name)); digests.add(digest)
        if not sources:
            raise ValueError(f'No traceable panorama sources in {root}')
        groups[root.name] = (ids,digests)
        audit[root.name] = dict(panoramas=len(ids),level='panorama',scope='all diagnostic sources')
        for p in sorted(root.rglob('*')):
            if p.is_file() and p.suffix in ('.json','.jsonl','.png','.md'):
                protected[str(p)] = sha(p)
    # Conservatively exclude *all* raw HOS/DOG panoramas, a superset of their
    # train/val/test inventories. This also covers older scene-ID-only splits.
    external = dataset.parent.parent
    for name,root,pattern in (
        ('HOS_all_raw_superset',external/'hos/hos-sft/hos_sft_panorama','*.jpg'),
        ('DOG_all_raw_superset',external/'dog_dataset/samples','panorama.png')):
        files = sorted(root.rglob(pattern))
        if not files:
            raise ValueError(f'Missing conservative holdout inventory: {root}')
        ids = {panorama_id(p.name) for p in files}
        digests = {sha(p) for p in files}
        groups[name] = (ids,digests)
        audit[name] = dict(panoramas=len(files),level='panorama',scope='all raw sources (conservative superset)')
        protected.update({str(p):sha(p) for p in files})
    extra,details,files=supplementary_inventory(external,local)
    groups.update(extra);audit.update(details);protected.update(files)
    return groups, audit, protected


def select(dataset, groups, seed=20261218):
    rows = pq.read_table(dataset/'data/train.parquet',columns=['Filename','image_path']).to_pylist()
    by_name = {r['Filename']:r for r in rows}
    names = sorted(by_name)
    random.Random(seed).shuffle(names)
    old_names = set().union(*training_inventory(dataset.parent).values())
    old_ids = {panorama_id(n) for n in old_names}
    # Hash old training originals too: validation is disjoint from traceable
    # previous APRS SFT/GRPO training as well as from this dataset's train split.
    old_hashes = {sha(dataset/'train'/n) for n in old_names if (dataset/'train'/n).is_file()}
    blocked_ids = set().union(*(v[0] for v in groups.values()))
    blocked_hashes = set().union(*(v[1] for v in groups.values()))
    eligible, seen = [], set()
    for name in names:
        if panorama_id(name) in blocked_ids:
            continue
        p = dataset/by_name[name]['image_path']
        if not p.is_file():
            raise ValueError(f'Missing official train panorama: {p}')
        digest = sha(p)
        if digest in blocked_hashes or digest in seen:
            continue
        seen.add(digest)
        eligible.append(dict(id=panorama_id(name),path=str(p.resolve()),sha256=digest,
                             split='official_train',previous_training=(panorama_id(name) in old_ids or digest in old_hashes)))
    val = [s for s in eligible if not s['previous_training']][:20]
    val_hash = {s['sha256'] for s in val}
    train = [s for s in eligible if s['sha256'] not in val_hash][:100]
    if len(train)!=100 or len(val)!=20:
        raise ValueError(f'Insufficient isolated panoramas: eligible={len(eligible)}, unseen={sum(not s["previous_training"] for s in eligible)}')
    return {'train':train,'validation':val}, dict(eligible_panoramas=len(eligible),
        prior_training_ids=len(old_ids),prior_training_hashes=len(old_hashes),
        validation_prior_training_overlap=0)


def supplementary_inventory(external, local=Path('datasets')):
    """Inventory local partial legacy exports without hiding missing originals."""
    groups,audit,protected={},{},{}
    hos=external/'hos/hos-sft/hos_sft_panorama'
    scene_ids={p.name for p in hos.iterdir() if p.is_dir()}
    missing=sorted(p.name for p in hos.iterdir() if p.is_dir() and not list(p.glob('*.jpg')))
    heldout=set()
    for p in (local/'action_sft/hos_val.jsonl',local/'action_sft/hos_test.jsonl'):
        if p.is_file():
            protected[str(p)]=sha(p)
            heldout.update(str(json.loads(s)['scene_id']) for s in p.read_text().splitlines() if s.strip())
    groups['HOS_all_scene_aliases']=(scene_ids,set())
    audit['HOS_all_scene_aliases']=dict(panoramas=len(scene_ids),level='panorama',
        scope='all legacy scene ID aliases, in addition to available raw hashes',
        raw_originals_absent=missing,heldout_raw_originals_absent=sorted(heldout & set(missing)))
    root=external/'PanoWorld_sample'
    manifest=root/'test.jsonl'
    if manifest.is_file():
        rows=[json.loads(s) for s in manifest.read_text().splitlines() if s.strip()]
        names={m.get('metadata',{}).get('derived_rotation',{}).get('source_scene_id',m['scene_id']) for m in rows}
        paths={root/p for m in rows for p in [m.get('image_path'),*m.get('image_paths',[])] if p}
        present=[p for p in sorted(paths) if p.is_file()]
        ids={panorama_id(n) for n in names}|{panorama_id(p.name) for p in paths}
        digests={sha(p) for p in present}
        groups['PanoWorld_sample_test']=(ids,digests)
        audit['PanoWorld_sample_test']=dict(panoramas=len(names),tasks=len(rows),level='panorama',
            available_image_files=len(present),absent_image_files=len(paths)-len(present),
            scope='all source IDs and available test image hashes; partial local export',manifest_sha256=sha(manifest))
        protected[str(manifest)]=sha(manifest)
        protected.update({str(p):sha(p) for p in present})
    return groups,audit,protected
