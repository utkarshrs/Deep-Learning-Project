#!/usr/bin/env python
"""Generate several conformers per molecule for Atom-JEPA, keeping the existing splits.

Run after prepare_data.py. Writes <data>/conformers_<K>/<key>.npz with z [N] and pos [K, N, 3].
The splits and the single-conformer files in <data>/conformers are left untouched, so results stay
comparable with every other model. If embedding K conformers fails for a molecule, it falls back to
its prepare_data.py conformer (pos [1, N, 3]) instead of being dropped.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from atom_jepa import __version__ as ATOM_JEPA_VERSION
from atom_jepa.conformers import smiles_to_samples
from rdkit import rdBase


def conformers(job):
    key, smiles, folder, single, k, seed = job
    path = Path(folder) / f'{key}.npz'
    if path.exists():
        return key, 'cached'
    try:
        # Same protocol as prepare_data.py (ETKDGv3 + MMFF94), just more conformers.
        samples = smiles_to_samples(smiles, num_conformers=k, seed=seed, mmff_max_iters=500)
        np.savez_compressed(path, z=samples[0]['atomic_numbers'].numpy(),
                            pos=np.stack([s['node_coordinates'].numpy() for s in samples]))
        return key, ''
    except Exception as exc:
        with np.load(Path(single) / f'{key}.npz') as d:
            np.savez_compressed(path, z=d['z'], pos=d['pos'][None])
        return key, f'fallback to 1 conformer: {exc}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--num-conformers', type=int, default=5)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    if args.num_conformers < 2 or args.workers < 1:
        p.error('Use --num-conformers >= 2 (1 is what prepare_data.py already made) and workers >= 1')
    data_manifest = json.loads((args.data / 'manifest.json').read_text())
    seed = data_manifest['config']['seed']
    config = {'num_conformers': args.num_conformers, 'seed': seed, 'rdkit': rdBase.rdkitVersion,
              'protocol': 'atom-jepa-' + ATOM_JEPA_VERSION, 'data_sha256': data_manifest['sha256']}
    folder = args.data / f'conformers_{args.num_conformers}'
    folder.mkdir(exist_ok=True)
    manifest_path = folder / 'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text())['config'] != config:
        raise ValueError(f'Settings changed since {folder} was made; delete it and rerun')
    manifest_path.write_text(json.dumps({'config': config}, indent=2))

    frame = pd.concat([pd.read_csv(args.data / task / f'{split}.csv', usecols=['key', 'SMILES'])
                       for task in ['regression', 'classification']
                       for split in ['train', 'val', 'test']]).drop_duplicates('key')
    work = [(r.key, r.SMILES, str(folder), str(args.data / 'conformers'), args.num_conformers, seed)
            for r in frame.itertuples()]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(conformers, work, chunksize=16), 1):
            results.append(result)
            if i % 100 == 0:
                print(f'Conformers {i}/{len(work)}', flush=True)
    report = pd.DataFrame(results, columns=['key', 'note'])
    report.to_csv(folder / 'report.csv', index=False)
    fallbacks = int(report.note.str.startswith('fallback').sum())
    manifest = {'config': config, 'molecules': len(report), 'fallbacks': fallbacks}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
