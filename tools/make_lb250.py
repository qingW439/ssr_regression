#!/usr/bin/env python3
"""Build the frozen 250-label protocol: outer 5-fold manifest + inner 4-group cross-fit splits.

Same stratified procedure as the 500-label manifests (V-quartile StratifiedKFold, seed 20261101),
applied to the existing 250-label samples (no re-sampling of labeled rows).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

A = Path('/root/autodl-tmp/rankup_project')
OUT = A / 'm1_v2_assets/lb250_protocol'
SEED = 20261101


def sha_ids(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for s in range(3):
        lb = pd.read_parquet(A / f'data/emobank_processed/lb250_s{s}/train_lb.parquet').reset_index(drop=True)
        assert len(lb) == 250, len(lb)
        vbin = pd.qcut(lb['V'], 4, labels=False, duplicates='drop').astype(int).to_numpy()
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        folds = [[] for _ in range(5)]
        for k, (_, hold) in enumerate(skf.split(np.zeros(len(lb)), vbin)):
            folds[k] = lb.iloc[hold]['id'].tolist()
        flat = [i for f in folds for i in f]
        assert len(flat) == len(set(flat)) == 250 and all(len(f) == 50 for f in folds)
        manifest = {'seed': SEED, 'n': 250, 'n_folds': 5, 'stratify': 'V quartile',
                    'fold_ids': {str(k): folds[k] for k in range(5)},
                    'fold_sha256': {str(k): sha_ids(folds[k]) for k in range(5)},
                    'all_ids_sha256': sha_ids(sorted(flat)), 'counts': [len(f) for f in folds]}
        d = OUT / f'p0{"_s%d" % s if s else ""}'
        d.mkdir(parents=True, exist_ok=True)
        (d / 'fold_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        pd.DataFrame([{'id': i, 'fold': k} for k, f in enumerate(folds) for i in f]) \
            .sort_values(['fold', 'id']).to_csv(d / 'fold_manifest.csv', index=False)

        # inner cross-fit groups: 4 groups of 50 over the 200 non-holdout labels
        for f in range(5):
            hold = set(folds[f])
            pool = lb[~lb['id'].isin(hold)].reset_index(drop=True)
            assert len(pool) == 200
            vb = pd.qcut(pool['V'], 4, labels=False, duplicates='drop').astype(int).to_numpy()
            skf4 = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED + f)
            groups = []
            for _, gidx in skf4.split(np.zeros(len(pool)), vb):
                groups.append({'hold_ids': pool.iloc[gidx]['id'].tolist()})
            flatg = [i for g in groups for i in g['hold_ids']]
            assert len(flatg) == len(set(flatg)) == 200 and all(len(g['hold_ids']) == 50 for g in groups)
            split = {'phase': 'lb250', 'seed': s, 'fold': f, 'outer_holdout': sorted(hold),
                     'query_ids': [], 'groups': groups}
            sd = A / f'm1_v2_assets/splits_lb250/B_s{s}_f{f}'
            sd.mkdir(parents=True, exist_ok=True)
            (sd / 'split.json').write_text(json.dumps(split, indent=2) + '\n')
        report[f'seed{s}'] = {'all_ids_sha256': manifest['all_ids_sha256'],
                              'fold_sha256': manifest['fold_sha256']}
        print('seed', s, manifest['counts'], manifest['all_ids_sha256'][:16])
    (OUT / 'PROTOCOL.json').write_text(json.dumps(report, indent=2) + '\n')

    # isolation checks
    for s in range(3):
        lb = pd.read_parquet(A / f'data/emobank_processed/lb250_s{s}/train_lb.parquet')
        ulb = pd.read_parquet(A / f'data/emobank_processed/lb250_s{s}/train_ulb.parquet')
        man = json.loads((OUT / f'p0{"_s%d" % s if s else ""}' / 'fold_manifest.json').read_text())
        flat = {i for f in man['fold_ids'].values() for i in f}
        print(f's{s}: labels={len(lb)} unlabeled={len(ulb)} labeled∩unlabeled={len(set(lb.id) & set(ulb.id))} '
              f'manifest==labels {flat == set(lb.id)}')


if __name__ == '__main__':
    main()
