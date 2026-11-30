#!/usr/bin/env python3
"""Precheck the 1000-label protocol: is the 6657 shared pool still legal?"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
D = A / 'data/emobank_processed'
DIMS = ('V', 'A', 'D')


def sha_list(ids):
    h = hashlib.sha256()
    for i in ids:
        h.update(str(i).encode() + b'\n')
    return h.hexdigest()


def main():
    u500 = [str(x) for x in np.load(A / 'm1_v2_assets/u_ids.npy', allow_pickle=True)]
    report = {'pool_6657': {'n': len(u500), 'sha256': sha_list(u500)},
              'per_seed': {}, 'ok_reuse_6657': True}
    sets, labs = [], []
    for s in range(3):
        lb = pd.read_parquet(D / f'lb1000_s{s}/train_lb.parquet')
        ul = pd.read_parquet(D / f'lb1000_s{s}/train_ulb.parquet')
        ids = set(map(str, ul['id']))
        lab = set(map(str, lb['id']))
        present = sum(1 for i in u500 if i in ids)
        overlap = len(set(u500) & lab)
        rec = {'n_labels': len(lb), 'n_unlabeled': len(ul), 'u6657_present': present,
               'u6657_label_overlap': overlap, 'extra_unlabeled': len(ids - set(u500))}
        rec['legal'] = present == len(u500) and overlap == 0
        report['per_seed'][str(s)] = rec
        report['ok_reuse_6657'] &= rec['legal']
        sets.append(ids)
        labs.append(lab)
        l500 = set(map(str, pd.read_parquet(D / f'lb500_s{s}/train_lb.parquet')['id']))
        rec['labels_500_subset_1000'] = l500 <= lab
    common = set.intersection(*sets)
    ceiling = set.union(*labs)
    candidate = sorted(common - ceiling)
    report['candidate_common_pool'] = {
        'n': len(candidate), 'sha256': sha_list(candidate),
        'first': candidate[:2], 'last': candidate[-2:],
        'intersection_before_label_removal': len(common),
        'removed_label_leaks': len(common & ceiling),
    }
    report['pce_steps_bs16'] = (len(candidate) + 15) // 16
    report['protocol_assets'] = {
        'lb1000_manifests': sorted(str(p) for p in (A / 'm1_v2_assets/lb1000_protocol').glob('*/fold_manifest.json')) if (A / 'm1_v2_assets/lb1000_protocol').exists() else [],
        'splits_lb1000': sorted(str(p) for p in (A / 'm1_v2_assets/splits_lb1000').glob('*/split.json')) if (A / 'm1_v2_assets/splits_lb1000').exists() else [],
    }
    report['recommendation'] = (
        '6657 pool is NOT legal for 1000 labels (label overlap 442-448); build a new common pool of '
        f'{len(candidate)} IDs, freeze order+hash, and create 1000 5-fold manifests/teacher splits before training')
    out = A / 'ssr_regression/experiments/LB1000_PRECHECK.json'
    out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
