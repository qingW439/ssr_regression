#!/usr/bin/env python3
"""Freeze the 250-label unlabeled pool.

The 500-label experiments used the intersection of the three seeds' 7562
unlabeled texts (6657 IDs, `m1_v2_assets/u_ids.npy`).  Before running any
250-label training we verify that this exact pool is legal for all three
250-label seeds, so that the label budget is the only changed variable.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

A = Path(os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project'))
D = A / 'data/emobank_processed'
PROTO = A / 'm1_v2_assets/lb250_protocol'
SRC = A / 'm1_v2_assets/u_ids.npy'


def sha256_list(values):
    h = hashlib.sha256()
    for v in values:
        h.update(str(v).encode() + b'\n')
    return h.hexdigest()


def main():
    u_ids = [str(x) for x in np.load(SRC, allow_pickle=True)]
    assert len(u_ids) == len(set(u_ids)), 'duplicate 500-pool IDs'
    u500 = pd.read_parquet(D / 'lb500_s0/train_ulb.parquet').set_index('id')
    texts = [u500.at[i, 'text'] for i in u_ids]

    report = {'source': str(SRC), 'n': len(u_ids), 'u_ids_sha256': sha256_list(u_ids),
              'per_seed': {}}
    ok = True
    for s in range(3):
        lb = pd.read_parquet(D / f'lb250_s{s}/train_lb.parquet')
        ul = pd.read_parquet(D / f'lb250_s{s}/train_ulb.parquet').set_index('id')
        legal = [i for i in u_ids if i in ul.index]
        same_text = all(ul.at[i, 'text'] == texts[k] for k, i in enumerate(u_ids) if i in ul.index)
        overlap = set(u_ids) & set(lb['id'])
        rec = {'n_labels': len(lb), 'n_unlabeled': len(ul),
               'u_ids_present': len(legal), 'all_present': len(legal) == len(u_ids),
               'texts_identical': same_text, 'label_overlap': len(overlap),
               'extra_unlabeled': len(ul.index) - len(legal)}
        report['per_seed'][str(s)] = rec
        print('seed', s, rec)
        ok &= rec['all_present'] and rec['texts_identical'] and rec['label_overlap'] == 0

    if not ok:
        raise SystemExit('6657 pool is NOT legal for every 250 seed; build a common pool instead')

    PROTO.mkdir(parents=True, exist_ok=True)
    dst = PROTO / 'u_ids.npy'
    arr = np.array(u_ids, dtype=object)
    if dst.exists():
        old = [str(x) for x in np.load(dst, allow_pickle=True)]
        if old != u_ids:
            raise SystemExit(f'{dst} exists with different content; refusing to overwrite a frozen pool')
    else:
        np.save(dst, arr)

    report['frozen_path'] = str(dst)
    report['frozen_sha256'] = hashlib.sha256(dst.read_bytes()).hexdigest()
    report['decision'] = (
        'reuse the 500-label 6657-ID shared pool and its order: all 6657 IDs are present in '
        'each 250 seed unlabeled parquet, texts are identical, and labels do not overlap')
    report['pce_steps_bs16'] = (len(u_ids) + 15) // 16
    out = PROTO / 'UNLABELED_POOL.json'
    if out.exists():
        old = json.loads(out.read_text())
        if old.get('u_ids_sha256') != report['u_ids_sha256']:
            raise SystemExit(f'{out} exists with a different pool hash; refusing to overwrite')
    out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
