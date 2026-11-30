#!/usr/bin/env python3
"""Freeze the 1000-label common unlabeled pool (6657 pool is illegal at 1000)."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
D = A / 'data/emobank_processed'
OUT = A / 'm1_v2_assets/lb1000_protocol'


def sha_list(ids):
    h = hashlib.sha256()
    for i in ids:
        h.update(str(i).encode() + b'\n')
    return h.hexdigest()


def main():
    sets, labs, texts = [], [], {}
    for s in range(3):
        lb = pd.read_parquet(D / f'lb1000_s{s}/train_lb.parquet')
        ul = pd.read_parquet(D / f'lb1000_s{s}/train_ulb.parquet')
        sets.append(set(map(str, ul['id'])))
        labs.append(set(map(str, lb['id'])))
        for i, t in zip(ul['id'], ul['text']):
            texts.setdefault(str(i), t)
    common = set.intersection(*sets)
    ceiling = set.union(*labs)
    ids = sorted(common - ceiling)
    assert len(ids) == len(common - ceiling)
    report = {'n': len(ids), 'sha256': sha_list(ids), 'source': 'intersection of lb1000_s{0,1,2}/train_ulb',
              'removed_label_overlap': len(common & ceiling), 'per_seed': {}, 'pce_steps_bs16': (len(ids) + 15) // 16}
    for s in range(3):
        ul = pd.read_parquet(D / f'lb1000_s{s}/train_ulb.parquet').set_index('id')
        present = sum(1 for i in ids if i in ul.index)
        same = all(ul.at[i, 'text'] == texts[i] for i in ids if i in ul.index)
        overlap = len(set(ids) & labs[s])
        rec = {'n_labels': 1000, 'n_unlabeled': len(ul), 'present': present,
               'texts_identical': same, 'label_overlap': overlap}
        rec['ok'] = present == len(ids) and same and overlap == 0
        report['per_seed'][str(s)] = rec
        print('seed', s, rec)
        assert rec['ok'], s
    OUT.mkdir(parents=True, exist_ok=True)
    dst = OUT / 'u_ids.npy'
    if dst.exists():
        assert [str(x) for x in np.load(dst, allow_pickle=True)] == ids, 'frozen pool differs'
    else:
        np.save(dst, np.array(ids, dtype=object))
    report['file_sha256'] = hashlib.sha256(dst.read_bytes()).hexdigest()
    report['decision'] = 'new 5394-ID common pool; 6657 pool rejected (442-448 label overlaps)'
    (OUT / 'UNLABELED_POOL.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('n', 'sha256', 'file_sha256', 'pce_steps_bs16')}, indent=2))


if __name__ == '__main__':
    main()
