#!/usr/bin/env python3
"""Build cross-fit split manifests for Phase A (240/80/80) and Phase B (300/100)."""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path('/root/autodl-tmp/rankup_project')
DATA = ROOT/'data/emobank_processed'
AV = ROOT/'Semi-Supervised-Regression-avrrc/outputs'
OUT = ROOT/'m1_v2_assets'/'splits'


def strat_groups(y, n_groups, seed):
    rng = np.random.default_rng(seed)
    q = pd.qcut(y[:, 0], 4, labels=False, duplicates='drop')
    groups = [[] for _ in range(n_groups)]
    for k in np.unique(q):
        idx = np.where(q == k)[0]; rng.shuffle(idx)
        for i, ix in enumerate(idx):
            groups[i % n_groups].append(int(ix))
    return [np.array(sorted(g)) for g in groups]


def split_320_80(y, seed=20261111):
    rng = np.random.default_rng(seed)
    q = pd.qcut(y[:, 0], 4, labels=False, duplicates='drop')
    tr, va = [], []
    for k in np.unique(q):
        idx = np.where(q == k)[0]; rng.shuffle(idx)
        n_va = max(1, int(round(len(idx) * 0.2)))
        va.extend(idx[:n_va].tolist()); tr.extend(idx[n_va:].tolist())
    while len(va) > 80: tr.append(va.pop())
    while len(va) < 80: va.append(tr.pop())
    return np.array(tr), np.array(va)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('A', 'B'), required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lb = pd.read_parquet(DATA/f'lb500_s{a.seed}/train_lb.parquet')
    man = json.loads((AV/('p0' if a.seed == 0 else f'p0_s{a.seed}')/'fold_manifest.json').read_text())
    hold = set(man['fold_ids'][str(a.fold)])
    outer = lb[~lb['id'].isin(hold)].reset_index(drop=True)
    Y = outer[['V_norm','A_norm','D_norm']].to_numpy(np.float32)

    if a.phase == 'A':
        itr, iq = split_320_80(Y, 20261111)
        q_idx = iq
        L = itr
        groups = strat_groups(Y[L], 4, 20261114 + 100*a.seed + a.fold)
        groups = [L[g] for g in groups]
    else:
        q_idx = np.array([], dtype=int)
        groups = strat_groups(Y, 4, 20261114 + 100*a.seed + a.fold)
    base_out = OUT/f'{a.phase}_s{a.seed}_f{a.fold}'
    base_out.mkdir(parents=True, exist_ok=True)
    q_ids = outer.iloc[q_idx]['id'].tolist() if len(q_idx) else []
    rec = {'phase': a.phase, 'seed': a.seed, 'fold': a.fold, 'outer_holdout': sorted(hold),
           'query_ids': q_ids, 'groups': []}
    for j, g in enumerate(groups):
        h_ids = outer.iloc[g]['id'].tolist()
        rec['groups'].append({'j': j, 'hold_ids': h_ids, 'n': len(h_ids)})
        # trainer manifest: hold = outer holdout + (Q in phase A) + H_j
        # => train = 240 (A) / 300 (B); Q is never used for fitting/anchors.
        full_hold = sorted(hold | set(q_ids) | set(h_ids))
        m = {'seed': a.seed, 'n': len(full_hold), 'n_folds': 1, 'stratify': 'V_quartile',
             'fold_ids': {str(a.fold): full_hold},
             'counts': {str(a.fold): len(full_hold)}, 'note': 'M1 v2 cross-fit unit'}
        (base_out/f'manifest_j{j}.json').write_text(json.dumps(m, indent=2) + '\n')
    (base_out/'split.json').write_text(json.dumps(rec, indent=2) + '\n')
    print('wrote', base_out, 'groups', [len(g) for g in groups], 'Q', len(q_ids))


if __name__ == '__main__':
    main()
