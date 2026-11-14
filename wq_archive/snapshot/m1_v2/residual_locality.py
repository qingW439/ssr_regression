#!/usr/bin/env python3
"""Does a labeled anchor's residual predict its neighbors' residuals better than a global constant?

Leave-one-out within each H_j (all residuals there come from the same f_j).
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path('/root/autodl-tmp/rankup_project'); A = ROOT/'m1_v2_assets'; DATA = ROOT/'data/emobank_processed'
DIMS = ('V','A','D')


def softmax(x):
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(1, keepdims=True)


def run(seed, fold, k=50, tau=0.1):
    split = json.loads((A/'splits'/f'B_s{seed}_f{fold}'/'split.json').read_text())
    lb = pd.read_parquet(DATA/f'lb500_s{seed}/train_lb.parquet').reset_index(drop=True)
    F = np.load(A/f'lb_s{seed}_feat.npy')
    id2row = {k: i for i, k in enumerate(lb['id'])}
    out = []
    for j in range(4):
        z = np.load(A/'xfit'/f'B_s{seed}_f{fold}_j{j}.npz', allow_pickle=True)
        hi = np.array([id2row[str(x)] for x in z['hold_ids']])
        X = F[hi]; r = z['hold_y'] - z['hold_pred']
        n = len(X); S = X @ X.T; np.fill_diagonal(S, -1e4)
        kk = min(k, n-1)
        idx = np.argpartition(-S, kk, axis=1)[:, :kk]
        sv = np.take_along_axis(S, idx, 1)
        w = softmax(sv / tau)
        neigh = np.einsum('nk,nkd->nd', w, r[idx])
        glob = np.median(r, axis=0)
        # permutation control: shuffle residual rows
        rng = np.random.default_rng(1234 + j)
        rp = r[rng.permutation(n)]
        neip = np.einsum('nk,nkd->nd', w, rp[idx])
        out.append(dict(j=j, n=n,
                        local=np.abs(r-neigh).mean(0)*4,
                        glob=np.abs(r-glob).mean(0)*4,
                        perm=np.abs(r-neip).mean(0)*4,
                        corr=[float(np.corrcoef(r[:,d], neigh[:,d])[0,1]) for d in range(3)],
                        corr_perm=[float(np.corrcoef(r[:,d], neip[:,d])[0,1]) for d in range(3)]))
    return out


def main():
    res = {}
    for fold in (0,1):
        out = run(0, fold)
        res[f'fold{fold}'] = out
        print(f'=== seed0 fold{fold}')
        for o in out:
            print(f"j{o['j']} n={o['n']} local={o['local'].round(5).tolist()} glob={o['glob'].round(5).tolist()} "
                  f"perm={o['perm'].round(5).tolist()} corr={[round(x,3) for x in o['corr']]} "
                  f"corr_perm={[round(x,3) for x in o['corr_perm']]}")
        L = np.mean([o['local'] for o in out], 0); G = np.mean([o['glob'] for o in out], 0); P = np.mean([o['perm'] for o in out], 0)
        print('MEAN local', L.round(5).tolist(), 'macro', round(float(L.mean()),5))
        print('MEAN glob ', G.round(5).tolist(), 'macro', round(float(G.mean()),5))
        print('MEAN perm ', P.round(5).tolist(), 'macro', round(float(P.mean()),5))
    (A/'residual_locality.json').write_text(json.dumps(res, indent=2) + '\n')


if __name__ == '__main__':
    main()
