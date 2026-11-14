#!/usr/bin/env python3
"""RESEARCH_0010 ZSPA Gate 0: is the zero-shot profile linearly informative?

Label-free feature encoder: pretrained/roberta-base-simcse (SimCSE was trained on
unlabeled text only, so it has never seen a VAD label).  On the 400 seed0/fold0
training labels, compare ridge OOF predictions from
  base        : 768-d L2-normalized mean-pool feature
  zspa        : base + 21-d zero-shot side vector
  shuf        : base + the same side rows permuted among the 400
using the same outer folds and the same alpha per fold.

Only the 400 training labels are read.  The 100 fold-out rows are not used here.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

ROOT = Path('/root/autodl-tmp/rankup_project')
DATA = ROOT / 'data/emobank_processed'
COMP2 = ROOT / 'Semi-Supervised-Regression-comp2'
WORK = ROOT / 'Semi-Supervised-Regression-zspa'
OUT = WORK / 'outputs/zspa'
PREREG = WORK / 'docs/M1_ZSPA_PREREG_20261105.md'
SIDE = OUT / 'side_features.parquet'
MANIFEST = COMP2 / 'outputs/p0/fold_manifest.json'
DIMS = ('V', 'A', 'D')
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
OUTER_SEED = 20261105
INNER_SEED = 7702


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def ridge_fit(Xtr, ytr, alpha):
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = (Xtr - mu) / sd
    ym = ytr.mean(0)
    Y = ytr - ym
    A = Z.T @ Z + alpha * np.eye(Z.shape[1])
    w = np.linalg.solve(A, Z.T @ Y)
    return mu, sd, ym, w


def ridge_predict(Xte, params):
    mu, sd, ym, w = params
    return ((Xte - mu) / sd) @ w + ym


def kfold(n, k, seed):
    idx = np.random.default_rng(seed).permutation(n)
    return [idx[i::k] for i in range(k)]


def inner_alpha(Xtr, ytr, alphas):
    """Inner 5-fold CV on the outer-training part; shared across arms by caller."""
    folds = kfold(len(Xtr), 5, INNER_SEED)
    best, best_mse = alphas[0], np.inf
    for a in alphas:
        errs = []
        for f in folds:
            m = np.ones(len(Xtr), bool)
            m[f] = False
            p = ridge_fit(Xtr[m], ytr[m], a)
            pred = ridge_predict(Xtr[~m], p)
            errs.append(float(np.mean((pred - ytr[~m]) ** 2)))
        mse = float(np.mean(errs))
        if mse < best_mse:
            best, best_mse = a, mse
    return best


def macro_metrics(y, p):
    """y, p in 0-1 normalized space; metrics reported on the 1-5 scale."""
    yt, yp = y * 4.0 + 1.0, p * 4.0 + 1.0
    out = {}
    for i, d in enumerate(DIMS):
        a, b = yt[:, i], yp[:, i]
        err = a - b
        mae = float(np.mean(np.abs(err)))
        r = float(pearsonr(a, b).statistic)
        srcc = float(spearmanr(a, b).statistic)
        cov = float(np.mean((a - a.mean()) * (b - b.mean())))
        den = float(np.mean((a - a.mean()) ** 2) + np.mean((b - b.mean()) ** 2) +
                    (a.mean() - b.mean()) ** 2)
        ccc = 2.0 * cov / den if den > 1e-12 else None
        r2 = float(1.0 - np.sum(err ** 2) / np.sum((a - a.mean()) ** 2))
        out[d] = {'mae': mae, 'pearson': r, 'srcc': srcc, 'ccc': ccc, 'r2': r2}
    out['macro'] = {k: float(np.mean([out[d][k] for d in DIMS]))
                    for k in ('mae', 'pearson', 'srcc', 'ccc', 'r2')}
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    OUT.mkdir(parents=True, exist_ok=True)

    man = json.loads(MANIFEST.read_text())
    hold_set = set(str(i) for i in man['fold_ids']['0'])
    lb = pd.read_parquet(DATA / 'lb500_s0' / 'train_lb.parquet')
    lb['id'] = lb['id'].astype(str)
    tr = lb[~lb['id'].isin(hold_set)].reset_index(drop=True)
    if len(tr) != 400:
        raise RuntimeError(f'expected 400 train rows, got {len(tr)}')
    y = tr.loc[:, ['V_norm', 'A_norm', 'D_norm']].to_numpy(np.float64)

    side_df = pd.read_parquet(SIDE)
    side_cols = [c for c in side_df.columns if c not in ('id', 'split')]
    if len(side_cols) != 21:
        raise RuntimeError(f'expected 21 side columns, got {len(side_cols)}')
    s_tr = side_df[side_df['split'] == 'train'].set_index('id').loc[tr['id'], side_cols].to_numpy(np.float64)
    if not np.isfinite(s_tr).all():
        raise RuntimeError('non-finite side features')

    # Label-free features (SimCSE encoder never saw a VAD label).
    sys.path.insert(0, str(COMP2))
    from transformers import AutoTokenizer, AutoModel  # noqa: E402
    from scripts.vad_research.train_acvr import encode  # noqa: E402
    tok = AutoTokenizer.from_pretrained(str(ROOT / 'pretrained/roberta-base-simcse'),
                                        local_files_only=True, use_fast=True)
    enc = AutoModel.from_pretrained(str(ROOT / 'pretrained/roberta-base-simcse'),
                                    local_files_only=True).to(dev).eval()
    feat = encode(enc, tr['text'].astype(str).tolist(), tok, dev).numpy().astype(np.float64)
    if feat.shape != (400, 768):
        raise RuntimeError(f'bad feature shape {feat.shape}')
    print(f'[feat] {feat.shape} norm={np.linalg.norm(feat, axis=1).mean():.4f}', flush=True)

    rng = np.random.default_rng(OUTER_SEED)
    shuf_idx = rng.permutation(400)
    arms = {
        'base': feat,
        'zspa': np.concatenate([feat, s_tr], axis=1),
        'shuf': np.concatenate([feat, s_tr[shuf_idx]], axis=1),
    }
    X_all = {k: v.copy() for k, v in arms.items()}
    preds = {k: np.zeros((400, 3)) for k in arms}
    alphas_by_fold = []
    outer = kfold(400, 5, OUTER_SEED)
    for fi, te in enumerate(outer):
        m = np.ones(400, bool)
        m[te] = False
        # alpha selected on the base arm only, shared by all three arms.
        alpha = inner_alpha(X_all['base'][m], y[m], ALPHAS)
        alphas_by_fold.append(alpha)
        for k in arms:
            params = ridge_fit(X_all[k][m], y[m], alpha)
            preds[k][te] = ridge_predict(X_all[k][te], params)
        print(f'[fold {fi}] n_tr={int(m.sum())} alpha={alpha}', flush=True)

    res = {'candidate': 'ZSPA (Zero-Shot Profile Augmentation)',
           'task_id': 'RESEARCH_0010', 'level': 'gate0_offline',
           'n_train': 400, 'n_holdout_used': 0,
           'features': 'label-free pretrained/roberta-base-simcse mean-pool L2',
           'outer_folds': 5, 'outer_seed': OUTER_SEED,
           'alphas_by_fold': alphas_by_fold,
           'side_features': str(SIDE), 'side_features_sha256': sha256_file(SIDE),
           'prereg_sha256': sha256_file(PREREG),
           'script_sha256': sha256_file(Path(__file__)),
           'arms': {}, 'delta': {}}
    for k in arms:
        m = macro_metrics(y, preds[k])
        res['arms'][k] = m
        print(f"{k:5s} MAE={m['macro']['mae']:.6f} r={m['macro']['pearson']:.4f} "
              f"CCC={m['macro']['ccc']:.4f} R2={m['macro']['r2']:.4f}", flush=True)

    def delta(a_name, b_name):
        return {
            'd_mae': res['arms'][a_name]['macro']['mae'] - res['arms'][b_name]['macro']['mae'],
            'd_ccc': res['arms'][a_name]['macro']['ccc'] - res['arms'][b_name]['macro']['ccc'],
            'd_r2': res['arms'][a_name]['macro']['r2'] - res['arms'][b_name]['macro']['r2'],
            'd_pearson': res['arms'][a_name]['macro']['pearson'] - res['arms'][b_name]['macro']['pearson'],
            'per_dim_mae': {d: res['arms'][a_name][d]['mae'] - res['arms'][b_name][d]['mae'] for d in DIMS},
            'per_dim_ccc': {d: res['arms'][a_name][d]['ccc'] - res['arms'][b_name][d]['ccc'] for d in DIMS},
        }

    res['delta']['zspa_minus_base'] = delta('zspa', 'base')
    res['delta']['zspa_minus_shuf'] = delta('zspa', 'shuf')
    res['delta']['shuf_minus_base'] = delta('shuf', 'base')

    ev_ratio = None
    meta_p = OUT / 'zspa_meta.json'
    if meta_p.exists():
        meta = json.loads(meta_p.read_text())
        ev_ratio = meta.get('pca_explained_variance_ratio_12')
        res['side_max_abs_offdiag_corr_corpus'] = meta.get('side_max_abs_offdiag_corr_corpus')
    col_std = s_tr.std(0)
    corr = np.corrcoef(s_tr.T)
    max_abs_corr = float(np.max(np.abs(corr - np.eye(corr.shape[0]))))
    g3 = bool(np.isfinite(s_tr).all() and (col_std > 1e-8).all() and
              max_abs_corr < 0.98 and (ev_ratio is None or ev_ratio > 0.50))
    d = res['delta']
    g1 = bool(d['zspa_minus_base']['d_mae'] <= -0.0015 and d['zspa_minus_base']['d_ccc'] >= 0.0030)
    g2 = bool(d['zspa_minus_shuf']['d_mae'] <= -0.0010 or d['zspa_minus_shuf']['d_ccc'] >= 0.0020)
    res['checks'] = {
        'G1_gain_mae_le_-0.0015_and_ccc_ge_0.0030': g1,
        'G2_specificity_vs_shuf': g2,
        'G3_non_degeneracy': g3,
        'side_col_std_min': float(col_std.min()),
        'side_max_abs_offdiag_corr_400': max_abs_corr,
        'pca_explained_variance_ratio_12': ev_ratio,
    }
    res['gate0_pass'] = bool(g1 and g2 and g3)
    res['decision'] = 'PASS' if res['gate0_pass'] else 'NO_GO'
    res['dev_read'] = False
    res['test_read'] = False
    res['holdout_labels_used'] = False
    res['holdout_text_used'] = False
    (OUT / 'zspa_gate0.json').write_text(json.dumps(res, indent=2) + '\n')
    print(json.dumps({'delta_zspa_base': d['zspa_minus_base'],
                      'delta_zspa_shuf': d['zspa_minus_shuf'],
                      'checks': res['checks'], 'decision': res['decision']}, indent=2))
    print('DONE', OUT / 'zspa_gate0.json')


if __name__ == '__main__':
    main()
