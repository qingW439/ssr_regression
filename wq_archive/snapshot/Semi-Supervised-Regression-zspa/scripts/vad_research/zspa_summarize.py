#!/usr/bin/env python3
"""RESEARCH_0010 ZSPA summary: Gate-1 deltas, paired bootstrap, decision."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

ROOT = Path('/root/autodl-tmp/rankup_project')
WORK = ROOT / 'Semi-Supervised-Regression-zspa'
OUT = WORK / 'outputs/zspa'
BASE = OUT / 'seed0_fold0'
DIMS = ('V', 'A', 'D')
ARMS = ('ctrl', 'zspa', 'shuf')
B = 10000
SEED = 20261105


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def macro(y, p):
    yt, yp = y * 4.0 + 1.0, p * 4.0 + 1.0
    out = {}
    for i, d in enumerate(DIMS):
        a, b = yt[:, i], yp[:, i]
        err = a - b
        cov = float(np.mean((a - a.mean()) * (b - b.mean())))
        den = float(np.mean((a - a.mean()) ** 2) + np.mean((b - b.mean()) ** 2) +
                    (a.mean() - b.mean()) ** 2)
        out[d] = {'mae': float(np.mean(np.abs(err))),
                  'pearson': float(pearsonr(a, b).statistic),
                  'ccc': float(2.0 * cov / den) if den > 1e-12 else np.nan,
                  'r2': float(1.0 - np.sum(err ** 2) / np.sum((a - a.mean()) ** 2)),
                  'sd_ratio': float(b.std() / a.std())}
    out['macro'] = {k: float(np.mean([out[d][k] for d in DIMS]))
                    for k in ('mae', 'pearson', 'ccc', 'r2')}
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', type=Path, default=BASE)
    ap.add_argument('--out', type=Path, default=OUT / 'zspa_summary.json')
    a = ap.parse_args()
    base_dir, out_path = a.base, a.out
    summary = {'candidate': 'ZSPA (Zero-Shot Profile Augmentation)',
               'task_id': 'RESEARCH_0010', 'level': 'seed0_fold0_pilot',
               'base_dir': str(base_dir),
               'arms': {}, 'delta_vs_ctrl': {}, 'delta_zspa_minus_shuf': {}}
    dfs, mets = {}, {}
    for arm in ARMS:
        p = base_dir / arm / 'oof_predictions.parquet'
        if not p.exists():
            raise SystemExit(f'missing {p}')
        df = pd.read_parquet(p)
        if len(df) != 100:
            raise SystemExit(f'{arm}: expected 100 rows, got {len(df)}')
        df = df.sort_values('id').reset_index(drop=True)
        dfs[arm] = df
        mets[arm] = json.loads((base_dir / arm / 'zspa_metrics.json').read_text())
    ids = dfs['ctrl']['id'].tolist()
    for arm in ARMS:
        if dfs[arm]['id'].tolist() != ids:
            raise SystemExit(f'{arm}: id order mismatch')
    y = dfs['ctrl'][['y_V', 'y_A', 'y_D']].to_numpy(float)
    for arm in ARMS:
        if not np.allclose(dfs[arm][['y_V', 'y_A', 'y_D']].to_numpy(float), y):
            raise SystemExit(f'{arm}: label mismatch')

    for arm in ARMS:
        raw = mets[arm]['raw']
        summary['arms'][arm] = {
            'raw': raw,
            'raw_recomputed_macro': macro(y, dfs[arm][['raw_V', 'raw_A', 'raw_D']].to_numpy(float))['macro'],
            'vrr': mets[arm]['vrr'],
            'side_w_norm_end': mets[arm].get('side_w_norm_end'),
            'sup_loss_first': mets[arm].get('sup_loss_first'),
            'sup_loss_last': mets[arm].get('sup_loss_last'),
            'metrics_sha256': sha256_file(base_dir / arm / 'zspa_metrics.json'),
            'oof_sha256': sha256_file(base_dir / arm / 'oof_predictions.parquet'),
        }

    def delta(a, b):
        ma, mb = mets[a]['raw'], mets[b]['raw']
        return {
            'd_mae': ma['macro_mae'] - mb['macro_mae'],
            'd_ccc': ma['macro_ccc'] - mb['macro_ccc'],
            'd_r2': ma['macro_r2'] - mb['macro_r2'],
            'd_pearson': ma['macro_pearson'] - mb['macro_pearson'],
            'per_dim_mae': {d: ma['per_dim'][d]['mae'] - mb['per_dim'][d]['mae'] for d in DIMS},
            'per_dim_ccc': {d: ma['per_dim'][d]['ccc'] - mb['per_dim'][d]['ccc'] for d in DIMS},
            'per_dim_r2': {d: ma['per_dim'][d]['r2'] for d in DIMS},
            'per_dim_sd_ratio_delta': {d: ma['sd_ratio'][d] - mb['sd_ratio'][d] for d in DIMS},
        }

    summary['delta_vs_ctrl']['zspa'] = delta('zspa', 'ctrl')
    summary['delta_vs_ctrl']['shuf'] = delta('shuf', 'ctrl')
    summary['delta_zspa_minus_shuf'] = delta('zspa', 'shuf')

    # paired bootstrap over the 100 OOF rows
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(y), size=(B, len(y)))
    boot = {}
    for a, b in (('zspa', 'ctrl'), ('zspa', 'shuf'), ('shuf', 'ctrl')):
        pa = dfs[a][['raw_V', 'raw_A', 'raw_D']].to_numpy(float)
        pb = dfs[b][['raw_V', 'raw_A', 'raw_D']].to_numpy(float)
        d_mae, d_ccc, d_r2 = [], [], []
        for ii in idx:
            ya, yb = y[ii], y[ii]
            d_mae.append(macro(ya, pa[ii])['macro']['mae'] - macro(yb, pb[ii])['macro']['mae'])
            d_ccc.append(macro(ya, pa[ii])['macro']['ccc'] - macro(yb, pb[ii])['macro']['ccc'])
            d_r2.append(macro(ya, pa[ii])['macro']['r2'] - macro(yb, pb[ii])['macro']['r2'])
        boot[f'{a}_minus_{b}'] = {
            'd_mae': {'mean': float(np.mean(d_mae)), 'ci95': [float(np.percentile(d_mae, 2.5)), float(np.percentile(d_mae, 97.5))]},
            'd_ccc': {'mean': float(np.mean(d_ccc)), 'ci95': [float(np.percentile(d_ccc, 2.5)), float(np.percentile(d_ccc, 97.5))]},
            'd_r2': {'mean': float(np.mean(d_r2)), 'ci95': [float(np.percentile(d_r2, 2.5)), float(np.percentile(d_r2, 97.5))]},
        }
    summary['paired_bootstrap'] = boot

    dz = summary['delta_vs_ctrl']['zspa']
    ds = summary['delta_zspa_minus_shuf']
    checks = {
        'zspa_mae_improve_ge_0.0020': bool(dz['d_mae'] <= -0.0020),
        'zspa_ccc_improve_ge_0.0050': bool(dz['d_ccc'] >= 0.0050),
        'zspa_specific_vs_shuf': bool(ds['d_mae'] <= -0.0010 or ds['d_ccc'] >= 0.0030),
        'no_zspa_dim_r2_below_-0.10': bool(all(dz['per_dim_r2'][d] >= -0.10 for d in DIMS)),
        'sd_ratio_not_lower_by_gt_0.03': bool(all(dz['per_dim_sd_ratio_delta'][d] >= -0.03 for d in DIMS)),
    }
    summary['gate1_checks'] = checks
    summary['gate1_pass'] = bool(all(checks.values()))
    summary['decision'] = 'GO_CANDIDATE' if summary['gate1_pass'] else 'NO_GO'
    summary['bootstrap_note'] = ('Paired bootstrap is reported, not gated: n=100 cannot resolve '
                                 'a 0.002 MAE effect; CI support is deferred to the 3-seed x 5-fold '
                                 'V2 admission, as pre-registered.')
    summary['dev_read'] = False
    summary['test_read'] = False
    summary['holdout_labels_used_in_training'] = False
    summary['prereg_sha256'] = sha256_file(WORK / 'docs/M1_ZSPA_PREREG_20261105.md')
    summary['train_script_sha256'] = sha256_file(WORK / 'scripts/vad_research/train_zspa_fold.py')
    summary['summarize_script_sha256'] = sha256_file(Path(__file__))
    out_path.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({'delta_vs_ctrl': summary['delta_vs_ctrl'],
                      'delta_zspa_minus_shuf': ds,
                      'bootstrap': boot['zspa_minus_ctrl'],
                      'checks': checks, 'decision': summary['decision']}, indent=2))
    print('DONE', out_path)


if __name__ == '__main__':
    main()
