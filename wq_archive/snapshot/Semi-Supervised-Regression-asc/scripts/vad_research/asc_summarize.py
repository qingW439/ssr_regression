#!/usr/bin/env python3
"""Summarize the ASC seed0/fold0 pilot and apply the pre-registered Gate 1."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/root/autodl-tmp/rankup_project')
WORK = ROOT / 'Semi-Supervised-Regression-asc'
sys.path.insert(0, str(ROOT / 'Semi-Supervised-Regression-comp2'))
from scripts.emobank.train_emobank_supervised import metric_report  # noqa: E402

DIMS = ('V', 'A', 'D')
ARMS = ('ctrl', 'adj', 'rand')
OUT = WORK / 'outputs/asc'


def metrics(y, p):
    m = metric_report(y, p)
    return {
        'macro_mae': float(m['macro_mae_original_scale']),
        'macro_pearson': float(np.mean([m[d]['pearson'] for d in DIMS])),
        'macro_ccc': float(np.mean([m[d]['ccc'] for d in DIMS])),
        'macro_r2': float(np.mean([m[d]['r2'] for d in DIMS])),
        'per_dim': {d: {k: float(m[d][k]) for k in ('mae', 'pearson', 'ccc', 'r2')}
                    for d in DIMS},
        'pred_std': {d: float(p[:, i].std()) for i, d in enumerate(DIMS)},
        'true_std': {d: float(y[:, i].std()) for i, d in enumerate(DIMS)},
        'mean_bias': {d: float((p[:, i] - y[:, i]).mean()) for i, d in enumerate(DIMS)},
    }


def main():
    data = {}
    base_index = None
    for arm in ARMS:
        d = pd.read_parquet(
            OUT / f'seed0_fold0/{arm}/oof_predictions.parquet').set_index('id')
        if base_index is None:
            base_index = d.index
        if not d.index.equals(base_index):
            d = d.loc[base_index]
        data[arm] = d
    ids = base_index
    y = data['ctrl'][[f'y_{k}' for k in DIMS]].to_numpy(np.float64)
    n = len(y)
    preds = {arm: data[arm][[f'raw_{k}' for k in DIMS]].to_numpy(np.float64)
             for arm in ARMS}
    vpreds = {arm: data[arm][[f'vrr_{k}' for k in DIMS]].to_numpy(np.float64)
              for arm in ARMS}
    mets = {arm: metrics(y, preds[arm]) for arm in ARMS}
    vmets = {arm: metrics(y, vpreds[arm]) for arm in ARMS}

    rng = np.random.RandomState(20261105)
    idx = rng.randint(0, n, size=(10000, n))
    boot = {}
    for arm in ('adj', 'rand'):
        dmae, dccc, dr2 = [], [], []
        for b in idx:
            a = metrics(y[b], preds[arm][b])
            c = metrics(y[b], preds['ctrl'][b])
            dmae.append(a['macro_mae'] - c['macro_mae'])
            dccc.append(a['macro_ccc'] - c['macro_ccc'])
            dr2.append(a['macro_r2'] - c['macro_r2'])
        boot[arm] = {
            'd_mae': {'mean': float(np.mean(dmae)),
                      'ci95': [float(np.percentile(dmae, 2.5)),
                               float(np.percentile(dmae, 97.5))]},
            'd_ccc': {'mean': float(np.mean(dccc)),
                      'ci95': [float(np.percentile(dccc, 2.5)),
                               float(np.percentile(dccc, 97.5))]},
            'd_r2': {'mean': float(np.mean(dr2)),
                     'ci95': [float(np.percentile(dr2, 2.5)),
                              float(np.percentile(dr2, 97.5))]},
        }

    delta = {}
    for arm in ('adj', 'rand'):
        delta[arm] = {
            'd_mae': mets[arm]['macro_mae'] - mets['ctrl']['macro_mae'],
            'd_ccc': mets[arm]['macro_ccc'] - mets['ctrl']['macro_ccc'],
            'd_r2': mets[arm]['macro_r2'] - mets['ctrl']['macro_r2'],
            'd_pearson': mets[arm]['macro_pearson'] - mets['ctrl']['macro_pearson'],
            'per_dim_mae_delta': {
                d: mets[arm]['per_dim'][d]['mae'] -
                mets['ctrl']['per_dim'][d]['mae'] for d in DIMS},
            'per_dim_ccc_delta': {
                d: mets[arm]['per_dim'][d]['ccc'] -
                mets['ctrl']['per_dim'][d]['ccc'] for d in DIMS},
            'per_dim_r2': {d: mets[arm]['per_dim'][d]['r2'] for d in DIMS},
        }

    specific_mae = delta['adj']['d_mae'] - delta['rand']['d_mae']
    specific_ccc = delta['adj']['d_ccc'] - delta['rand']['d_ccc']
    checks = {
        'adj_mae_improve_ge_0.0020': delta['adj']['d_mae'] <= -0.0020,
        'adj_ccc_improve_ge_0.0050': delta['adj']['d_ccc'] >= 0.0050,
        'bootstrap_mae_ci_upper_lt_0':
            boot['adj']['d_mae']['ci95'][1] < 0.0,
        'bootstrap_ccc_ci_lower_gt_0':
            boot['adj']['d_ccc']['ci95'][0] > 0.0,
        'no_adj_dim_r2_below_-0.10':
            all(mets['adj']['per_dim'][d]['r2'] >= -0.10 for d in DIMS),
        'adj_specific_vs_rand':
            (specific_mae <= -0.0010) or (specific_ccc >= 0.0030),
    }
    decision = 'GO_CANDIDATE' if all(checks.values()) else 'NO-GO'
    gate0 = json.loads((OUT / 'asc_gate0.json').read_text())
    summary = {
        'candidate': 'ASC (Adjacent-Sentence Contrastive)',
        'experiment': 'seed0/fold0 bounded pilot: 1 epoch unlabeled InfoNCE + '
                      '96-step pure-supervision readout from UVR base',
        'n_holdout': n,
        'arms': {arm: {'raw': mets[arm], 'vrr': vmets[arm]} for arm in ARMS},
        'delta_vs_matched_ctrl': delta,
        'delta_adj_minus_rand': {
            'd_mae': specific_mae, 'd_ccc': specific_ccc,
            'd_r2': delta['adj']['d_r2'] - delta['rand']['d_r2'],
        },
        'paired_bootstrap_vs_ctrl': boot,
        'gate1_checks': checks,
        'decision': decision,
        'gate0': gate0,
        'contrastive_corpus': 'intersection of lb500_s0/s1/s2 train_ulb '
                              '(6657 sentences); holdout text excluded',
        'note': 'Student Raw is the primary training-end endpoint; Student '
                'Final (VRR) is reported separately and cannot rescue a Raw '
                'failure.',
    }
    (OUT / 'asc_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({
        'decision': decision,
        'ctrl_raw': mets['ctrl'],
        'adj_raw': mets['adj'],
        'rand_raw': mets['rand'],
        'ctrl_vrr_mae': vmets['ctrl']['macro_mae'],
        'adj_vrr_mae': vmets['adj']['macro_mae'],
        'rand_vrr_mae': vmets['rand']['macro_mae'],
        'delta': delta,
        'bootstrap': boot,
        'checks': checks,
        'gate0_pass': gate0['gate0_pass'],
    }, indent=2))


if __name__ == '__main__':
    main()
