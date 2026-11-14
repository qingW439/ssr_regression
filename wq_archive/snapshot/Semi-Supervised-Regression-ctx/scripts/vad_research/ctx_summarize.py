#!/usr/bin/env python3
"""Summarize the CxT seed0/fold0 pilot and apply the pre-registered Gate 1."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/root/autodl-tmp/rankup_project')
WORK = ROOT / 'Semi-Supervised-Regression-ctx'
sys.path.insert(0, str(ROOT / 'Semi-Supervised-Regression-comp2'))
from scripts.emobank.train_emobank_supervised import metric_report  # noqa: E402

DIMS = ('V', 'A', 'D')
ARMS = ('none', 'real', 'random')


def metrics(y, p):
    m = metric_report(y, p)
    return {
        'macro_mae': float(m['macro_mae_original_scale']),
        'macro_pearson': float(np.mean([m[d]['pearson'] for d in DIMS])),
        'macro_ccc': float(np.mean([m[d]['ccc'] for d in DIMS])),
        'macro_r2': float(np.mean([m[d]['r2'] for d in DIMS])),
        'per_dim': {d: {k: float(m[d][k]) for k in ('mae', 'pearson', 'ccc', 'r2')} for d in DIMS},
        'pred_std': {d: float(p[:, i].std()) for i, d in enumerate(DIMS)},
        'true_std': {d: float(y[:, i].std()) for i, d in enumerate(DIMS)},
        'mean_bias': {d: float((p[:, i] - y[:, i]).mean()) for i, d in enumerate(DIMS)},
    }


def main():
    data = {}
    base_index = None
    for arm in ARMS:
        d = pd.read_parquet(WORK / f'outputs/ctx/seed0_fold0/{arm}/oof_predictions.parquet').set_index('id')
        if base_index is None:
            base_index = d.index
        data[arm] = d.loc[base_index]
    ids = base_index
    y = data['none'][[f'y_{k}' for k in DIMS]].to_numpy(np.float64)
    n = len(y)
    preds = {arm: data[arm][[f'raw_{k}' for k in DIMS]].to_numpy(np.float64) for arm in ARMS}
    vpreds = {arm: data[arm][[f'vrr_{k}' for k in DIMS]].to_numpy(np.float64) for arm in ARMS}
    mets = {arm: metrics(y, preds[arm]) for arm in ARMS}
    vmets = {arm: metrics(y, vpreds[arm]) for arm in ARMS}

    rng = np.random.RandomState(20261105)
    idx = rng.randint(0, n, size=(10000, n))
    boot = {}
    for arm in ('real', 'random'):
        dmae, dccc, dr2 = [], [], []
        for b in idx:
            a = metrics(y[b], preds[arm][b])
            c = metrics(y[b], preds['none'][b])
            dmae.append(a['macro_mae'] - c['macro_mae'])
            dccc.append(a['macro_ccc'] - c['macro_ccc'])
            dr2.append(a['macro_r2'] - c['macro_r2'])
        boot[arm] = {
            'd_mae': {'mean': float(np.mean(dmae)),
                      'ci95': [float(np.percentile(dmae, 2.5)), float(np.percentile(dmae, 97.5))]},
            'd_ccc': {'mean': float(np.mean(dccc)),
                      'ci95': [float(np.percentile(dccc, 2.5)), float(np.percentile(dccc, 97.5))]},
            'd_r2': {'mean': float(np.mean(dr2)),
                     'ci95': [float(np.percentile(dr2, 2.5)), float(np.percentile(dr2, 97.5))]},
        }

    delta = {}
    for arm in ('real', 'random'):
        delta[arm] = {
            'd_mae': mets[arm]['macro_mae'] - mets['none']['macro_mae'],
            'd_ccc': mets[arm]['macro_ccc'] - mets['none']['macro_ccc'],
            'd_r2': mets[arm]['macro_r2'] - mets['none']['macro_r2'],
            'd_pearson': mets[arm]['macro_pearson'] - mets['none']['macro_pearson'],
            'per_dim_mae_delta': {d: mets[arm]['per_dim'][d]['mae'] - mets['none']['per_dim'][d]['mae'] for d in DIMS},
            'per_dim_ccc_delta': {d: mets[arm]['per_dim'][d]['ccc'] - mets['none']['per_dim'][d]['ccc'] for d in DIMS},
        }

    checks = {
        'real_mae_improve_ge_0.0020': delta['real']['d_mae'] <= -0.0020,
        'real_ccc_improve_ge_0.0050': delta['real']['d_ccc'] >= 0.0050,
        'random_does_not_reproduce': (delta['random']['d_mae'] > -0.0010 or delta['random']['d_ccc'] < 0.0020),
        'no_dim_r2_below_-0.10': all(mets['real']['per_dim'][d]['r2'] >= -0.10 for d in DIMS),
        'raw_gain_present': delta['real']['d_mae'] <= -0.0020,
    }
    decision = 'GO_CANDIDATE' if all(checks.values()) else 'NO-GO'
    summary = {
        'candidate': 'CxT (Contextual unlabeled Text)',
        'experiment': 'seed0/fold0 bounded pilot, 96-step pure-supervision branch from UVR base',
        'n_holdout': n,
        'arms': {arm: {'raw': mets[arm], 'vrr': vmets[arm]} for arm in ARMS},
        'delta_vs_matched_none': delta,
        'paired_bootstrap_vs_none': boot,
        'gate1_checks': checks,
        'decision': decision,
        'gate0': json.loads((WORK / 'outputs/ctx/ctx_gate0.json').read_text()),
        'context_pool': 'unlabeled train_ulb only (7562)',
        'note': 'Student Raw is the primary training-end endpoint; Student Final (VRR) is reported separately.',
    }
    (WORK / 'outputs/ctx/ctx_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({
        'decision': decision,
        'none_raw': mets['none'],
        'real_raw': mets['real'],
        'random_raw': mets['random'],
        'delta': delta,
        'bootstrap': boot,
        'checks': checks,
        'vrr_none_real': {'none': vmets['none']['macro_mae'], 'real': vmets['real']['macro_mae']},
    }, indent=2))


if __name__ == '__main__':
    main()
