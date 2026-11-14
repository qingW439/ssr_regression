#!/usr/bin/env python3
"""Summarize the ZSL seed0/fold0 pilot and apply the pre-registered Gate 1."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/root/autodl-tmp/rankup_project')
WORK = ROOT / 'Semi-Supervised-Regression-zsl'
sys.path.insert(0, str(ROOT / 'Semi-Supervised-Regression-comp2'))
from scripts.emobank.train_emobank_supervised import metric_report  # noqa: E402

DIMS = ('V', 'A', 'D')
ARMS = ('ctrl', 'zsl', 'shuf')
OUT = WORK / 'outputs/zsl'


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
        'sd_ratio': {d: float(p[:, i].std() / max(y[:, i].std(), 1e-12))
                     for i, d in enumerate(DIMS)},
        'mean_bias': {d: float((p[:, i] - y[:, i]).mean()) for i, d in enumerate(DIMS)},
    }


def fast(y, p):
    """Vectorized macro MAE / CCC / R2 for bootstrap (original scale)."""
    yt = y * 4.0 + 1.0
    pt = p * 4.0 + 1.0
    mae = np.mean(np.abs(yt - pt))
    cccs, r2s = [], []
    for j in range(3):
        a, b = yt[:, j], pt[:, j]
        am, bm = a.mean(), b.mean()
        av, bv = ((a - am) ** 2).mean(), ((b - bm) ** 2).mean()
        cov = ((a - am) * (b - bm)).mean()
        cccs.append(2.0 * cov / (av + bv + (am - bm) ** 2))
        r2s.append(1.0 - ((a - b) ** 2).sum() / ((a - am) ** 2).sum())
    return float(mae), float(np.mean(cccs)), float(np.mean(r2s))


def main():
    data, base_index = {}, None
    for arm in ARMS:
        d = pd.read_parquet(OUT / f'seed0_fold0/{arm}/oof_predictions.parquet').set_index('id')
        if base_index is None:
            base_index = d.index
        if not d.index.equals(base_index):
            d = d.loc[base_index]
        data[arm] = d
    y = data['ctrl'][[f'y_{k}' for k in DIMS]].to_numpy(np.float64)
    n = len(y)
    preds = {a: data[a][[f'raw_{k}' for k in DIMS]].to_numpy(np.float64) for a in ARMS}
    vpreds = {a: data[a][[f'vrr_{k}' for k in DIMS]].to_numpy(np.float64) for a in ARMS}
    mets = {a: metrics(y, preds[a]) for a in ARMS}
    vmets = {a: metrics(y, vpreds[a]) for a in ARMS}

    rng = np.random.RandomState(20261105)
    idx = rng.randint(0, n, size=(10000, n))
    boot = {}
    for arm in ('zsl', 'shuf'):
        dmae, dccc, dr2 = [], [], []
        for b in idx:
            am, ac, ar = fast(y[b], preds[arm][b])
            cm, cc, cr = fast(y[b], preds['ctrl'][b])
            dmae.append(am - cm)
            dccc.append(ac - cc)
            dr2.append(ar - cr)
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
    for arm in ('zsl', 'shuf'):
        delta[arm] = {
            'd_mae': mets[arm]['macro_mae'] - mets['ctrl']['macro_mae'],
            'd_ccc': mets[arm]['macro_ccc'] - mets['ctrl']['macro_ccc'],
            'd_r2': mets[arm]['macro_r2'] - mets['ctrl']['macro_r2'],
            'd_pearson': mets[arm]['macro_pearson'] - mets['ctrl']['macro_pearson'],
            'per_dim_mae_delta': {d: mets[arm]['per_dim'][d]['mae'] -
                                  mets['ctrl']['per_dim'][d]['mae'] for d in DIMS},
            'per_dim_ccc_delta': {d: mets[arm]['per_dim'][d]['ccc'] -
                                  mets['ctrl']['per_dim'][d]['ccc'] for d in DIMS},
            'per_dim_r2': {d: mets[arm]['per_dim'][d]['r2'] for d in DIMS},
            'per_dim_sd_ratio': {d: mets[arm]['sd_ratio'][d] for d in DIMS},
        }

    specific_mae = delta['zsl']['d_mae'] - delta['shuf']['d_mae']
    specific_ccc = delta['zsl']['d_ccc'] - delta['shuf']['d_ccc']
    checks = {
        'zsl_mae_improve_ge_0.0020': delta['zsl']['d_mae'] <= -0.0020,
        'zsl_ccc_improve_ge_0.0050': delta['zsl']['d_ccc'] >= 0.0050,
        'bootstrap_mae_ci_upper_lt_0': boot['zsl']['d_mae']['ci95'][1] < 0.0,
        'bootstrap_ccc_ci_lower_gt_0': boot['zsl']['d_ccc']['ci95'][0] > 0.0,
        'no_zsl_dim_r2_below_-0.10': all(
            mets['zsl']['per_dim'][d]['r2'] >= -0.10 for d in DIMS),
        'zsl_specific_vs_shuf': (specific_mae <= -0.0010) or (specific_ccc >= 0.0030),
    }
    decision = 'GO_CANDIDATE' if all(checks.values()) else 'NO-GO'
    gate0 = json.loads((OUT / 'zsl_gate0.json').read_text())
    summary = {
        'candidate': 'ZSL (Zero-shot Semantic Labeler)',
        'experiment': 'seed0/fold0 bounded pilot: 96-step supervised readout from '
                      'the frozen UVR base, + lambda*MSE to affine-calibrated '
                      'zero-shot MLM weak VAD targets on 6657 unlabeled sentences',
        'n_holdout': n,
        'arms': {a: {'raw': mets[a], 'vrr': vmets[a]} for a in ARMS},
        'delta_vs_matched_ctrl': delta,
        'delta_zsl_minus_shuf': {
            'd_mae': specific_mae, 'd_ccc': specific_ccc,
            'd_r2': delta['zsl']['d_r2'] - delta['shuf']['d_r2'],
        },
        'paired_bootstrap_vs_ctrl': boot,
        'gate1_checks': checks,
        'decision': decision,
        'gate0_key': {k: gate0[k] for k in (
            'spearman_rho', 'abs_spearman', 'true_macro_abs_rho',
            'dimswap_macro_abs_rho', 'grad_ratio', 'lambda_for_10pct',
            'checks', 'gate0_pass')},
        'note': 'Student Raw is the primary endpoint. Student Final (VRR) is '
                'reported separately and cannot rescue a Raw failure. No seeds '
                '1/2 and no five-fold were run.',
    }
    (OUT / 'zsl_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({
        'decision': decision,
        'ctrl_raw': mets['ctrl'],
        'zsl_raw': mets['zsl'],
        'shuf_raw': mets['shuf'],
        'ctrl_vrr_mae': vmets['ctrl']['macro_mae'],
        'zsl_vrr_mae': vmets['zsl']['macro_mae'],
        'shuf_vrr_mae': vmets['shuf']['macro_mae'],
        'delta': delta,
        'bootstrap': boot,
        'checks': checks,
    }, indent=2))


if __name__ == '__main__':
    main()
