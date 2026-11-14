#!/usr/bin/env python3
"""Summarize the AMTM seed0/fold0 pilot and apply the frozen Gate 1."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/root/autodl-tmp/rankup_project')
REPO = ROOT / 'Semi-Supervised-Regression-comp2'
WORK = ROOT / 'Semi-Supervised-Regression-amtm'
OUT = WORK / 'outputs/amtm'
PREREG = WORK / 'docs/M1_AMTM_PREREG_20261106.md'
DIMS = ('V', 'A', 'D')
ARMS = ('ctrl', 'amtm', 'rand')
sys.path.insert(0, str(REPO))
from scripts.emobank.train_emobank_supervised import metric_report  # noqa: E402


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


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
        'out_of_range_count': int(m['out_of_range_count']),
    }


def main():
    data, meta = {}, {}
    base_index = None
    for arm in ARMS:
        d = pd.read_parquet(OUT / f'seed0_fold0/{arm}/oof_predictions.parquet').set_index('id')
        if base_index is None:
            base_index = d.index
        if not d.index.equals(base_index):
            d = d.loc[base_index]
        data[arm] = d
        meta[arm] = json.loads((OUT / f'seed0_fold0/{arm}/amtm_metrics.json').read_text())
    ids = base_index
    y = data['ctrl'][[f'y_{k}' for k in DIMS]].to_numpy(np.float64)
    n = len(y)
    preds = {arm: data[arm][[f'raw_{k}' for k in DIMS]].to_numpy(np.float64)
             for arm in ARMS}
    vpreds = {arm: data[arm][[f'vrr_{k}' for k in DIMS]].to_numpy(np.float64)
              for arm in ARMS}
    mets = {arm: metrics(y, preds[arm]) for arm in ARMS}
    vmets = {arm: metrics(y, vpreds[arm]) for arm in ARMS}

    rng = np.random.RandomState(20261106)
    idx = rng.randint(0, n, size=(10000, n))
    boot = {}
    for name, pa, pb in (('amtm_minus_ctrl', 'amtm', 'ctrl'),
                         ('amtm_minus_rand', 'amtm', 'rand'),
                         ('rand_minus_ctrl', 'rand', 'ctrl')):
        dmae, dccc, dr2 = [], [], []
        for b in idx:
            A = metrics(y[b], preds[pa][b])
            B = metrics(y[b], preds[pb][b])
            dmae.append(A['macro_mae'] - B['macro_mae'])
            dccc.append(A['macro_ccc'] - B['macro_ccc'])
            dr2.append(A['macro_r2'] - B['macro_r2'])
        boot[name] = {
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

    def delta(a, b):
        return {
            'd_mae': mets[a]['macro_mae'] - mets[b]['macro_mae'],
            'd_ccc': mets[a]['macro_ccc'] - mets[b]['macro_ccc'],
            'd_r2': mets[a]['macro_r2'] - mets[b]['macro_r2'],
            'd_pearson': mets[a]['macro_pearson'] - mets[b]['macro_pearson'],
            'per_dim_mae_delta': {d: mets[a]['per_dim'][d]['mae'] -
                                  mets[b]['per_dim'][d]['mae'] for d in DIMS},
            'per_dim_ccc_delta': {d: mets[a]['per_dim'][d]['ccc'] -
                                  mets[b]['per_dim'][d]['ccc'] for d in DIMS},
            'per_dim_r2': {d: mets[a]['per_dim'][d]['r2'] for d in DIMS},
        }

    delta_amtm_ctrl = delta('amtm', 'ctrl')
    delta_amtm_rand = delta('amtm', 'rand')
    delta_rand_ctrl = delta('rand', 'ctrl')
    sd_drop = {d: mets['ctrl']['sd_ratio'][d] - mets['amtm']['sd_ratio'][d]
               for d in DIMS}

    checks = {
        'P1_amtm_mae_le_-0.0020': bool(delta_amtm_ctrl['d_mae'] <= -0.0020),
        'P2_amtm_ccc_ge_+0.0050': bool(delta_amtm_ctrl['d_ccc'] >= 0.0050),
        'P3_amtm_specific_vs_rand': bool(delta_amtm_rand['d_mae'] <= -0.0010
                                         or delta_amtm_rand['d_ccc'] >= 0.0030),
        'P4_no_amtm_dim_r2_below_-0.10': bool(
            all(mets['amtm']['per_dim'][d]['r2'] >= -0.10 for d in DIMS)),
        'P5_no_sd_ratio_drop_gt_0.03': bool(all(sd_drop[d] <= 0.03 for d in DIMS)),
    }
    decision = 'GO_CANDIDATE' if all(checks.values()) else 'NO-GO'
    gate0 = json.loads((OUT / 'gate0/gate0.json').read_text())

    summary = {
        'candidate': 'AMTM (Affect-Masked Token Modeling)',
        'task_id': 'RESEARCH_0013',
        'experiment': 'seed0/fold0 bounded pilot: 96-step L1 readout + '
                      'lambda * masked-affect-token CE on 6657 unlabeled sentences',
        'n_holdout': n,
        'arms': {arm: {'raw': mets[arm], 'vrr': vmets[arm],
                       'lambda_u': meta[arm].get('lambda_u'),
                       'mask_stats': meta[arm].get('mask_stats')} for arm in ARMS},
        'delta_amtm_minus_ctrl': delta_amtm_ctrl,
        'delta_rand_minus_ctrl': delta_rand_ctrl,
        'delta_amtm_minus_rand': delta_amtm_rand,
        'paired_bootstrap': boot,
        'sd_ratio_drop_amtm_vs_ctrl': sd_drop,
        'gate1_checks': checks,
        'decision': decision,
        'gate0': {
            'decision': gate0.get('decision'),
            'checks': gate0.get('checks'),
            'coverage': gate0.get('coverage'),
            'learnability': gate0.get('learnability'),
            'gradient': gate0.get('gradient'),
            'sha256': sha256_file(OUT / 'gate0/gate0.json'),
        },
        'prereg_sha256': sha256_file(PREREG),
        'note': 'Student Raw is the primary training-end endpoint; Student Final '
                '(VRR) is reported separately and cannot rescue a Raw failure.',
    }
    (OUT / 'amtm_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (OUT / 'gate1.json').write_text(json.dumps({
        'checks': checks, 'decision': decision,
        'delta_amtm_minus_ctrl': delta_amtm_ctrl,
        'delta_amtm_minus_rand': delta_amtm_rand,
        'paired_bootstrap': boot,
    }, indent=2) + '\n')

    print(json.dumps({
        'decision': decision,
        'ctrl_raw': mets['ctrl'],
        'amtm_raw': mets['amtm'],
        'rand_raw': mets['rand'],
        'ctrl_vrr_mae': vmets['ctrl']['macro_mae'],
        'amtm_vrr_mae': vmets['amtm']['macro_mae'],
        'rand_vrr_mae': vmets['rand']['macro_mae'],
        'delta_amtm_minus_ctrl': delta_amtm_ctrl,
        'delta_amtm_minus_rand': delta_amtm_rand,
        'bootstrap': boot,
        'checks': checks,
        'gate0_pass': gate0.get('gate0_pass'),
    }, indent=2))


if __name__ == '__main__':
    main()
