#!/usr/bin/env python3
"""RESEARCH_0006 RMSC pilot summarizer (seed0/fold0, three arms)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DIMS = ('V', 'A', 'D')
WORK = Path('/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-msc')


def ccc(y, p):
    my, mp = y.mean(), p.mean()
    vy, vp = y.var(), p.var()
    cov = ((y - my) * (p - mp)).mean()
    return float(2 * cov / max(vy + vp + (my - mp) ** 2, 1e-12))


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))


def macro(df, prefix):
    vals = {}
    maes, cccs, r2s = [], [], []
    for d in DIMS:
        y = df[f'y_{d}'].to_numpy()
        p = df[f'{prefix}_{d}'].to_numpy()
        maes.append(np.abs(y - p).mean())
        cccs.append(ccc(y, p))
        r2s.append(r2(y, p))
    vals['mae'] = float(np.mean(maes))
    vals['ccc'] = float(np.mean(cccs))
    vals['r2'] = float(np.mean(r2s))
    vals['per_dim_r2'] = {d: r2s[i] for i, d in enumerate(DIMS)}
    return vals


def boot2(dfa, dfa_prefix, dfb, dfb_prefix):
    merged = dfa[['id'] + [f'y_{d}' for d in DIMS]
                 + [f'{dfa_prefix}_{d}' for d in DIMS]].merge(
        dfb[['id'] + [f'{dfb_prefix}_{d}' for d in DIMS]], on='id')
    merged = merged.rename(columns={f'{dfa_prefix}_{d}': f'a_{d}'
                                    for d in DIMS})
    merged = merged.rename(columns={f'{dfb_prefix}_{d}': f'b_{d}'
                                    for d in DIMS})
    rng = np.random.default_rng(20261105)
    n = len(merged)
    yv = {d: merged[f'y_{d}'].to_numpy() for d in DIMS}
    av = {d: merged[f'a_{d}'].to_numpy() for d in DIMS}
    bv = {d: merged[f'b_{d}'].to_numpy() for d in DIMS}
    acc = {'mae': [], 'ccc': [], 'r2': []}
    for _ in range(10000):
        idx = rng.integers(0, n, n)
        ma, mb, ca, cb, ra, rb = [], [], [], [], [], []
        for d in DIMS:
            yy, aa, bb = yv[d][idx], av[d][idx], bv[d][idx]
            ma.append(np.abs(yy - aa).mean())
            mb.append(np.abs(yy - bb).mean())
            ca.append(ccc(yy, aa))
            cb.append(ccc(yy, bb))
            ra.append(r2(yy, aa))
            rb.append(r2(yy, bb))
        # metric_report reports the 1-5 original scale; normalized labels x4
        acc['mae'].append(4.0 * (np.mean(ma) - np.mean(mb)))
        acc['ccc'].append(np.mean(ca) - np.mean(cb))
        acc['r2'].append(np.mean(ra) - np.mean(rb))
    return {k: {'delta_mean': float(np.mean(v)),
                'delta_ci95': [float(np.quantile(v, 0.025)),
                               float(np.quantile(v, 0.975))]}
            for k, v in acc.items()}


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else WORK / 'outputs/msc/seed0_fold0'
    gate0 = json.loads((WORK / 'outputs/msc/msc_gate0.json').read_text())
    arms = {}
    dfs = {}
    for arm in ('ctrl', 'msc', 'rnd'):
        d = root / arm
        m = json.loads((d / 'msc_metrics.json').read_text())
        df = pd.read_parquet(d / 'oof_predictions.parquet').sort_values('id')
        arms[arm] = m
        dfs[arm] = df.reset_index(drop=True)
    ids = [set(dfs[a]['id']) for a in arms]
    if not (ids[0] == ids[1] == ids[2]):
        raise RuntimeError('arm OOF ids differ')
    for a in arms:
        dfs[a] = dfs[a].sort_values('id').reset_index(drop=True)

    res = {'candidate': 'RMSC', 'task_id': 'RESEARCH_0006',
           'level': 'seed0_fold0_pilot', 'n': len(dfs['ctrl']),
           'gate0_pass': gate0['gate0_pass'],
           'lambda_msc': gate0['lambda_msc'],
           'lambda_rnd': gate0['lambda_rnd'],
           'arms': {}, 'deltas': {}, 'paired_bootstrap': {}}
    for a in ('ctrl', 'msc', 'rnd'):
        res['arms'][a] = {
            'raw': arms[a]['raw'], 'vrr': arms[a]['vrr'],
            'sup_loss_first': arms[a]['sup_loss_first'],
            'sup_loss_last': arms[a]['sup_loss_last'],
            'aux_loss_first': arms[a]['aux_loss_first'],
            'aux_loss_last': arms[a]['aux_loss_last'],
            'lambda': arms[a]['lambda'],
        }
    ctrl = arms['ctrl']
    for a in ('msc', 'rnd'):
        for view in ('raw', 'vrr'):
            d = {}
            for k in ('macro_mae', 'macro_pearson', 'macro_ccc', 'macro_r2'):
                d['d_' + k.split('_')[1]] = (arms[a][view][k]
                                             - ctrl[view][k])
            d['per_dim_mae_delta'] = {
                dim: arms[a][view]['per_dim'][dim]['mae']
                - ctrl[view]['per_dim'][dim]['mae'] for dim in DIMS}
            d['per_dim_ccc_delta'] = {
                dim: arms[a][view]['per_dim'][dim]['ccc']
                - ctrl[view]['per_dim'][dim]['ccc'] for dim in DIMS}
            d['per_dim_r2'] = {dim: arms[a][view]['per_dim'][dim]['r2']
                               for dim in DIMS}
            res['deltas'][f'{a}_vs_ctrl_{view}'] = d
    res['deltas']['msc_minus_rnd_raw'] = {
        'd_mae': (arms['msc']['raw']['macro_mae']
                  - arms['rnd']['raw']['macro_mae']),
        'd_ccc': (arms['msc']['raw']['macro_ccc']
                  - arms['rnd']['raw']['macro_ccc']),
        'd_r2': (arms['msc']['raw']['macro_r2']
                 - arms['rnd']['raw']['macro_r2']),
    }
    res['paired_bootstrap'] = {
        'msc_vs_ctrl_raw': boot2(dfs['msc'], 'raw', dfs['ctrl'], 'raw'),
        'rnd_vs_ctrl_raw': boot2(dfs['rnd'], 'raw', dfs['ctrl'], 'raw'),
        'msc_vs_rnd_raw': boot2(dfs['msc'], 'raw', dfs['rnd'], 'raw'),
    }

    mraw = arms['msc']['raw']
    craw = arms['ctrl']['raw']
    rraw = arms['rnd']['raw']
    sd_ctrl = float(np.mean([craw['pred_std'][d] / craw['true_std'][d]
                             for d in DIMS]))
    sd_msc = float(np.mean([mraw['pred_std'][d] / mraw['true_std'][d]
                            for d in DIMS]))
    checks = {
        'mae_improve_ge_0.0020': bool(
            mraw['macro_mae'] - craw['macro_mae'] <= -0.0020),
        'ccc_improve_ge_0.0050': bool(
            mraw['macro_ccc'] - craw['macro_ccc'] >= 0.0050),
        'no_dim_r2_below_-0.10': bool(
            min(mraw['per_dim'][d]['r2'] for d in DIMS) >= -0.10),
        'sd_ratio_not_drop_0.03': bool(sd_msc >= sd_ctrl - 0.03),
        'specific_vs_random': bool(
            (mraw['macro_mae'] - rraw['macro_mae'] <= -0.0010)
            or (mraw['macro_ccc'] - rraw['macro_ccc'] >= 0.0030)),
    }
    res['sd_ratio'] = {'ctrl': sd_ctrl, 'msc': sd_msc,
                       'rnd': float(np.mean(
                           [rraw['pred_std'][d] / rraw['true_std'][d]
                            for d in DIMS]))}
    res['gate1_checks'] = checks
    res['pilot_pass'] = all(checks.values())
    res['decision'] = 'GO_CANDIDATE' if res['pilot_pass'] else 'NO-GO'
    res['stop_rule'] = ('pilot PASS -> eligible for seeds 1/2 and five-fold; '
                        'pilot FAIL -> stop, no seeds 1/2, no lambda/lr/mask scan')
    (root / 'msc_summary.json').write_text(json.dumps(res, indent=2) + '\n')
    print(json.dumps(res, indent=2), flush=True)
    print('SUMMARY', root / 'msc_summary.json', flush=True)


if __name__ == '__main__':
    main()
