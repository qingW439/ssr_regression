#!/usr/bin/env python3
"""Stage 0/1: result validity audit + unified expectation decoding for target construction."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

A = Path(os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project'))
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src/hdtm'))
from hist_loss import _lut  # noqa: E402

DIMS = ('V', 'A', 'D')
OUT = A / 'm1_report'

# ---------- 1. unified expectation recovery for the gaussian teachers (LUT inversion)
def lut_inverse(values, n=401):
    d, g = _lut(20, 'cpu', __import__('torch').float32, n)
    d = d.numpy()
    g = g.numpy()
    # d is monotone increasing in g (target expectation); invert by interpolation
    return np.interp(values, d, g)


def teacher_metrics():
    rows = []
    for s, f in [(0, 1), (1, 2), (2, 3)]:
        for j in range(4):
            g = np.load(A / f'm1_hdt_gate/teachers/B_s{s}_f{f}_j{j}.npz', allow_pickle=True)
            y = g['hold_y']
            for mode, path in (('gauss_corr', g),
                               ('hard', np.load(A / f'm1_hdt_gate/teachers_targets/hard_s{s}_f{f}_j{j}.npz', allow_pickle=True)),
                               ('linear', np.load(A / f'm1_hdt_gate/teachers_targets/linear_s{s}_f{f}_j{j}.npz', allow_pickle=True))):
                pred = path['hold_pred']
                if mode == 'gauss_corr':
                    pred_exp = lut_inverse(pred)
                    rec = float(np.abs(pred_exp - pred).max() * 4)
                else:
                    pred_exp = pred
                    rec = 0.0
                for i, dname in enumerate(DIMS):
                    rows.append({'seed': s, 'fold': f, 'j': j, 'mode': mode, 'dim': dname,
                                 'mae': float(np.abs(pred_exp[:, i] - y[:, i]).mean() * 4),
                                 'ccc': _ccc(y[:, i], pred_exp[:, i]),
                                 'sd': float(pred_exp[:, i].std() / y[:, i].std()),
                                 'bias': float((pred_exp[:, i] - y[:, i]).mean() * 4),
                                 'inv_max': rec})
    return pd.DataFrame(rows)


def _ccc(y, p):
    my, mp = y.mean(), p.mean()
    return float(2 * ((y - my) * (p - mp)).mean() / (y.var() + p.var() + (my - mp) ** 2 + 1e-12))


# ---------- 2. audit of student/teacher run artifacts
def audit():
    checks = []
    paths = {'HS': 'm1_hist_runs/hs_s{s}_f{f}', 'HU': 'm1_hist_runs/hu_s{s}_f{f}',
             'THS': 'm1_hdt_runs/ths_s{s}_f{f}', 'HDTM': 'm1_hdt_runs/hdtm_s{s}_f{f}',
             'PCE': 'm1_hdt_runs/pce_s{s}_f{f}', 'PVADFIX': 'm1_hdt_runs/pvadfix_s{s}_f{f}',
             'PMIXSTEP': 'm1_hdt_runs/pmixstep_s{s}_f{f}'}
    for name, pat in paths.items():
        for s, f in [(0, 1), (1, 2), (2, 3)]:
            d = A / pat.format(s=s, f=f)
            oof, rj = d / 'oof_predictions.parquet', d / 'result.json'
            if not oof.is_file():
                checks.append({'model': name, 'unit': f's{s}f{f}', 'status': 'UNVERIFIED'})
                continue
            df = pd.read_parquet(oof)
            rep = json.loads(rj.read_text())
            man = json.loads((A / ('Semi-Supervised-Regression-avrrc/outputs/p0' if s == 0
                                   else f'Semi-Supervised-Regression-avrrc/outputs/p0_s{s}') / 'fold_manifest.json').read_text())
            ids_ok = set(df['id'].astype(str)) == set(man['fold_ids'][str(f)])
            re_mae = float(np.mean([np.abs(df[f'raw_{d}'] - df[f'y_{d}']).mean() * 4 for d in DIMS]))
            rep_ok = abs(re_mae - rep['metrics']['mae']) < 2e-6
            checks.append({'model': name, 'unit': f's{s}f{f}', 'ids_ok': bool(ids_ok), 'metrics_ok': bool(rep_ok),
                           'status': 'VALID' if ids_ok and rep_ok else 'CHECK'})
    return checks


if __name__ == '__main__':
    t = teacher_metrics()
    t.to_csv(OUT / 'TARGET_EXP_UNIFIED.csv', index=False)
    print(t.groupby(['mode', 'dim'])[['mae', 'ccc', 'sd', 'bias', 'inv_max']].mean().round(5).to_string())
    print('\nmacro')
    print(t.groupby('mode')[['mae', 'ccc']].mean().round(5).to_string())
    for dname in DIMS:
        sub = t[t.dim == dname].groupby(['mode', 'seed', 'fold'])['mae'].mean().unstack(0)
        print(f'\n{dname} per unit')
        print(sub.round(5).to_string())
        print(f'{dname}: linear-gauss', (sub['linear'] - sub['gauss_corr']).round(5).tolist())
    a = audit()
    (OUT / 'AUDIT_STAGE0.json').write_text(json.dumps(a, indent=2) + '\n')
    bad = [x for x in a if x.get('status') != 'VALID']
    print('\naudit: total', len(a), 'non-valid', len(bad))
    for x in bad[:8]:
        print(x)
