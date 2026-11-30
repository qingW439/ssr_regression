#!/usr/bin/env python3
"""Final audit: LUT direction fix, 15-fold status matrix, HDT-D vs HDT-M, GGL re-check."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

A = Path(os.environ.get('SSR_ASSETS', '/root/autodl-tmp/rankup_project'))
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src/hdtm'))
from hist_loss import _lut, bin_centers, gaussian_target  # noqa: E402

DIMS = ('V', 'A', 'D')
OUT = A / 'm1_report'


def ccc(y, p):
    my, mp = y.mean(), p.mean()
    return float(2 * ((y - my) * (p - mp)).mean() / (y.var() + p.var() + (my - mp) ** 2 + 1e-12))


def lut_forward(values):
    """g (label) -> d (expected value of gaussian target): np.interp(values, g, d)."""
    d, g = _lut(20, 'cpu', torch.float32)
    return np.interp(values, g.numpy(), d.numpy())


def target_q(mode, y, k=20):
    """Actual training target distribution q[k] for each construction."""
    y = np.clip(np.asarray(y, dtype=np.float64), 0, 1)
    centers = (np.arange(k) + 0.5) / k
    if mode == 'hard':
        idx = np.clip(np.floor(y * k).astype(int), 0, k - 1)
        q = np.zeros((len(y), k))
        q[np.arange(len(y)), idx] = 1.0
        return q, centers
    if mode == 'linear':
        pos = y * k - 0.5
        lo = np.clip(np.floor(pos).astype(int), 0, k - 1)
        hi = np.clip(lo + 1, 0, k - 1)
        frac = np.clip(pos - np.floor(pos), 0, 1)
        q = np.zeros((len(y), k))
        q[np.arange(len(y)), lo] += 1 - frac
        q[np.arange(len(y)), hi] += frac
        return q, centers
    # gaussian: exactly the training construction (reflected at 0/1, renormalised)
    t = torch.tensor(y, dtype=torch.float32).view(-1, 1)
    q = gaussian_target(t, k)[:, 0, :].numpy().astype(np.float64)
    return q, centers


def theo_recon(mode, y, k=20):
    """|y - E_q[bin centre]| for the *actual* target distribution (1..5 scale)."""
    q, centers = target_q(mode, y, k)
    e = q @ centers
    return np.abs(np.clip(y, 0, 1) - e) * 4


def teacher_table():
    rows = []
    for s, f in [(0, 1), (1, 2), (2, 3)]:
        for j in range(4):
            g = np.load(A / f'm1_hdt_gate/teachers/B_s{s}_f{f}_j{j}.npz', allow_pickle=True)
            files = {'GGG': g,
                     'HARD': np.load(A / f'm1_hdt_gate/teachers_targets/hard_s{s}_f{f}_j{j}.npz', allow_pickle=True),
                     'LINEAR': np.load(A / f'm1_hdt_gate/teachers_targets/linear_s{s}_f{f}_j{j}.npz', allow_pickle=True),
                     'GGL': np.load(A / f'm1_hdt_gate/teachers_targets/ggl_s{s}_f{f}_j{j}.npz', allow_pickle=True)}
            ref_ids = list(g['hold_ids'])
            for mode, z in files.items():
                assert list(z['hold_ids']) == ref_ids, f'id mismatch {mode} {s}{f}j{j}'
                assert np.isfinite(z['hold_y']).all() and np.isfinite(z['hold_pred']).all()
                y, p = z['hold_y'], z['hold_pred']
                # hold_pred is already the expectation decoder output (0..1); no LUT step
                for i, d in enumerate(DIMS):
                    th = {'GGG': 'gauss', 'GGL': 'ggl', 'HARD': 'hard', 'LINEAR': 'linear'}[mode]
                    eff = ('linear' if (th == 'linear' or (th == 'ggl' and i == 2)) else ('gauss' if th in ('gauss', 'ggl') else 'hard'))
                    re = theo_recon(eff, y[:, i])
                    rows.append({'seed': s, 'fold': f, 'j': j, 'mode': mode, 'dim': d,
                                 'mae': float(np.abs(p[:, i] - y[:, i]).mean() * 4),
                                 'ccc': ccc(y[:, i], p[:, i]),
                                 'theo': float(re.mean()),
                                 'sd': float(p[:, i].std() / y[:, i].std()),
                                 'bias': float((p[:, i] - y[:, i]).mean() * 4)})
    return pd.DataFrame(rows)


def formal_status():
    """Extend validity to all 15 formal units for the models used in the paper."""
    out = []
    for name, pat in (('HDTM', 'm1_hdt_runs/hdtm_s{s}_f{f}'), ('PCE', 'm1_hdt_runs/pce_s{s}_f{f}'),
                      ('HS', 'm1_hist_runs/hs_s{s}_f{f}'), ('HU', 'm1_hist_runs/hu_s{s}_f{f}'),
                      ('THS', 'm1_hdt_runs/ths_s{s}_f{f}')):
        for s in range(3):
            for f in range(5):
                d = A / pat.format(s=s, f=f)
                oof, rj = d / 'oof_predictions.parquet', d / 'result.json'
                if not oof.is_file():
                    out.append({'model': name, 'unit': f's{s}f{f}', 'status': 'UNVERIFIED'})
                    continue
                df = pd.read_parquet(oof)
                rep = json.loads(rj.read_text())
                man = json.loads((A / ('Semi-Supervised-Regression-avrrc/outputs/p0' if s == 0
                                       else f'Semi-Supervised-Regression-avrrc/outputs/p0_s{s}') / 'fold_manifest.json').read_text())
                ids_ok = set(df['id'].astype(str)) == set(man['fold_ids'][str(f)])
                uniq = df['id'].is_unique
                y_ok = all(np.isfinite(df[f'y_{d}']).all() for d in DIMS)
                rec = float(np.mean([np.abs(df[f'raw_{d}'] - df[f'y_{d}']).mean() * 4 for d in DIMS]))
                met_ok = abs(rec - rep['metrics']['mae']) < 2e-6
                st = 'OOF_METRIC_CONSISTENT' if (ids_ok and uniq and y_ok and met_ok) else 'CHECK'
                out.append({'model': name, 'unit': f's{s}f{f}', 'status': st})
    return pd.DataFrame(out)


def hdtd_vs_hdtm():
    rows = []
    for s, f in [(0, 1), (1, 2), (2, 3)]:
        for mode, pat in (('HDTM', 'm1_hdt_runs/hdtm_s{s}_f{f}'), ('HDTD', 'm1_hdt_runs/hdtd_s{s}_f{f}')):
            d = A / pat.format(s=s, f=f)
            if not (d / 'oof_predictions.parquet').is_file():
                continue
            df = pd.read_parquet(d / 'oof_predictions.parquet')
            rows.append({'mode': mode, 'seed': s, 'fold': f,
                         **{f'{k}': float(np.mean([np.abs(df[f'raw_{x}'] - df[f'y_{x}']).mean() * 4 for x in DIMS])) for k in ['mae']},
                         'ccc': float(np.mean([ccc(df[f'y_{x}'].to_numpy(), df[f'raw_{x}'].to_numpy()) for x in DIMS])),
                         'sd': float(np.mean([df[f'raw_{x}'].std() / df[f'y_{x}'].std() for x in DIMS]))})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    t = teacher_table()
    t.to_csv(OUT / 'TEACHER_FINAL.csv', index=False)
    print('== teacher modes (unified expectation decoding)')
    print(t.groupby(['mode', 'dim'])[['mae', 'ccc', 'theo', 'sd', 'bias']].mean().round(5).to_string())
    print('\nmacro'); print(t.groupby('mode')[['mae', 'ccc']].mean().round(5).to_string())
    for dname in DIMS:
        sub = t[t.dim == dname].groupby(['mode', 'seed', 'fold'])['mae'].mean().unstack(0)
        print(f'{dname} GGL-GGG', (sub['GGL'] - sub['GGG']).round(5).tolist())
    f = formal_status()
    f.to_csv(OUT / 'FORMAL_STATUS.csv', index=False)
    print('\n== formal status counts'); print(f.status.value_counts().to_string())
    h = hdtd_vs_hdtm()
    print('\n== HDT-D vs HDT-M'); print(h.groupby('mode')[['mae', 'ccc', 'sd']].mean().round(5).to_string())
    if len(h):
        p = h.pivot_table(index=['seed', 'fold'], columns='mode', values='mae')
        if {'HDTM', 'HDTD'} <= set(p.columns):
            print('HDTD-HDTM per unit', (p['HDTD'] - p['HDTM']).round(5).tolist(),
                  'mean', round(float((p['HDTD'] - p['HDTM']).mean()), 5))
    json.dump({'teacher_macro': t.groupby('mode')[['mae', 'ccc']].mean().round(8).to_dict(),
               'formal_status': f.status.value_counts().to_dict()},
              open(OUT / 'FINAL_AUDIT.json', 'w'), indent=2, default=float)

