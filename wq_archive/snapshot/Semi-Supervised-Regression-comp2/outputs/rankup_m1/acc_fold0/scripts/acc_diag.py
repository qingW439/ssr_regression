import json
from pathlib import Path
import numpy as np
import pandas as pd

R = Path('work/m1_failure/acc')
DIMS = ['V', 'A', 'D']

dfs = []
for f in range(5):
    d = pd.read_parquet(R / f'b2_sup_fold{f}.parquet')
    d['id'] = d['id'].astype(str); d['fold'] = f
    dfs.append(d)
pred = pd.concat(dfs, ignore_index=True)
dens = pd.read_csv(R / 'density.csv'); dens['id'] = dens['id'].astype(str)
pred = pred.merge(dens[['id', 'density', 'dens_z']], on='id', validate='one_to_one')
train = pred[pred.fold != 0].reset_index(drop=True)
hold = pred[pred.fold == 0].reset_index(drop=True)


def fit(tr, cols, d):
    y = tr[f'y_{d}'].values; p = tr[f'p_{d}'].values; z = tr['dens_z'].values
    X = np.column_stack([np.ones(len(p)), p, z, p * z])
    keep = [0, 1] + ([2, 3] if cols == 'full' else ([2] if cols == 'pz' else []))
    beta, *_ = np.linalg.lstsq(X[:, keep], y, rcond=None)
    return beta, keep


def apply(ho, beta, keep, d):
    p = ho[f'p_{d}'].values; z = ho['dens_z'].values
    X = np.column_stack([np.ones(len(p)), p, z, p * z])[:, keep]
    return np.clip(X @ beta, 0, 1)


def mae(y, p): return float(np.abs(p - y).mean() * 4)


out = {'variants': {}, 'per_dim': {}, 'density_bins': {}}
for name, cols in [('p_only', 'p'), ('p_plus_z', 'pz'), ('full', 'full')]:
    maes, per = [], {}
    for d in DIMS:
        beta, keep = fit(train, cols, d)
        ph = apply(hold, beta, keep, d)
        m = mae(hold[f'y_{d}'].values, ph)
        per[d] = m; maes.append(m)
    out['variants'][name] = {'macro_mae': float(np.mean(maes)), 'per_dim_mae': per}

for d in DIMS:
    ctrl = hold[f'p_{d}'].values; y = hold[f'y_{d}'].values
    beta, keep = fit(train, 'full', d); cand = apply(hold, beta, keep, d)
    out['per_dim'][d] = {
        'control_mae': mae(y, ctrl), 'candidate_mae': mae(y, cand),
        'delta_mae': mae(y, cand) - mae(y, ctrl),
        'density_error_corr_ctrl': float(np.corrcoef(np.abs(ctrl - y), hold['density'])[0, 1]),
        'density_error_corr_cand': float(np.corrcoef(np.abs(cand - y), hold['density'])[0, 1]),
    }
    # density quintiles: control MAE and candidate MAE
    q = pd.qcut(hold['density'], 5, labels=False, duplicates='drop')
    bins = []
    for b in sorted(pd.unique(q)):
        m = q == b
        bins.append({'bin': int(b), 'n': int(m.sum()),
                     'density_mean': float(hold.loc[m, 'density'].mean()),
                     'ctrl_mae': mae(y[m], ctrl[m]), 'cand_mae': mae(y[m], cand[m])})
    out['density_bins'][d] = bins

# paired per-dim bootstrap for deltas
rng = np.random.default_rng(20261111)
for d in DIMS:
    y = hold[[f'y_{k}' for k in DIMS]].values
    ctrl = hold[[f'p_{k}' for k in DIMS]].values
    beta, keep = fit(train, 'full', d); cand = apply(hold, beta, keep, d)
    ea = np.abs(cand - hold[f'y_{d}'].values) * 4
    eb = np.abs(ctrl[:, DIMS.index(d)] - hold[f'y_{d}'].values) * 4
    diff = ea - eb
    idx = rng.integers(0, len(diff), size=(10000, len(diff)))
    bs = diff[idx].mean(1)
    out['per_dim'][d]['ci95'] = [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
    out['per_dim'][d]['p_boot'] = float(2 * min((bs >= 0).mean(), (bs <= 0).mean()))

Path('work/m1_failure/ACC_diagnostics.json').write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
