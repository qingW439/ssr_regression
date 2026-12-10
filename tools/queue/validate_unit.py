#!/usr/bin/env python3
"""Validate one clean matched unit before reuse or queue completion."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path('/root/autodl-tmp/rankup_project')
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / 'src'), str(REPO / 'src/hdtm')]
from budget_protocol import BudgetProtocol  # noqa: E402


def unit_dir(model, budget, seed, fold):
    if model == 'hpl':
        return ROOT / f'm1_clean_final/formal/lb{budget}/init-uvr_clean/target-gauss/students/hpl_s{seed}_f{fold}'
    return ROOT / f'matched/formal/lb{budget}/{model}/{model}_b{budget}_s{seed}_f{fold}'


def metrics(y, p):
    out = {}
    for i, dim in enumerate('VAD'):
        a, b = y[:, i], p[:, i]
        c = np.cov(a, b, bias=True)[0, 1]
        den = np.var(a) + np.var(b) + (np.mean(a) - np.mean(b)) ** 2
        out[dim] = {
            'mae': float(np.mean(np.abs(a - b)) * 4),
            'ccc': float(2 * c / den) if den > 0 else 0.0,
            'pearson': float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0,
            'srcc': float(pd.Series(a).rank().corr(pd.Series(b).rank())),
            'r2': float(1 - np.sum((a - b) ** 2) / np.sum((a - np.mean(a)) ** 2)),
        }
    return {k: float(np.mean([out[d][k] for d in 'VAD'])) for k in out['V']}


def validate(model, budget, seed, fold, check_weights=True):
    d = unit_dir(model, budget, seed, fold)
    rep = json.loads((d / 'result.json').read_text())
    conf = rep.get('config', rep)
    for k, v in [('budget', budget), ('seed', seed), ('fold', fold), ('steps', 3200), ('readout_steps', 96), ('lr', 1e-5)]:
        actual = conf.get(k)
        if actual != v:
            raise ValueError(f'{k}={actual!r}; expected {v!r}')
    expected_batch = 8 if model == 'rcus_uvr' else 16
    if conf.get('batch_size') != expected_batch:
        raise ValueError('batch_size mismatch')
    if model == 'supervised_mlp':
        if conf.get('arm') != 'off' or conf.get('targets') != '/dev/null':
            raise ValueError('supervised control is not arm=off')
    elif model != 'hpl' and conf.get('encoder') != str(ROOT / 'pretrained/roberta-base-uvr-clean'):
        raise ValueError('encoder path mismatch')
    if model == 'hpl' and rep.get('init_weight_sha256') != 'a4c4cca789ed8f960e610aa7b75c98cc7517fd335e1dac56945ecc7aae80306c':
        raise ValueError('HPL init hash mismatch')
    if not (d / 'readout.pth').is_file():
        raise ValueError('missing final weight')
    if check_weights:
        ckpt = torch.load(d / 'readout.pth', map_location='cpu', weights_only=True)
        if not isinstance(ckpt, dict) or not isinstance(ckpt.get('model'), dict) or not ckpt['model']:
            raise ValueError('invalid final weight contents')
        del ckpt
    df = pd.read_parquet(d / 'oof_predictions.parquet')
    need = ['id'] + [f'{x}_{dim}' for dim in 'VAD' for x in ('y', 'raw', 'base')]
    if not all(k in df for k in need):
        raise ValueError('OOF columns missing')
    proto = BudgetProtocol(budget, seed, fold)
    _, hold = proto.student_unit()
    if len(df) != len(hold) or df.id.astype(str).duplicated().any() or set(df.id.astype(str)) != set(hold.id.astype(str)):
        raise ValueError('holdout identity mismatch')
    gold = hold.assign(id=hold.id.astype(str)).set_index('id').loc[df.id.astype(str), ['V_norm', 'A_norm', 'D_norm']].to_numpy(float)
    y = df[[f'y_{d}' for d in 'VAD']].to_numpy(float)
    p = df[[f'raw_{d}' for d in 'VAD']].to_numpy(float)
    base = df[[f'base_{d}' for d in 'VAD']].to_numpy(float)
    if not np.isfinite(y).all() or not np.isfinite(p).all() or not np.isfinite(base).all():
        raise ValueError('nonfinite OOF')
    if np.max(np.abs(y - gold)) > 1e-5:
        raise ValueError('OOF label mismatch')
    reported = rep['metrics'].get('macro', rep['metrics'])
    calculated = metrics(y, p)
    for k, v in calculated.items():
        if not math.isclose(v, reported[k], abs_tol=1e-4):
            raise ValueError(f'{k} mismatch: {v} vs {reported[k]}')
    return str(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=['supervised_mlp', 'mean_teacher', 'rankup_rda_uvr', 'rcus_uvr', 'hpl'])
    ap.add_argument('budget', type=int, choices=[250, 500, 1000])
    ap.add_argument('seed', type=int, choices=[0, 1, 2])
    ap.add_argument('fold', type=int, choices=range(5))
    ap.add_argument('--skip-weight-load', action='store_true')
    a = ap.parse_args()
    try:
        print('PASS', validate(a.model, a.budget, a.seed, a.fold, not a.skip_weight_load))
    except Exception as e:
        print('FAIL', type(e).__name__, str(e), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
