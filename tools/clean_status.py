#!/usr/bin/env python3
"""Clean-protocol status checks for the V1 core arms (H-S/HDT-M/P-CE)."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol

DIMS = ('V', 'A', 'D')


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def ccc(y, p):
    my, mp = y.mean(), p.mean()
    return float(2 * ((y - my) * (p - mp)).mean()
                 / (y.var() + p.var() + (my - mp) ** 2 + 1e-12))


def check_teacher(P, j):
    issues = []
    p = P.teacher_path(j)
    if not p.is_file():
        return [f'missing {p}']
    try:
        z = np.load(p, allow_pickle=True)
        need = {'hold_ids', 'hold_y', 'hold_pred', 'u_ids', 'u_pred', 'u_probs', 'train_ids'}
        miss = need - set(z.files)
        if miss:
            return [f'missing keys {sorted(miss)}']
        tr, ho, _ = P.teacher_unit(j)
        u_ids = P.load_u_ids()
        if list(z['train_ids']) != list(tr['id']):
            issues.append('train_ids mismatch')
        if list(z['hold_ids']) != list(ho['id']):
            issues.append('hold_ids mismatch')
        if list(z['u_ids']) != u_ids:
            issues.append('u_ids mismatch')
        y, hp, up, pr = z['hold_y'], z['hold_pred'], z['u_pred'], z['u_probs']
        if y.shape != (len(ho), 3) or hp.shape != (len(ho), 3):
            issues.append(f'hold shapes {y.shape} {hp.shape}')
        if up.shape != (len(u_ids), 3) or pr.shape != (len(u_ids), 3, 20):
            issues.append(f'u shapes {up.shape} {pr.shape}')
        for name, arr in (('hold_y', y), ('hold_pred', hp), ('u_pred', up), ('u_probs', pr)):
            if not np.isfinite(arr).all():
                issues.append(f'nonfinite {name}')
        if pr.shape == (len(u_ids), 3, 20) and (
                (pr < 0).any() or not np.allclose(pr.sum(-1), 1, atol=1e-3)):
            issues.append('u_probs not normalized')
    except Exception as exc:
        issues.append(f'read error: {exc}')
    return issues


def check_fused(P):
    issues = []
    for j in range(4):
        issues += [f'teacher{j}: {x}' for x in check_teacher(P, j)]
    p = P.fused_path()
    if not p.is_file():
        return issues + [f'missing {p}']
    if issues:
        return issues + ['teachers invalid']
    try:
        z = np.load(p, allow_pickle=True)
        u_ids = P.load_u_ids()
        need = {'u_ids', 'u_probs', 'u_value', 'u_value_mean'}
        if need - set(z.files):
            return [f'missing keys {sorted(need - set(z.files))}']
        if list(z['u_ids']) != u_ids:
            issues.append('u_ids mismatch')
        pr, val, mean = z['u_probs'], z['u_value'], z['u_value_mean']
        if pr.shape != (len(u_ids), 3, 20) or val.shape != (len(u_ids), 3) \
                or mean.shape != (len(u_ids), 3):
            issues.append(f'shapes {pr.shape} {val.shape} {mean.shape}')
        if not all(np.isfinite(x).all() for x in (pr, val, mean)):
            issues.append('nonfinite')
        teacher_probs = np.mean([np.load(P.teacher_path(j), allow_pickle=True)['u_probs']
                                 for j in range(4)], axis=0)
        teacher_vals = np.mean([np.load(P.teacher_path(j), allow_pickle=True)['u_pred']
                                for j in range(4)], axis=0)
        if pr.shape == teacher_probs.shape and not np.allclose(pr, teacher_probs, atol=1e-5):
            issues.append('fused probs != teacher mean')
        if mean.shape == teacher_vals.shape and not np.allclose(mean, teacher_vals, atol=1e-6):
            issues.append('u_value_mean != teacher pred mean')
        if pr.shape == (len(u_ids), 3, 20) and not np.allclose(pr.sum(-1), 1, atol=1e-3):
            issues.append('probs not normalized')
    except Exception as exc:
        issues.append(f'read error: {exc}')
    return issues


def check_pce(P):
    issues = []
    p = P.pretrain_path('pce')
    if not p.is_file():
        return [f'missing {p}']
    try:
        import torch
        ck = torch.load(p, map_location='cpu', weights_only=False)
        if ck.get('mode') != 'pce':
            issues.append('mode != pce')
        if int(ck.get('budget', -1)) != P.budget:
            issues.append('budget mismatch')
        if int(ck.get('seed', -1)) != P.seed or int(ck.get('fold', -1)) != P.fold:
            issues.append('seed/fold mismatch')
        if int(ck.get('total_steps', -1)) != P.pce_steps():
            issues.append(f'steps {ck.get("total_steps")} != {P.pce_steps()}')
        if ck.get('sha_fused') != sha_file(P.fused_path()):
            issues.append('sha_fused mismatch')
        if ck.get('sha_uids') != sha_file(P.u_ids_path):
            issues.append('sha_uids mismatch')
        if not ck.get('finite_encoder', False):
            issues.append('finite_encoder false')
        enc = ck.get('encoder')
        if not isinstance(enc, dict) or not enc or not all(
                isinstance(v, torch.Tensor) and torch.isfinite(v).all().item() for v in enc.values()):
            issues.append('encoder invalid')
        cfg = ck.get('config', {})
        if cfg.get('batch_size') != 16 or cfg.get('lr') != 1e-5 or cfg.get('weight_decay') != 5e-4 \
                or cfg.get('layer_decay') != 0.75:
            issues.append('pretrain config mismatch')
    except Exception as exc:
        issues.append(f'read error: {exc}')
    return issues


def check_run(P, arm):
    issues = []
    d = P.student_dir(arm)
    rj, oof = d / 'result.json', d / 'oof_predictions.parquet'
    if not rj.is_file() or not oof.is_file():
        return [f'missing result/oof in {d}']
    try:
        rep = json.loads(rj.read_text())
        cfg = rep.get('config', {})
        if int(rep.get('seed', -1)) != P.seed or int(rep.get('fold', -1)) != P.fold:
            issues.append('result seed/fold mismatch')
        if int(cfg.get('budget', -1)) != P.budget or int(cfg.get('seed', -1)) != P.seed \
                or int(cfg.get('fold', -1)) != P.fold:
            issues.append('config budget/seed/fold mismatch')
        if cfg.get('steps') != 3200 or cfg.get('batch_size') != 16 or cfg.get('lr') != 1e-5 \
                or cfg.get('weight_decay') != 5e-4 or cfg.get('layer_decay') != 0.75:
            issues.append('student config mismatch')
        if cfg.get('readout_steps') != 96 or cfg.get('readout_lr') != 5e-6 \
                or cfg.get('readout_wd') != 0.01:
            issues.append('readout config mismatch')
        if arm == 'hs' and rep.get('arm') != 'hs':
            issues.append('arm != hs')
        if arm in ('hdtm', 'pce') and rep.get('arm') != 'hdtm':
            issues.append('arm != hdtm')
        if arm in ('hdtm', 'pce'):
            fp = Path(str(cfg.get('fused', '')))
            if fp != P.fused_path():
                issues.append('fused path mismatch')
            if check_fused(P):
                issues.append('fused invalid')
        if arm == 'pce':
            enc = Path(str(cfg.get('encoder_init', '')))
            if enc != P.pretrain_path('pce'):
                issues.append('encoder_init path mismatch')
            issues += [f'pce: {x}' for x in check_pce(P)]
        for f in ('base.pth', 'readout.pth'):
            if not (d / f).is_file():
                issues.append(f'missing {f}')
        if not isinstance(rep.get('metrics'), dict) or 'mae' not in rep['metrics']:
            issues.append('missing metrics')
        df = pd.read_parquet(oof)
        cols = ['id'] + [f'{p}_{x}' for p in ('y', 'raw') for x in DIMS]
        if any(c not in df for c in cols):
            issues.append('oof missing columns')
        else:
            hold = set(P.outer_hold_ids())
            if len(df) != len(hold) or set(df['id']) != hold or not df['id'].is_unique:
                issues.append('oof ids/rows invalid')
            Y = df[[f'y_{x}' for x in DIMS]].to_numpy(float)
            Pm = df[[f'raw_{x}' for x in DIMS]].to_numpy(float)
            if not (np.isfinite(Y).all() and np.isfinite(Pm).all()):
                issues.append('nonfinite oof')
            else:
                mae = float(np.mean([np.abs(Pm[:, i] - Y[:, i]).mean() * 4 for i in range(3)]))
                c = float(np.mean([ccc(Y[:, i], Pm[:, i]) for i in range(3)]))
                if abs(mae - float(rep['metrics']['mae'])) > 1e-5:
                    issues.append('oof MAE mismatch')
                if 'ccc' in rep['metrics'] and abs(c - float(rep['metrics']['ccc'])) > 1e-4:
                    issues.append('oof CCC mismatch')
        meta_p = P.unit / f'CLEAN_META_s{P.seed}_f{P.fold}.json'
        if meta_p.is_file():
            meta = json.loads(meta_p.read_text())
            if meta.get('unit') != f'lb{P.budget}_s{P.seed}_f{P.fold}_{P.init_kind}':
                issues.append('clean meta unit mismatch')
            if meta.get('u_ids_sha256') != P.u_ids_sha256():
                issues.append('clean meta uids mismatch')
    except Exception as exc:
        issues.append(f'read error: {exc}')
    return issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('teacher', 'fused', 'pce', 'run'))
    ap.add_argument('--budget', type=int, default=500, choices=(250, 500, 1000))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--arm', choices=('hs', 'hdtm', 'pce'), default=None)
    ap.add_argument('--j', type=int, default=0)
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()
    P = BudgetProtocol(a.budget, a.seed, a.fold)
    if a.stage == 'teacher':
        issues = check_teacher(P, a.j)
    elif a.stage == 'fused':
        issues = check_fused(P)
    elif a.stage == 'pce':
        issues = check_pce(P)
    else:
        if not a.arm:
            ap.error('--arm required')
        issues = check_run(P, a.arm)
    if issues:
        if not a.quiet:
            print('INVALID ' + '; '.join(issues))
        return 1
    if not a.quiet:
        print('OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
