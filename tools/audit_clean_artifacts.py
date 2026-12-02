#!/usr/bin/env python3
"""Independent audit of a clean-protocol arm artifact before reuse.

This does not trust CLEAN_META for validity.  It checks raw result.json, OOF,
checkpoints, frozen config, split identity, and recomputes metrics.
CLEAN_META is checked only as a secondary binding record.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol

DIMS = ('V', 'A', 'D')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def ccc(y, p):
    my, mp = y.mean(), p.mean()
    return float(2 * ((y - my) * (p - mp)).mean()
                 / (y.var() + p.var() + (my - mp) ** 2 + 1e-12))


def finite_state(ck):
    st = ck.get('model')
    if not isinstance(st, dict) or not st:
        return False, 'missing/non-dict model state'
    for k, v in st.items():
        if not isinstance(v, torch.Tensor) or not torch.isfinite(v).all().item():
            return False, f'nonfinite/non-tensor {k}'
    return True, ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budget', type=int, default=500)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--arm', choices=('hs', 'hdtm', 'pce'), required=True)
    ap.add_argument('--out', type=Path, default=None)
    a = ap.parse_args()
    P = BudgetProtocol(a.budget, a.seed, a.fold)
    d = P.student_dir(a.arm)
    issues, checks = [], {}
    rj, oofp = d / 'result.json', d / 'oof_predictions.parquet'
    checks['result_exists'] = rj.is_file()
    checks['oof_exists'] = oofp.is_file()
    checks['base_exists'] = (d / 'base.pth').is_file()
    checks['readout_exists'] = (d / 'readout.pth').is_file()
    rep = json.loads(rj.read_text()) if rj.is_file() else {}
    cfg = rep.get('config', {})
    checks['arm'] = rep.get('arm') == ('hs' if a.arm == 'hs' else 'hdtm')
    checks['seed_fold'] = int(rep.get('seed', -1)) == a.seed and int(rep.get('fold', -1)) == a.fold
    checks['budget'] = int(cfg.get('budget', -1)) == a.budget
    checks['student_config'] = (cfg.get('steps') == 3200 and cfg.get('batch_size') == 16
                                and cfg.get('lr') == 1e-5 and cfg.get('weight_decay') == 5e-4
                                and cfg.get('layer_decay') == 0.75)
    checks['readout_config'] = (cfg.get('readout_steps') == 96 and cfg.get('readout_lr') == 5e-6
                                and cfg.get('readout_wd') == 0.01)
    checks['lambda_u'] = (cfg.get('lambda_u') == 0.25) if a.arm == 'hs' else (cfg.get('lam') == 0.25)
    if a.arm in ('hdtm', 'pce'):
        checks['fused_path'] = Path(str(cfg.get('fused', ''))) == P.fused_path()
    if a.arm == 'pce':
        checks['encoder_init_path'] = Path(str(cfg.get('encoder_init', ''))) == P.pretrain_path('pce')
    for name in ('base.pth', 'readout.pth'):
        p = d / name
        if p.is_file():
            try:
                ck = torch.load(p, map_location='cpu', weights_only=False)
                checks[f'{name}_identity'] = (ck.get('arm') == ('hs' if a.arm == 'hs' else 'hdtm')
                                              and int(ck.get('seed', -1)) == a.seed
                                              and int(ck.get('fold', -1)) == a.fold)
                ok, why = finite_state(ck)
                checks[f'{name}_finite'] = ok
                if not ok:
                    issues.append(f'{name}: {why}')
            except Exception as exc:
                checks[f'{name}_identity'] = False
                issues.append(f'{name} read error: {exc}')
    # OOF identity and metrics
    if oofp.is_file():
        df = pd.read_parquet(oofp)
        hold = set(P.outer_hold_ids())
        checks['oof_ids'] = len(df) == len(hold) and set(df['id'].astype(str)) == hold and df['id'].is_unique
        cols = [f'y_{x}' for x in DIMS] + [f'raw_{x}' for x in DIMS]
        checks['oof_columns'] = all(c in df for c in cols)
        if checks['oof_columns']:
            Y = df[[f'y_{x}' for x in DIMS]].to_numpy(float)
            Pm = df[[f'raw_{x}' for x in DIMS]].to_numpy(float)
            mae = float(np.mean([np.abs(Pm[:, i] - Y[:, i]).mean() * 4 for i in range(3)]))
            c = float(np.mean([ccc(Y[:, i], Pm[:, i]) for i in range(3)]))
            checks['mae_consistent'] = abs(mae - float(rep.get('metrics', {}).get('mae', -9))) < 1e-5
            checks['ccc_consistent'] = abs(c - float(rep.get('metrics', {}).get('ccc', -9))) < 1e-4
            checks['metrics'] = {'mae': mae, 'ccc': c}
    # Init provenance from code path and clean UVR manifest
    uvr = Path('/root/autodl-tmp/rankup_project/pretrained/roberta-base-uvr-clean')
    checks['clean_uvr_exists'] = (uvr / 'model.safetensors').is_file()
    checks['init_weight_sha256'] = sha(uvr / 'model.safetensors') if checks['clean_uvr_exists'] else None
    # Secondary CLEAN_META binding
    mp = P.unit / f'CLEAN_META_s{P.seed}_f{P.fold}.json'
    checks['clean_meta_exists'] = mp.is_file()
    if mp.is_file():
        meta = json.loads(mp.read_text())
        checks['clean_meta_unit'] = meta.get('unit') == f'lb{P.budget}_s{P.seed}_f{P.fold}_{P.init_kind}'
        checks['clean_meta_split_sha'] = meta.get('split_sha256') == P.validate()['split_sha256']
        checks['clean_meta_init_sha'] = meta.get('init_weight_sha256') == checks['init_weight_sha256']
    # File hashes (binding record; audit does not trust them for validity)
    files = {str(p.relative_to(d)): {'sha256': sha(p), 'bytes': p.stat().st_size}
             for p in [rj, oofp, d / 'base.pth', d / 'readout.pth'] if p.is_file()}
    checks['artifact_sha256'] = files
    for k, v in checks.items():
        if isinstance(v, bool) and not v:
            issues.append(f'failed check: {k}')
    result = {'unit': f'lb{P.budget}_s{P.seed}_f{P.fold}_{P.init_kind}', 'arm': a.arm,
              'PASS': not issues, 'issues': issues, 'checks': checks}
    out = a.out or (P.unit / f'AUDIT_{a.arm}_s{P.seed}_f{P.fold}.json')
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'PASS': result['PASS'], 'issues': issues,
                      'metrics': checks.get('metrics'),
                      'artifact_sha256': files}, indent=2))
    return 0 if not issues else 1


if __name__ == '__main__':
    raise SystemExit(main())
