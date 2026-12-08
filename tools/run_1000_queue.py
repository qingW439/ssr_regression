#!/usr/bin/env python3
"""One-shot 1000-label 12-model serial formal queue.

Order is fixed.  For each model:
  preflight -> chained gate -> (teachers/targets/pretrain as needed) -> 15 students
  -> independent audit -> statistics -> release for the next model.

No per-model user authorization is required; every step still writes a real
preflight/audit/release record and the gate verifies the previous model's PASS
hash.  Only run-management / budget-routing / validation / audit code lives
here; model algorithms and hyper-parameters are untouched.
"""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

A = Path('/root/autodl-tmp/rankup_project')
REPO = Path(__file__).resolve().parents[1]
PY = A / 'envs/rankup/bin/python'
NS = A / 'm1_clean_final'
CLEAN = A / 'data/emobank_protocol_v2_clean'
GATES = NS / 'model_gates'
QUAR = NS / 'quarantine'
STATE = NS / 'reports/queue_1000_state.json'
LEDGER = NS / 'reports/queue_1000_ledger.json'
LOG = NS / 'logs/queue_1000.log'
BUDGET = 1000
SEEDS = (0, 1, 2)
FOLDS = range(5)
RESERVE = 20 * (1 << 30)
DIMS = ('V', 'A', 'D')
METRICS = ('mae', 'ccc', 'pearson', 'srcc', 'r2')

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
sys.path.insert(0, str(REPO / 'tools'))
from budget_protocol import BudgetProtocol  # noqa: E402
from phase2_guard import (point_cache_valid, hist_teacher_valid, fused_valid,  # noqa: E402
                          target_valid, target_path, point_cache_path)
import run_phase2 as P2  # noqa: E402

MODELS = [
    {'key': 'hs', 'name': 'H-S', 'arm': 'hs', 'script': 'src/baselines/train_hist.py',
     'hist': False, 'point': False, 'pretrain': False},
    {'key': 'hdtm', 'name': 'HDT-M', 'arm': 'hdtm', 'script': 'src/hdtm/train_hdt.py',
     'hist': True, 'point': False, 'pretrain': False},
    {'key': 'pce', 'name': 'P-CE', 'arm': 'pce', 'script': 'src/hdtm/train_hdt.py',
     'hist': True, 'point': False, 'pretrain': True},
    {'key': 'hu', 'name': 'H-U', 'arm': 'hu', 'script': 'src/baselines/train_hist.py',
     'hist': True, 'point': True, 'pretrain': False},
    {'key': 'ths', 'name': 'T-HS', 'arm': 'ths', 'script': 'src/baselines/train_m1_clean.py',
     'hist': True, 'point': False, 'pretrain': False},
    {'key': 'hdtd', 'name': 'HDT-D', 'arm': 'hdtd', 'script': 'src/hdtm/train_hdt.py',
     'hist': True, 'point': False, 'pretrain': False},
    {'key': 'rankup3d', 'name': 'RankUp-3D', 'arm': 'rankup3d',
     'script': 'scripts/vad_research/train_rankup3d_oof.py',
     'hist': False, 'point': False, 'pretrain': False},
    {'key': 'aan', 'name': 'AAN', 'arm': 'aan', 'script': 'src/baselines/train_aan.py',
     'hist': False, 'point': False, 'pretrain': False},
    {'key': 'sup6', 'name': 'SUP-6', 'arm': 'sup6', 'script': 'src/baselines/train_shallow.py',
     'hist': False, 'point': False, 'pretrain': False},
    {'key': 'uul6', 'name': 'UUL-6', 'arm': 'uul6', 'script': 'src/baselines/train_shallow.py',
     'hist': False, 'point': True, 'pretrain': False},
    {'key': 'hpl', 'name': 'HPL', 'arm': 'hpl', 'script': 'src/baselines/train_hpl.py',
     'hist': False, 'point': False, 'pretrain': False},
    {'key': 'rcus', 'name': 'RCUS', 'arm': 'rcus', 'script': 'src/baselines/train_rcus.py',
     'hist': False, 'point': False, 'pretrain': False},
]
BY_KEY = {m['key']: m for m in MODELS}
IGNORE_CFG = {'budget', 'seed', 'fold', 'out_dir', 'out', 'targets', 'fused',
              'encoder_init', 'pretrain_path'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def free_bytes():
    st = os.statvfs('/root/autodl-tmp')
    return st.f_bavail * st.f_frsize


def free_gib():
    return round(free_bytes() / (1 << 30), 2)


def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, 'a') as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")
    print(msg, flush=True)


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, default=str) + '\n')
    os.replace(tmp, path)


def load_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default


def state_update(**kw):
    st = load_json(STATE, {}) or {}
    st.update(kw)
    st['updated'] = time.strftime('%F %T')
    st['pid'] = os.getpid()
    atomic_json(STATE, st)


def dir_bytes(path):
    total = 0
    for dp, _dns, fns in os.walk(path):
        for fn in fns:
            try:
                total += os.path.getsize(os.path.join(dp, fn))
            except OSError:
                pass
    return total


def model_bytes_from_500(key):
    d = NS / 'formal/lb500/init-uvr_clean/target-gauss/students'
    total = 0
    for s in SEEDS:
        for f in FOLDS:
            p = d / f'{key}_s{s}_f{f}'
            if p.is_dir():
                total += dir_bytes(p)
    return total


def extras_bytes():
    t = NS / 'formal/lb500/init-uvr_clean/target-gauss'
    hist = dir_bytes(t / 'teachers') + dir_bytes(t / 'fused')
    pretrain = dir_bytes(t / 'pretrain')
    point = dir_bytes(NS / 'point_teachers/lb500')
    return {'hist': hist, 'pretrain': pretrain, 'point': point}


def expected_bytes():
    cache = NS / 'reports/queue_1000_expected.json'
    if cache.is_file():
        return json.loads(cache.read_text())
    exp = {m['key']: model_bytes_from_500(m['key']) for m in MODELS}
    ex = extras_bytes()
    obj = {'students': exp, 'extras': ex}
    atomic_json(cache, obj)
    return obj


def ckpt_files(key):
    return ['p1.pth', 'final.pth'] if key == 'rankup3d' else ['base.pth', 'readout.pth']


def metrics_from_df(df):
    Y = df[[f'y_{d}' for d in DIMS]].to_numpy(float)
    Pm = df[[f'raw_{d}' for d in DIMS]].to_numpy(float)
    per = {}
    for i, d in enumerate(DIMS):
        y, p = Y[:, i], Pm[:, i]
        my, mp = y.mean(), p.mean()
        per[d] = {'mae': float(np.abs(p - y).mean() * 4),
                  'ccc': float(2 * ((y - my) * (p - mp)).mean()
                               / (y.var() + p.var() + (my - mp) ** 2 + 1e-12)),
                  'pearson': float(np.corrcoef(p, y)[0, 1]),
                  'srcc': float(pd.Series(p).rank().corr(pd.Series(y).rank())),
                  'r2': float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())}
    macro = {k: float(np.mean([per[d][k] for d in DIMS])) for k in METRICS}
    return macro, per


def ref_result(key, s, f):
    p = NS / f'formal/lb500/init-uvr_clean/target-gauss/students/{key}_s{s}_f{f}/result.json'
    return load_json(p)


def unit_ready(P, m):
    d = P.student_dir(m['arm'])
    rj, oof = d / 'result.json', d / 'oof_predictions.parquet'
    if not rj.is_file() or not oof.is_file():
        return False
    try:
        rep = json.loads(rj.read_text())
        cfg = rep.get('config', {})
        if int(cfg.get('budget', -1)) != BUDGET or int(rep.get('seed', -1)) != P.seed \
                or int(rep.get('fold', -1)) != P.fold:
            return False
        ref = ref_result(m['key'], P.seed, P.fold)
        if ref and rep.get('arm') != ref.get('arm'):
            return False
        for fn in ckpt_files(m['key']):
            if not (d / fn).is_file() or (d / fn).stat().st_size < 100_000_000:
                return False
        df = pd.read_parquet(oof)
        hold = set(P.outer_hold_ids())
        if len(df) != len(hold) or set(df['id'].astype(str)) != hold or not df['id'].is_unique:
            return False
        if not all(f'y_{d}' in df and f'raw_{d}' in df for d in DIMS):
            return False
        macro, _ = metrics_from_df(df)
        for k in METRICS:
            rv = rep.get('metrics', {}).get(k)
            if rv is not None and abs(macro[k] - float(rv)) > 1e-5:
                return False
        return True
    except Exception:
        return False


def quarantine(P, m, reason):
    d = P.student_dir(m['arm'])
    if not d.exists() or not any(d.iterdir()):
        return None
    QUAR.mkdir(parents=True, exist_ok=True)
    dst = QUAR / f"1000_{m['key']}_{d.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    if dst.exists():
        dst = dst.with_name(dst.name + f'_{os.getpid()}')
    shutil.move(str(d), str(dst))
    log(f'QUARANTINE {d} -> {dst} reason={reason}')
    return str(dst)


def unit_command(P, m):
    key, s, f = m['key'], P.seed, P.fold
    out = P.student_dir(m['arm'])
    if key == 'hs':
        return [PY, REPO / 'src/baselines/train_hist.py', '--budget', BUDGET, '--arm', 'hs',
                '--seed', s, '--fold', f, '--out-dir', out]
    if key in ('hdtm', 'pce'):
        cmd = [PY, REPO / 'src/hdtm/train_hdt.py', '--budget', BUDGET, '--arm', 'hdtm',
               '--seed', s, '--fold', f, '--fused', P.fused_path(), '--out-dir', out]
        if key == 'pce':
            cmd += ['--encoder-init', P.pretrain_path('pce')]
        return cmd
    if key == 'hu':
        return [PY, REPO / 'src/baselines/train_hist.py', '--budget', BUDGET, '--arm', 'hu',
                '--seed', s, '--fold', f, '--targets', target_path(P, 'point'), '--out-dir', out]
    if key == 'ths':
        return [PY, REPO / 'src/baselines/train_m1_clean.py', '--budget', BUDGET, '--arm', 'raw',
                '--seed', s, '--fold', f, '--targets', target_path(P, 'hist'), '--out-dir', out]
    if key == 'hdtd':
        return [PY, REPO / 'src/hdtm/train_hdt.py', '--budget', BUDGET, '--arm', 'hdtd',
                '--seed', s, '--fold', f, '--fused', P.fused_path(), '--out-dir', out]
    if key == 'rankup3d':
        return [PY, REPO / 'scripts/vad_research/train_rankup3d_oof.py', '--budget', BUDGET,
                '--seed', s, '--fold', f, '--pretrain-path', A / 'pretrained/roberta-base-uvr-clean',
                '--out', out]
    if key == 'aan':
        return [PY, REPO / 'src/baselines/train_aan.py', '--seed', s, '--fold', f,
                '--out-dir', out, '--budget', BUDGET]
    if key == 'sup6':
        return [PY, REPO / 'src/baselines/train_shallow.py', '--seed', s, '--fold', f,
                '--out-dir', out, '--budget', BUDGET, '--arm', 'sup6']
    if key == 'uul6':
        return [PY, REPO / 'src/baselines/train_shallow.py', '--seed', s, '--fold', f,
                '--out-dir', out, '--budget', BUDGET, '--arm', 'uul6',
                '--targets', target_path(P, 'point')]
    if key == 'hpl':
        return [PY, REPO / 'src/baselines/train_hpl.py', '--seed', s, '--fold', f,
                '--out-dir', out, '--budget', BUDGET]
    if key == 'rcus':
        return [PY, REPO / 'src/baselines/train_rcus.py', '--seed', s, '--fold', f,
                '--out-dir', out, '--budget', BUDGET]
    raise ValueError(key)


def prepare_caches(P, m, logp):
    if m['hist']:
        P2.ensure_fused(P, logp)
    if m['point']:
        P2.point_teachers(P, logp)
        P2.make_target(P, 'point', logp)
    if m['key'] == 'ths':
        P2.make_target(P, 'hist', logp)
    if m['pretrain']:
        pre = P.pretrain_path('pce')
        if not pre.is_file():
            pre.parent.mkdir(parents=True, exist_ok=True)
            rc = P2.run([PY, REPO / 'src/hdtm/pretrain_vad_repr.py', '--budget', BUDGET,
                         '--mode', 'pce', '--seed', P.seed, '--fold', P.fold, '--out', pre], logp)
            if rc or not pre.is_file():
                raise RuntimeError(f'P-CE pretrain failed {P.seed}/{P.fold}')
        else:
            try:
                ck = torch.load(pre, map_location='cpu', weights_only=False)
                if 'budget' in ck and int(ck['budget']) != BUDGET:
                    raise RuntimeError(f'pretrain budget mismatch {pre}')
                del ck
            except RuntimeError:
                raise
            except Exception:
                pass


def run_unit(m, s, f, runlog):
    P = BudgetProtocol(BUDGET, s, f)
    tag = f"{m['key']}_s{s}_f{f}"
    logp = NS / 'logs' / f'{m["key"]}_{BUDGET}_phase2.log'
    state_update(current_model=m['key'], current_seed=s, current_fold=f, current_unit=tag)
    if unit_ready(P, m):
        log(f'SKIP_VALID {tag}')
        return
    if P.student_dir(m['arm']).exists() and any(P.student_dir(m['arm']).iterdir()):
        quarantine(P, m, 'invalid partial student output')
    prepare_caches(P, m, logp)
    cmd = unit_command(P, m)
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True') if m['key'] == 'rankup3d' else None
    log(f'START {tag}')
    rc = P2.run(cmd, logp, env=env)
    if rc != 0 or not unit_ready(P, m):
        raise RuntimeError(f'unit failed {tag} rc={rc}')
    try:
        rep = json.loads((P.student_dir(m['arm']) / 'result.json').read_text())
        meta = {'unit': f'lb{BUDGET}_s{s}_f{f}_{P.init_kind}', 'model': m['name'], 'key': m['key'],
                'budget': BUDGET, 'seed': s, 'fold': f, 'arm': rep.get('arm'),
                'config': rep.get('config'),
                'dataset_manifest_sha256': sha(CLEAN / 'DATASET_MANIFEST.json'),
                'init_weight_sha256': sha(A / 'pretrained/roberta-base-uvr-clean/model.safetensors'),
                'git_commit': subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
                'created': time.strftime('%F %T')}
        atomic_json(P.student_dir(m['arm']) / 'CLEAN_META.json', meta)
    except Exception as exc:
        log(f'WARN meta write {tag}: {exc}')
    log(f'DONE {tag}')
    state_update(last_unit_done=tag)


def load_ckpt_facts(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sd = ck.get('model', ck)
    finite = True
    if isinstance(sd, dict):
        for v in sd.values():
            if isinstance(v, torch.Tensor) and not torch.isfinite(v).all().item():
                finite = False
                break
    ident = {}
    for k in ('budget', 'seed', 'fold'):
        if k in ck:
            try:
                ident[k] = int(ck[k])
            except Exception:
                ident[k] = ck[k]
    del ck, sd
    return ident, finite


def audit_unit(P, m):
    d = P.student_dir(m['arm'])
    rep = json.loads((d / 'result.json').read_text())
    df = pd.read_parquet(d / 'oof_predictions.parquet')
    issues = []
    macro, per = metrics_from_df(df)
    for k in METRICS:
        rv = rep.get('metrics', {}).get(k)
        if rv is not None and abs(macro[k] - float(rv)) > 1e-5:
            issues.append(f'{k} inconsistent')
    hold = set(P.outer_hold_ids())
    if set(df['id'].astype(str)) != hold or len(df) != len(hold) or not df['id'].is_unique:
        issues.append('OOF ids mismatch')
    ref = ref_result(m['key'], P.seed, P.fold)
    cfg = rep.get('config', {})
    if int(cfg.get('budget', -1)) != BUDGET:
        issues.append('budget')
    if rep.get('arm') != ref.get('arm'):
        issues.append('arm mismatch vs 500')
    for k, v in ref.get('config', {}).items():
        if k in IGNORE_CFG:
            continue
        if cfg.get(k) != v:
            issues.append(f'config {k} {cfg.get(k)} != 500 {v}')
    weights = {}
    for fn in ckpt_files(m['key']):
        p = d / fn
        if not p.is_file() or p.stat().st_size < 100_000_000:
            issues.append(f'missing {fn}')
            continue
        try:
            ident, finite = load_ckpt_facts(p)
            if ident.get('budget', BUDGET) != BUDGET:
                issues.append(f'{fn} budget {ident.get("budget")}')
            if ident.get('seed', P.seed) != P.seed or ident.get('fold', P.fold) != P.fold:
                issues.append(f'{fn} seed/fold {ident}')
            if not finite:
                issues.append(f'{fn} nonfinite')
            weights[fn] = {'sha256': sha(p), 'bytes': p.stat().st_size}
        except Exception as exc:
            issues.append(f'{fn} load error {exc}')
    if m['hist'] and not fused_valid(P):
        issues.append('fused cache invalid')
    if m['key'] == 'ths' and not target_valid(P, 'hist'):
        issues.append('hist target invalid')
    if m['point']:
        for j in range(4):
            if not point_cache_valid(P, j):
                issues.append(f'point teacher {j} invalid')
        if not target_valid(P, 'point'):
            issues.append('point target invalid')
    if m['pretrain']:
        pre = P.pretrain_path('pce')
        if not pre.is_file():
            issues.append('P-CE pretrain missing')
        else:
            try:
                ck = torch.load(pre, map_location='cpu', weights_only=False)
                if 'budget' in ck and int(ck['budget']) != BUDGET:
                    issues.append('P-CE pretrain budget mismatch')
                del ck
            except Exception as exc:
                issues.append(f'P-CE pretrain load error {exc}')
    meta = d / 'CLEAN_META.json'
    if meta.is_file():
        mm = json.loads(meta.read_text())
        if mm.get('model') != m['name']:
            issues.append('unit meta model mismatch')
        if not code_compatible(mm.get('git_commit')):
            issues.append('unit meta code commit mismatch')
    return {'seed': P.seed, 'fold': P.fold, 'metrics': {**macro, 'per_dim': per},
            'result_sha256': sha(d / 'result.json'),
            'oof_sha256': sha(d / 'oof_predictions.parquet'),
            'weights': weights, 'issues': issues}


def audit_model(m):
    units, problems = [], []
    for s in SEEDS:
        for f in FOLDS:
            P = BudgetProtocol(BUDGET, s, f)
            log(f'AUDIT {m["key"]} s{s} f{f}')
            try:
                u = audit_unit(P, m)
            except Exception as exc:
                u = {'seed': s, 'fold': f, 'issues': [f'audit exception {exc}']}
            if u['issues']:
                problems.append(f's{s}f{f}: {u["issues"]}')
            units.append(u)
    macro = {}
    for k in METRICS:
        vals = [u['metrics'][k] for u in units if 'metrics' in u and k in u['metrics']]
        macro[k] = float(np.mean(vals)) if len(vals) == 15 else None
    audit = {'model': m['key'], 'name': m['name'], 'budget': BUDGET,
             'PASS': len(problems) == 0 and len(units) == 15,
             'n_units': len(units), 'issues': problems,
             'git_commit': subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
             'macro_15fold_mean': macro,
             'checks': ['15 unit completeness', 'OOF IDs/gold metrics', '500-recipe config identity',
                        'checkpoint identity/finiteness', 'cache provenance (when applicable)',
                        'budget/seed/fold identity', 'init/data hashes'],
             'units': units}
    path = GATES / f'{m["key"]}_{BUDGET}_AUDIT.json'
    atomic_json(path, audit)
    log(f'AUDIT {"PASS" if audit["PASS"] else "FAIL"} {m["key"]} {problems[:3]}')
    return audit, path


def prev_model(m):
    idx = [x['key'] for x in MODELS].index(m['key'])
    if idx == 0:
        return 'rcus', 250, GATES / 'rcus_250_AUDIT.json'
    p = MODELS[idx - 1]
    return p['key'], BUDGET, GATES / f'{p["key"]}_{BUDGET}_AUDIT.json'


def preflight(m, exp):
    issues = []
    for s in SEEDS:
        for f in FOLDS:
            try:
                P = BudgetProtocol(BUDGET, s, f)
                P.validate()
                tr, ho = P.student_unit()
                if (len(tr), len(ho)) != (800, 200):
                    issues.append(f's{s}f{f} size {len(tr)}/{len(ho)}')
                if m['hist'] or m['point']:
                    for j in range(4):
                        P.teacher_unit(j)
            except Exception as exc:
                issues.append(f's{s}f{f} protocol {exc}')
    script = REPO / m['script']
    if not script.is_file():
        issues.append('script missing')
    for s in SEEDS:
        for f in FOLDS:
            if not (NS / f'formal/lb500/init-uvr_clean/target-gauss/students/{m["key"]}_s{s}_f{f}/result.json').is_file():
                issues.append(f'500 reference missing s{s}f{f}')
    if free_bytes() < RESERVE + exp['students'][m['key']]:
        issues.append(f'disk too low {free_gib()} GiB')
    to_quarantine = []
    for s in SEEDS:
        for f in FOLDS:
            P = BudgetProtocol(BUDGET, s, f)
            d = P.student_dir(m['arm'])
            if d.exists() and any(d.iterdir()) and not unit_ready(P, m):
                to_quarantine.append(str(d))
    prev_key, prev_budget, prev_path = prev_model(m)
    prev_audit = load_json(prev_path, {})
    if not prev_audit.get('PASS'):
        issues.append(f'previous audit not PASS: {prev_path}')
    pf = {'model': m['key'], 'name': m['name'], 'budget': BUDGET,
          'PASS': len(issues) == 0, 'issues': issues,
          'git_commit': subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
          'script': m['script'],
          'script_sha256': sha(script) if script.is_file() else None,
          'runner_sha256': sha(Path(__file__)),
          'protocol_sha256': sha(REPO / 'src/hdtm/budget_protocol.py'),
          'guard_sha256': sha(REPO / 'tools/phase2_guard.py'),
          'dataset_manifest_sha256': sha(CLEAN / 'DATASET_MANIFEST.json'),
          'dataset_hashes_sha256': sha(CLEAN / 'HASHES.json'),
          'uvr_weight_sha256': sha(A / 'pretrained/roberta-base-uvr-clean/model.safetensors'),
          'previous_model': prev_key, 'previous_budget': prev_budget,
          'previous_audit_sha256': sha(prev_path) if prev_path.is_file() else None,
          'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
          'free_gib': free_gib(),
          'n_units_expected': 15,
          'pending_quarantine': to_quarantine}
    path = GATES / f'{m["key"]}_{BUDGET}_PREFLIGHT.json'
    atomic_json(path, pf)
    log(f'PREFLIGHT {"PASS" if pf["PASS"] else "FAIL"} {m["key"]} {issues[:3]}')
    return pf, path


def write_release(m, pf, pf_path):
    prev_key, prev_budget, prev_path = prev_model(m)
    rel = {'approved': True, 'model': m['key'], 'budget': BUDGET,
           'previous_model': prev_key, 'previous_budget': prev_budget,
           'previous_audit_sha256': sha(prev_path),
           'next_preflight_sha256': sha(pf_path),
           'authorization_source': 'user one-shot instruction: full 1000-label 12-model queue, 2026-12-07',
           'authorization_id': 'queue-1000-20261207',
           'approved_at': time.strftime('%F %T %z')}
    path = GATES / f'QUEUE1000_RELEASE_{m["key"]}.json'
    atomic_json(path, rel)
    return path


def code_compatible(commit, head=None):
    """Accept commits whose model/training code matches HEAD (queue-only changes ignored)."""
    if not commit:
        return False
    if head is None:
        head = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
    if commit == head:
        return True
    try:
        rc = subprocess.run(['git', '-C', str(REPO), 'diff', '--quiet', commit, head, '--',
                             'src/', 'tools/run_phase2.py', 'tools/phase2_guard.py',
                             'tools/train_point_teacher.py'], capture_output=True).returncode
        return rc == 0
    except Exception:
        return False


def gate_check(m):
    prev_key, prev_budget, prev_path = prev_model(m)
    pf_path = GATES / f'{m["key"]}_{BUDGET}_PREFLIGHT.json'
    rel_path = GATES / f'QUEUE1000_RELEASE_{m["key"]}.json'
    if not pf_path.is_file() or not rel_path.is_file() or not prev_path.is_file():
        return False, 'missing gate record'
    pf, rel, pa = load_json(pf_path), load_json(rel_path), load_json(prev_path)
    head = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
    if not pf.get('PASS') or pf.get('model') != m['key'] or pf.get('budget') != BUDGET:
        return False, 'preflight not PASS'
    if not code_compatible(pf.get('git_commit'), head):
        return False, 'code commit changed since preflight'
    if not rel.get('approved') or rel.get('model') != m['key'] or rel.get('budget') != BUDGET \
            or rel.get('previous_model') != prev_key or rel.get('previous_budget') != prev_budget:
        return False, 'release identity mismatch'
    if rel.get('previous_audit_sha256') != sha(prev_path) or rel.get('next_preflight_sha256') != sha(pf_path):
        return False, 'gate hash mismatch'
    if not pa.get('PASS') or pa.get('model') != prev_key or pa.get('budget') != prev_budget \
            or pa.get('n_units') != 15:
        return False, 'previous audit not PASS'
    for field, p in [('script_sha256', REPO / m['script']),
                     ('runner_sha256', Path(__file__)),
                     ('protocol_sha256', REPO / 'src/hdtm/budget_protocol.py'),
                     ('guard_sha256', REPO / 'tools/phase2_guard.py'),
                     ('dataset_manifest_sha256', CLEAN / 'DATASET_MANIFEST.json'),
                     ('uvr_weight_sha256', A / 'pretrained/roberta-base-uvr-clean/model.safetensors')]:
        if pf.get(field) != sha(p):
            return False, f'{field} changed'
    return True, 'PASS'


def disk_guard(exp, models_left):
    hist_left = any(m['hist'] for m in models_left)
    point_left = any(m['point'] for m in models_left)
    pce_left = any(m['pretrain'] for m in models_left)
    need = sum(exp['students'][m['key']] for m in models_left)
    if hist_left:
        need += exp['extras']['hist']
    if point_left:
        need += exp['extras']['point']
    if pce_left:
        need += exp['extras']['pretrain']
    required = need + RESERVE
    free = free_bytes()
    ok = free >= required
    return ok, {'free_gib': round(free / (1 << 30), 2),
                'required_gib': round(required / (1 << 30), 2),
                'remaining_estimate_gib': round(need / (1 << 30), 2),
                'hist_left': hist_left, 'point_left': point_left, 'pce_left': pce_left}


def model_done(m):
    a = load_json(GATES / f'{m["key"]}_{BUDGET}_AUDIT.json', {})
    if not a.get('PASS') or a.get('n_units') != 15:
        return False
    return (NS / f'reports/{m["key"]}_{BUDGET}_SUMMARY.json').is_file()


def summary_model(m):
    arm = m['arm']
    P2.summary(m['key'], BUDGET, arm)
    return NS / f'reports/{m["key"]}_{BUDGET}_SUMMARY.json'


def ledger_update(m, audit, summary_path, seconds):
    led = load_json(LEDGER, {'budget': BUDGET, 'models': {}, 'order': [x['key'] for x in MODELS]})
    led['models'][m['key']] = {
        'name': m['name'], 'audit_sha256': sha(GATES / f'{m["key"]}_{BUDGET}_AUDIT.json'),
        'PASS': audit['PASS'], 'n_units': audit['n_units'],
        'macro_15fold_mean': audit.get('macro_15fold_mean'),
        'summary': str(summary_path), 'seconds': round(seconds, 1),
        'finished': time.strftime('%F %T'), 'free_gib': free_gib()}
    atomic_json(LEDGER, led)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--models', nargs='+', choices=[m['key'] for m in MODELS], default=None)
    a = ap.parse_args()
    selected = [m for m in MODELS if (a.models is None or m['key'] in a.models)]
    exp = expected_bytes()
    if not a.execute:
        print(json.dumps({'models': [m['key'] for m in selected],
                          'units': len(selected) * 15,
                          'free_gib': free_gib(),
                          'expected_students_gib': round(sum(exp['students'][m['key']] for m in selected) / (1 << 30), 1),
                          'extras_gib': {k: round(v / (1 << 30), 2) for k, v in exp['extras'].items()},
                          'reserve_gib': round(RESERVE / (1 << 30), 1)}, indent=2))
        return 0
    NS.joinpath('logs').mkdir(parents=True, exist_ok=True)
    lockf = open(A / 'locks/queue_1000.lock', 'w')
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('another queue_1000 process holds the lock')
    gpu_lock = open(A / 'locks/gpu0.lock', 'w')
    fcntl.flock(gpu_lock, fcntl.LOCK_EX)
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable')
    st0 = load_json(STATE, {}) or {}
    state_update(status='RUNNING', started=time.strftime('%F %T'),
                 order=[m['key'] for m in MODELS], completed=st0.get('completed', []),
                 stop_reason=None)
    log(f'QUEUE_START pid={os.getpid()} models={[m["key"] for m in selected]} free_gib={free_gib()}')
    try:
        for m in selected:
            if model_done(m):
                log(f'SKIP_DONE_MODEL {m["key"]}')
                continue
            st = load_json(STATE, {})
            done = st.get('completed', [])
            if m['key'] not in done:
                order_keys = [x['key'] for x in MODELS]
                idx = order_keys.index(m['key'])
                left = [x for x in MODELS[idx:] if x['key'] not in done]
                ok, info = disk_guard(exp, left)
                if not ok:
                    raise RuntimeError(f'DISK_INSUFFICIENT {info}')
                log(f'DISK_GUARD {m["key"]} {info}')
                pf, pf_path = preflight(m, exp)
                if not pf['PASS']:
                    raise RuntimeError(f'preflight failed {m["key"]}: {pf["issues"][:5]}')
                rel_path = GATES / f'QUEUE1000_RELEASE_{m["key"]}.json'
                if not rel_path.is_file() or load_json(rel_path, {}).get('next_preflight_sha256') != sha(pf_path):
                    write_release(m, pf, pf_path)
                ok, reason = gate_check(m)
                if not ok:
                    raise RuntimeError(f'gate failed {m["key"]}: {reason}')
                t0 = time.time()
                for s in SEEDS:
                    for f in FOLDS:
                        run_unit(m, s, f, LOG)
                audit, audit_path = audit_model(m)
                if not audit['PASS']:
                    raise RuntimeError(f'audit failed {m["key"]}: {audit["issues"][:5]}')
                sp = summary_model(m)
                ledger_update(m, audit, sp, time.time() - t0)
                done.append(m['key'])
                state_update(completed=done, last_audit=str(audit_path), next_model=None)
                log(f'MODEL_PASS {m["key"]} audit={audit_path}')
        st = load_json(STATE, {}) or {}
        done = list(st.get('completed', []))
        for m in selected:
            if model_done(m) and m['key'] not in done:
                done.append(m['key'])
        state_update(status='COMPLETE', stop_reason=None, completed=sorted(set(done), key=[x['key'] for x in MODELS].index))
        log('QUEUE_COMPLETE completed=' + ','.join(sorted(set(done), key=[x['key'] for x in MODELS].index)))
        return 0
    except BaseException as exc:
        state_update(status='FAILED', stop_reason=str(exc))
        log('QUEUE_FAILED ' + str(exc))
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
