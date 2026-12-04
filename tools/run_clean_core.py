#!/usr/bin/env python3
"""Serial clean-protocol queue for the V1 core arms H-S / HDT-M / P-CE.

Uses the V1 model/training code from the clean worktree and the frozen clean
data protocol.  Only data paths/output paths/init path are adapted.
"""
import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
REPO = Path(__file__).resolve().parents[1]
PY = A / 'envs/rankup/bin/python'
CLEAN = A / 'data/emobank_protocol_v2_clean'
NS = A / 'm1_clean_final'
LOG = NS / 'logs/clean_core.log'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
from budget_protocol import BudgetProtocol  # noqa: E402
from clean_budget_gate import release_valid  # noqa: E402

BUDGETS = (500,)
SEEDS = (0, 1, 2)
FOLDS = range(5)
MODELS = ('hs', 'hdtm', 'pce')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, 'a') as f:
        f.write(f"[{time.strftime('%F %T')}] {msg}\n")
    print(msg, flush=True)


def status(P, stage, arm=None, j=0):
    cmd = [PY, REPO / 'tools/clean_status.py', stage, '--budget', str(P.budget),
           '--seed', str(P.seed), '--fold', str(P.fold), '--quiet']
    if arm:
        cmd += ['--arm', arm]
    if stage == 'teacher':
        cmd += ['--j', str(j)]
    return subprocess.run([str(x) for x in cmd], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def run(cmd, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, 'a') as f:
        f.write(f"\n[{time.strftime('%F %T')}] $ {' '.join(map(str, cmd))}\n")
        f.flush()
        rc = subprocess.run([str(x) for x in cmd], stdout=f, stderr=subprocess.STDOUT).returncode
    return rc


def write_meta(P, model, cfg):
    meta = {
        'unit': f'lb{P.budget}_s{P.seed}_f{P.fold}_{P.init_kind}',
        'budget': P.budget, 'seed': P.seed, 'fold': P.fold, 'init': P.init_kind,
        'model': model, 'config': cfg,
        'protocol_phase': P.phase,
        'dataset_manifest_sha256': sha(CLEAN / 'DATASET_MANIFEST.json'),
        'hashes_sha256': sha(CLEAN / 'HASHES.json'),
        'u_ids_sha256': P.u_ids_sha256(),
        'label_ids_sha256': P.validate()['label_ids_sha256'],
        'split_sha256': P.validate()['split_sha256'],
        'manifest_sha256': P.validate()['manifest_sha256'],
        'init_path': str(A / 'pretrained/roberta-base-uvr-clean'),
        'init_weight_sha256': sha(A / 'pretrained/roberta-base-uvr-clean/model.safetensors'),
        'clean_worktree_head': subprocess.check_output(
            ['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
        'created': time.strftime('%F %T'),
    }
    (P.unit / f'CLEAN_META_s{P.seed}_f{P.fold}.json').write_text(json.dumps(meta, indent=2) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--budgets', type=int, nargs='+', default=list(BUDGETS))
    ap.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    a = ap.parse_args()
    if not a.execute:
        n = sum(1 for b in a.budgets for _ in SEEDS for _ in FOLDS)
        stages = int('hs' in a.models) + (5 if 'hdtm' in a.models or 'pce' in a.models else 0) + int('hdtm' in a.models) + 2 * int('pce' in a.models)
        print(json.dumps({'budgets': a.budgets, 'models': a.models, 'units': n,
                          'stages_per_unit': stages, 'dry_run': True}, indent=2))
        return 0
    if (A / 'm1_v2_final/MAINTENANCE').exists():
        raise SystemExit('MAINTENANCE present')
    if len(a.budgets) != 1 or len(a.models) != 1:
        raise SystemExit('one budget and one model per audited run required')
    allowed, reason = release_valid(a.models[0], a.budgets[0])
    if not allowed:
        raise SystemExit(f'clean release rejected: {reason}')
    if not __import__('torch').cuda.is_available():
        raise SystemExit('CUDA unavailable')
    lock = open(A / 'locks/gpu0.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    failures = NS / 'failures'
    failures.mkdir(parents=True, exist_ok=True)
    for b in a.budgets:
        for s in SEEDS:
            for f in FOLDS:
                P = BudgetProtocol(b, s, f)
                tag = f'lb{b}_s{s}_f{f}'
                unitlog = NS / 'logs' / f'{tag}.log'
                log(f'UNIT START {tag}')
                # H-S
                if 'hs' in a.models:
                    if not status(P, 'run', 'hs'):
                        out = P.student_dir('hs')
                        if out.exists() and any(out.iterdir()):
                            raise SystemExit(f'incomplete existing H-S output requires isolation: {out}')
                        rc = run([PY, REPO / 'src/baselines/train_hist.py', '--budget', b, '--arm', 'hs',
                                  '--seed', s, '--fold', f, '--out-dir', P.student_dir('hs')], unitlog)
                        if rc or not status(P, 'run', 'hs'):
                            (failures / f'{tag}_hs.txt').write_text(f'rc={rc}\n')
                            raise SystemExit(f'failed hs {tag}')
                    write_meta(P, 'H-S', {'steps': 3200, 'batch_size': 16, 'readout_steps': 96})
                if 'hdtm' in a.models or 'pce' in a.models:
                    # HDT teachers + fused
                    for j in range(4):
                        if status(P, 'teacher', j=j):
                            continue
                        out = P.teacher_path(j)
                        if out.exists():
                            raise SystemExit(f'incomplete existing teacher requires isolation: {out}')
                        out.parent.mkdir(parents=True, exist_ok=True)
                        rc = run([PY, REPO / 'src/hdtm/train_teacher_hist.py', '--budget', b,
                                  '--seed', s, '--fold', f, '--j', j, '--out', out], unitlog)
                        if rc or not status(P, 'teacher', j=j):
                            (failures / f'{tag}_teacher{j}.txt').write_text(f'rc={rc}\n')
                            raise SystemExit(f'failed teacher{j} {tag}')
                    if not status(P, 'fused'):
                        if P.fused_path().exists():
                            raise SystemExit(f'incomplete existing fused cache requires isolation: {P.fused_path()}')
                        rc = run([PY, REPO / 'src/hdtm/make_fused_fold.py', '--budget', b,
                                  '--seed', s, '--fold', f], unitlog)
                        if rc or not status(P, 'fused'):
                            (failures / f'{tag}_fused.txt').write_text(f'rc={rc}\n')
                            raise SystemExit(f'failed fused {tag}')
                # HDT-M
                if 'hdtm' in a.models:
                    if not status(P, 'run', 'hdtm'):
                        out = P.student_dir('hdtm')
                        if out.exists() and any(out.iterdir()):
                            raise SystemExit(f'incomplete existing HDT-M output requires isolation: {out}')
                        rc = run([PY, REPO / 'src/hdtm/train_hdt.py', '--budget', b, '--arm', 'hdtm',
                                  '--seed', s, '--fold', f, '--fused', P.fused_path(),
                                  '--out-dir', P.student_dir('hdtm')], unitlog)
                        if rc or not status(P, 'run', 'hdtm'):
                            (failures / f'{tag}_hdtm.txt').write_text(f'rc={rc}\n')
                            raise SystemExit(f'failed hdtm {tag}')
                    write_meta(P, 'HDT-M', {'steps': 3200, 'batch_size': 16, 'lam': 0.25})
                # P-CE
                if 'pce' in a.models:
                    if not status(P, 'pce'):
                        if P.pretrain_path('pce').exists():
                            raise SystemExit(f'incomplete existing P-CE pretrain requires isolation: {P.pretrain_path("pce")}')
                        rc = run([PY, REPO / 'src/hdtm/pretrain_vad_repr.py', '--budget', b,
                                  '--mode', 'pce', '--seed', s, '--fold', f,
                                  '--out', P.pretrain_path('pce')], unitlog)
                        if rc or not status(P, 'pce'):
                            (failures / f'{tag}_pce_pretrain.txt').write_text(f'rc={rc}\n')
                            raise SystemExit(f'failed pce pretrain {tag}')
                    if not status(P, 'run', 'pce'):
                        out = P.student_dir('pce')
                        if out.exists() and any(out.iterdir()):
                            raise SystemExit(f'incomplete existing P-CE output requires isolation: {out}')
                        rc = run([PY, REPO / 'src/hdtm/train_hdt.py', '--budget', b, '--arm', 'hdtm',
                                  '--seed', s, '--fold', f, '--fused', P.fused_path(),
                                  '--encoder-init', P.pretrain_path('pce'),
                                  '--out-dir', P.student_dir('pce')], unitlog)
                        if rc or not status(P, 'run', 'pce'):
                            (failures / f'{tag}_pce_student.txt').write_text(f'rc={rc}\n')
                            raise SystemExit(f'failed pce student {tag}')
                    write_meta(P, 'P-CE', {'steps': 3200, 'batch_size': 16, 'readout_steps': 96,
                                           'pretrain_steps': P.pce_steps()})
                log(f'UNIT DONE {tag}')
    log('CLEAN_CORE_DONE')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
