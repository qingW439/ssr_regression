#!/usr/bin/env python3
"""Pre-release gates for the M1 V2 formal queue.

Nothing here starts a formal batch.  The tool verifies the frozen data protocol,
the 6000-text unlabeled pool and label isolation, UVR-v2/raw initialization
hashes, current-code smoke artifacts, a real interruption/recovery drill, the
two recovered H-U f0 units, GPU/CPU memory, disk and the global GPU lock.  It
writes PREFLIGHT_REPORT.json and exits non-zero on any failed gate.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
REPO = Path(__file__).resolve().parents[1]
PY = A / 'envs/rankup/bin/python'
os.environ.setdefault('SSR_V2_NAMESPACE', str(A / 'm1_v2_final/formal'))
sys.path[:0] = [str(REPO), str(REPO / 'src/hdtm'), str(REPO / 'tools')]
from budget_protocol import BudgetProtocol  # noqa: E402
from dataset_protocol_v2 import ProtocolV2, normalize_text  # noqa: E402
from initialization import resolve_init  # noqa: E402
from lb250_status import check_hu_target, check_run  # noqa: E402

CANONICAL_BUDGETS = (500, 250, 1000)
MODEL_FILES = [
    'src/hdtm/train_teacher_hist.py', 'src/hdtm/train_hdt.py',
    'src/baselines/train_hist.py', 'src/hdtm/pretrain_vad_repr.py',
    'src/hdtm/dataset_protocol_v2.py', 'src/hdtm/budget_protocol.py',
    'src/hdtm/initialization.py', 'src/hdtm/artifact_meta.py',
    'src/hdtm/hist_loss.py', 'scripts/vad_research/train_rankup3d_oof.py',
    'tools/make_hu_targets.py', 'tools/run_v2_formal_core.py',
    'tools/run_m1_v2_all.py', 'tools/lb250_status.py',
]
OUT = A / 'm1_v2_final/PREFLIGHT_REPORT.json'


def canonical_budgets(values):
    if not values:
        return list(CANONICAL_BUDGETS)
    unknown = sorted(set(values) - set(CANONICAL_BUDGETS))
    if unknown:
        raise SystemExit(f'unsupported budgets: {unknown}; expected {CANONICAL_BUDGETS}')
    return [b for b in CANONICAL_BUDGETS if b in set(values)]


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(8 << 20), b''):
            h.update(c)
    return h.hexdigest()


def git(*args) -> str:
    return subprocess.check_output(['git', '-C', str(REPO), *args], text=True).strip()


def model_hash() -> dict:
    return {rel: sha_file(REPO / rel) for rel in MODEL_FILES if (REPO / rel).is_file()}


def check_code() -> dict:
    status = git('status', '--porcelain')
    head = git('rev-parse', 'HEAD')
    out = {'pass': False, 'worktree_clean': not bool(status), 'git_head': head}
    commit = subprocess.run(['git', '-C', str(REPO), 'cat-file', '-e', f'{head}^{{commit}}'])
    out['head_valid'] = commit.returncode == 0
    freeze_p = A / 'm1_v2_final/FINAL_CODE_SHA256.json'
    out['freeze_file'] = str(freeze_p)
    if freeze_p.is_file():
        freeze = json.loads(freeze_p.read_text())
        out['freeze_head'] = freeze.get('git_head')
        bad = []
        for rel, expected in freeze.get('files', {}).items():
            p = REPO / rel
            if not p.is_file() or sha_file(p) != expected:
                bad.append(rel)
        out['sha_mismatch'] = bad
        out['pass'] = (out['worktree_clean'] and out['head_valid']
                       and freeze.get('git_head') == head and not bad
                       and freeze.get('model_calculation_changed') is False)
    else:
        out['sha_mismatch'] = ['FINAL_CODE_SHA256.json missing']
    return out


def check_data(budgets) -> dict:
    results = []
    all_ok = True
    u_values = set()
    for b in budgets:
        for s in range(3):
            for f in range(5):
                try:
                    v = ProtocolV2(b, s, f, verify=True).validate()
                    u_values.add((v['n_unlabeled'], v['u_ids_sha256']))
                    results.append({'budget': b, 'seed': s, 'fold': f, 'ok': True, **v})
                except BaseException as exc:
                    all_ok = False
                    results.append({'budget': b, 'seed': s, 'fold': f, 'ok': False,
                                    'error': f'{type(exc).__name__}: {exc}'})
    pool = json.loads((A / 'data/emobank_protocol_v2/DATASET_MANIFEST.json').read_text())
    ids = [str(x) for x in __import__('numpy').load(
        A / 'data/emobank_protocol_v2/unlabeled_ids.npy', allow_pickle=True)]
    parquet = __import__('pandas').read_parquet(A / 'data/emobank_protocol_v2/unlabeled_pool.parquet')
    pool_ok = (len(ids) == 6000 and len(set(ids)) == 6000
               and list(parquet.columns) == ['id', 'text']
               and list(parquet['id'].astype(str)) == ids
               and pool.get('unlabeled_n', len(ids)) == 6000)
    # Cross-check DEV/TEST text isolation once against the full frozen pool.
    cross = {}
    lab_texts = set()
    ulb_texts = set(parquet['text'].map(normalize_text))
    for b in budgets:
        for s in range(3):
            lb = __import__('pandas').read_parquet(
                A / f'data/emobank_protocol_v2/labeled/lb{b}_s{s}.parquet', columns=['text'])
            lab_texts |= set(lb['text'].map(normalize_text))
    cross['label_unlabeled_overlap'] = len(lab_texts & ulb_texts)
    for split in ('dev_gold', 'test_gold'):
        p = A / f'data/emobank_processed/{split}.parquet'
        if p.is_file():
            df = __import__('pandas').read_parquet(p, columns=['text'])
            cross[f'{split}_overlap'] = len((lab_texts | ulb_texts) & set(df['text'].map(normalize_text)))
    # The frozen V2 protocol requires zero label/unlabeled and DEV overlap.  A
    # handful of short EmoBank spans also occur in TEST; that is a pre-existing
    # property of the frozen corpus (no TEST label is ever read), so it is
    # recorded as a warning instead of silently changing the data split.
    cross_ok = (cross.get('label_unlabeled_overlap') == 0
                and cross.get('dev_gold_overlap', 0) == 0)
    warnings = []
    if cross.get('test_gold_overlap', 0):
        warnings.append(f'TEST text overlap (pre-existing corpus duplicates, no TEST labels read): '
                        f'{cross["test_gold_overlap"]}')
    return {'pass': all_ok and pool_ok and cross_ok, 'pool_n': len(ids),
            'pool_unique': len(set(ids)), 'pool_ok': pool_ok,
            'cross_isolation': cross, 'warnings': warnings, 'units': results,
            'n_units_validated': len(results)}


def check_init() -> dict:
    out = {}
    ok = True
    for kind in ('raw', 'uvr_v2'):
        try:
            spec = resolve_init(kind, 'v2')
            rec = {'path': str(spec.path), 'weight_sha256': spec.weight_sha256,
                   'actual_weight_sha256': sha_file(spec.path / 'model.safetensors')}
            rec['ok'] = rec['weight_sha256'] == rec['actual_weight_sha256']
            if kind == 'uvr_v2':
                man = json.loads((spec.path / 'INIT_MANIFEST.json').read_text())
                rec['manifest'] = man
                rec['manifest_ok'] = (
                    man.get('protocol') == 'v2' and man.get('corpus_n') == 6000
                    and man.get('weight_sha256') == rec['actual_weight_sha256']
                    and man.get('no_labels') is True and man.get('no_dev') is True
                    and man.get('no_test') is True and man.get('optimizer_updates') == 94)
                rec['ok'] = rec['ok'] and rec['manifest_ok']
            out[kind] = rec
            ok = ok and rec['ok']
        except BaseException as exc:
            out[kind] = {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
            ok = False
    out['pass'] = ok
    return out


def _meta_of_npz(path: Path) -> dict:
    import numpy as np
    z = np.load(path, allow_pickle=True)
    return json.loads(str(z['meta'])), z


def _commit_model_compatible(commit: str, head: str, cache: dict) -> tuple[bool, str]:
    if not commit:
        return False, 'missing git_commit'
    if commit == head:
        return True, ''
    if commit in cache:
        return cache[commit]
    anc = subprocess.run(['git', '-C', str(REPO), 'merge-base', '--is-ancestor', commit, head])
    if anc.returncode != 0:
        cache[commit] = (False, f'git_commit {commit} is not an ancestor of {head}')
        return cache[commit]
    diff = subprocess.check_output(
        ['git', '-C', str(REPO), 'diff', '--name-only', commit, head, '--', *MODEL_FILES],
        text=True).strip()
    cache[commit] = (not diff, f'model files changed since {commit}: {diff.splitlines()[:5]}' if diff else '')
    return cache[commit]


def check_smoke(allow_rerun: bool) -> dict:
    old = os.environ.get('SSR_V2_NAMESPACE')
    os.environ['SSR_V2_NAMESPACE'] = str(A / 'm1_v2_final/_smoke_all')
    try:
        return _check_smoke(allow_rerun)
    finally:
        if old is None:
            os.environ.pop('SSR_V2_NAMESPACE', None)
        else:
            os.environ['SSR_V2_NAMESPACE'] = old


def _check_smoke(allow_rerun: bool) -> dict:
    res_p = A / 'm1_v2_final/_smoke_all/SMOKE_RESULTS.json'
    verified_p = A / 'm1_v2_final/SMOKE_VERIFIED.json'
    head = git('rev-parse', 'HEAD')
    expected = [f'lb{b}_{init}' for b in (250, 500, 1000) for init in ('raw', 'uvr_v2')]
    if not res_p.is_file() and verified_p.is_file():
        v = json.loads(verified_p.read_text())
        ok = (v.get('status') == 'PASS' and sorted(v.get('combos', [])) == sorted(expected)
              and v.get('PASS') is True)
        if ok and v.get('git_head'):
            ok, why = _commit_model_compatible(v['git_head'], head, {})
        else:
            why = ''
        return {'pass': bool(ok), 'verified_stamp': str(verified_p),
                'note': 'test-only smoke artifacts were hashed and removed after verification'
                        if ok else why,
                'issues': [] if ok else [why or 'SMOKE_VERIFIED.json invalid']}
    issues = []
    combos = []
    if not res_p.is_file():
        issues.append('SMOKE_RESULTS.json missing')
        res = {}
    else:
        res = json.loads(res_p.read_text())
        if res.get('status') != 'PASS' or res.get('test_only') is not True:
            issues.append('smoke result not PASS/test_only')
        if sorted(res.get('combos', [])) != sorted(expected):
            issues.append(f'smoke combos {res.get("combos")} != {expected}')
    dataset_sha = ProtocolV2(500, 0, 0).dataset_sha256()
    commit_cache = {}
    for b in (250, 500, 1000):
        for init in ('raw', 'uvr_v2'):
            tag = f'lb{b}_{init}'
            P = BudgetProtocol(b, 0, 1, protocol='v2', init=init, target='gauss')
            init_spec = resolve_init(init, 'v2')
            want = {'protocol_version': 'v2', 'budget': b, 'seed': 0, 'fold': 1,
                    'init_kind': init, 'target': 'gauss', 'dataset_sha256': dataset_sha,
                    'uids_sha256': P.u_ids_sha256(), 'init_sha256': init_spec.weight_sha256}
            paths = [P.teacher_path(j) for j in range(4)] + [P.fused_path(), P.hu_target_path,
                                                             P.pretrain_path('pce')]
            paths += [P.student_dir(a) / 'result.json' for a in
                      ('hs', 'hdtm', 'hdtd', 'hu', 'pce', 'rankup3d')]
            missing = [str(p) for p in paths if not p.is_file()]
            if missing:
                issues.append(f'{tag} missing {missing[:3]}')
                continue
            combo_ok = True
            for p in paths:
                if p.name.endswith('.json'):
                    meta = json.loads(p.read_text()).get('meta', {})
                elif p.suffix == '.pth':
                    import torch
                    ck = torch.load(p, map_location='cpu', weights_only=False)
                    meta = ck.get('meta', {})
                else:
                    meta, _ = _meta_of_npz(p)
                for k, v in want.items():
                    if meta.get(k) != v:
                        issues.append(f'{tag} {p.name} meta {k}={meta.get(k)!r} != {v!r}')
                        combo_ok = False
                if meta.get('git_commit'):
                    okc, why = _commit_model_compatible(meta.get('git_commit'), head, commit_cache)
                    if not okc:
                        issues.append(f'{tag} {p.name} {why}')
                        combo_ok = False
            for a in ('hs', 'hdtm', 'hdtd', 'hu', 'pce', 'rankup3d'):
                oof = P.student_dir(a) / 'oof_predictions.parquet'
                if not oof.is_file():
                    issues.append(f'{tag} {a} missing OOF')
                    combo_ok = False
            combos.append({'combo': tag, 'ok': combo_ok})
    if issues and allow_rerun:
        log = A / 'm1_v2_final/_smoke_all/PREFLIGHT_SMOKE.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, 'a') as f:
            f.write(f"\n[{time.strftime('%F %T')}] rerun smoke because: {issues[:5]}\n")
            f.flush()
            rc = subprocess.run([PY, REPO / 'tools/run_v2_smoke_all.py'],
                                stdout=f, stderr=subprocess.STDOUT).returncode
        if rc:
            issues.append(f'smoke rerun failed rc={rc}')
        else:
            return check_smoke(False)
    return {'pass': not issues, 'expected_combos': expected, 'combos': combos,
            'issues': issues, 'smoke_results': res}


def check_drill(allow_rerun: bool) -> dict:
    p = A / 'm1_v2_final/RECOVERY_DRILL.json'
    issues = []
    rep = {}
    if p.is_file():
        rep = json.loads(p.read_text())
        if not rep.get('PASS'):
            issues.append('drill PASS false')
        if not rep.get('formal_untouched'):
            issues.append('drill touched formal namespace')
        if not rep.get('rerun_valid'):
            issues.append('drill rerun not valid')
        if rep.get('model_sha') != model_hash():
            issues.append('drill model hash differs from current code')
    else:
        issues.append('RECOVERY_DRILL.json missing')
    if issues and allow_rerun:
        rc = subprocess.run([PY, REPO / 'tools/recovery_drill_v2.py']).returncode
        if rc:
            issues.append(f'drill rerun failed rc={rc}')
        else:
            return check_drill(False)
    return {'pass': not issues, 'issues': issues, 'report': rep}


def check_hu_recovery(allow_rerun: bool) -> dict:
    issues = []
    records = []
    old = A / 'm1_v2_final/formal/quarantine/old_hu_path/lb250'
    for init in ('raw', 'uvr_v2'):
        P = BudgetProtocol(250, 0, 0, protocol='v2', init=init, target='gauss')
        old_result = old / f'init-{init}/target-gauss/students/hu_s0_f0/result.json'
        rec = {'init': init, 'unit': 'lb250_s0_f0_' + init,
               'old_quarantine': str(old_result), 'old_quarantine_exists': old_result.is_file(),
               'hu_target': str(P.hu_target_path), 'student': str(P.student_dir('hu'))}
        target_issues = check_hu_target(P)
        run_issues = check_run(P, 'hu')
        rec['target_issues'] = target_issues
        rec['run_issues'] = run_issues
        if old_result.is_file():
            meta = json.loads(old_result.read_text()).get('meta', {})
            rec['old_meta'] = {k: meta.get(k) for k in ('budget', 'seed', 'fold', 'init_kind', 'target')}
            if (meta.get('budget'), meta.get('seed'), meta.get('fold'), meta.get('init_kind')) != (250, 0, 0, init):
                issues.append(f'{init}: quarantine manifest identity mismatch')
        else:
            issues.append(f'{init}: original quarantined result missing')
        if target_issues or run_issues:
            issues.append(f'{init}: target or recovered H-U invalid')
        records.append(rec)
    if issues and allow_rerun:
        rc = subprocess.run([PY, REPO / 'tools/hu_retrain_v2.py']).returncode
        if rc:
            issues.append(f'H-U recovery rerun failed rc={rc}')
        else:
            return check_hu_recovery(False)
    return {'pass': not issues, 'issues': issues, 'units': records}


def check_runtime() -> dict:
    out = {}
    issues = []
    try:
        import torch
        out['cuda'] = torch.cuda.is_available()
        if out['cuda']:
            free, total = torch.cuda.mem_get_info()
            out.update({'device': torch.cuda.get_device_name(0),
                        'free_gib': round(free / 1024 ** 3, 2),
                        'total_gib': round(total / 1024 ** 3, 2)})
            if free < 12 * 1024 ** 3:
                issues.append(f'GPU free {free / 1024 ** 3:.2f} GiB < 12 GiB')
        else:
            issues.append('CUDA unavailable')
    except BaseException as exc:
        issues.append(f'torch/CUDA error: {exc}')
    mem = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k, v = line.split(':', 1)
        mem[k] = int(v.strip().split()[0]) * 1024
    out['mem_available_gib'] = round(mem.get('MemAvailable', 0) / 1024 ** 3, 1)
    if mem.get('MemAvailable', 0) < 32 * 1024 ** 3:
        issues.append('system MemAvailable < 32 GiB')
    du = shutil.disk_usage(A)
    out['disk_free_gib'] = round(du.free / 1024 ** 3, 1)
    if du.free < 50 * 1024 ** 3:
        issues.append('disk free < 50 GiB')
    try:
        lock = open(A / 'locks/gpu0.lock', 'w')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock, fcntl.LOCK_UN)
            out['gpu_lock_free'] = True
        finally:
            lock.close()
    except OSError:
        out['gpu_lock_free'] = False
        issues.append('gpu0.lock is held')
    ignore = {os.getpid()}
    pid = os.getpid()
    for _ in range(8):
        try:
            stat = Path(f'/proc/{pid}/stat').read_text().split()
            pid = int(stat[3])
            if pid <= 1:
                break
            ignore.add(pid)
        except Exception:
            break
    procs = []
    for _ in range(3):
        smi = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
                              '--format=csv,noheader'], capture_output=True, text=True)
        procs = [l for l in smi.stdout.splitlines() if l.strip()
                 and l.split(',', 1)[0].strip().isdigit()
                 and int(l.split(',', 1)[0]) not in ignore]
        if not procs:
            break
        time.sleep(5)
    out['gpu_processes'] = procs
    if procs:
        issues.append(f'GPU compute processes present: {procs}')
    out['pass'] = not issues
    out['issues'] = issues
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budgets', type=int, nargs='+', default=None)
    ap.add_argument('--rerun-smoke', action='store_true')
    ap.add_argument('--run-drill', action='store_true')
    ap.add_argument('--run-hu-retrain', action='store_true')
    a = ap.parse_args()
    budgets = canonical_budgets(a.budgets)
    started = time.strftime('%F %T')
    checks = {}
    checks['code'] = check_code()
    checks['data'] = check_data(budgets)
    checks['init'] = check_init()
    checks['smoke'] = check_smoke(a.rerun_smoke)
    checks['recovery_drill'] = check_drill(a.run_drill)
    checks['hu_recovery'] = check_hu_recovery(a.run_hu_retrain)
    checks['runtime'] = check_runtime()
    passed = all(c.get('pass') for c in checks.values())
    report = {'PASS': passed, 'budgets': budgets, 'git_head': git('rev-parse', 'HEAD'),
              'started': started, 'finished': time.strftime('%F %T'),
              'stop_present': (A / 'm1_v2_final/SUPERVISOR_STOP').exists(),
              'checks': checks}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + '\n')
    summary = {k: {'pass': v.get('pass'), 'issues': v.get('issues', [])} for k, v in checks.items()}
    print(json.dumps({'PASS': passed, 'git_head': report['git_head'],
                      'checks': summary}, indent=2))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
