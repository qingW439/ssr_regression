#!/usr/bin/env python3
"""Budget-gated top-level M1 V2 runner.

Frozen order: 500 -> 250 -> 1000.  Each budget runs the full 30-unit core
matrix, then a strict 390-stage audit and the 15-fold OOF summary.  The next
budget is started only when the previous budget passes both gates.  State,
logs and audit results are independent per budget.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_regression'
PY = A / 'envs/rankup/bin/python'
STATE_DIR = A / 'm1_v2_final/run_state'
LOG_DIR = A / 'm1_v2_final/logs'
AUDIT_DIR = A / 'm1_v2_final/audits'
GLOBAL_STATE = A / 'm1_v2_final/AUTONOMOUS_RUN_STATE.json'
GLOBAL_LOG = A / 'm1_v2_final/AUTONOMOUS_RUN.log'
STOP = A / 'm1_v2_final/SUPERVISOR_STOP'
PREFLIGHT = A / 'm1_v2_final/PREFLIGHT_REPORT.json'
CANONICAL_BUDGETS = (500, 250, 1000)


def canonical_budgets(values):
    if not values:
        return list(CANONICAL_BUDGETS)
    unknown = sorted(set(values) - set(CANONICAL_BUDGETS))
    if unknown:
        raise SystemExit(f'unsupported budgets: {unknown}; expected {CANONICAL_BUDGETS}')
    return [b for b in CANONICAL_BUDGETS if b in set(values)]


def append(path: Path, msg: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%F %T')}] {msg}"
    with open(path, 'a') as f:
        f.write(line + '\n')
    print(msg, flush=True)


def batch_path(budget: int) -> Path:
    return STATE_DIR / f'budget_{budget}.json'


def load_batch(budget: int) -> dict:
    p = batch_path(budget)
    return json.loads(p.read_text()) if p.is_file() else {'budget': budget}


def save_batch(budget: int, state: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    state['budget'] = budget
    state['updated'] = time.strftime('%F %T')
    p = batch_path(budget)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2) + '\n')
    tmp.replace(p)


def save_global(budgets, status, extra=None) -> None:
    GLOBAL_STATE.parent.mkdir(parents=True, exist_ok=True)
    data = {'status': status, 'budgets': budgets, 'updated': time.strftime('%F %T'),
            'per_budget': {str(b): load_batch(b).get('status') for b in budgets}}
    if extra:
        data.update(extra)
    tmp = GLOBAL_STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(GLOBAL_STATE)


def run(cmd, log: Path | None = None) -> int:
    if log is None:
        return subprocess.run([str(x) for x in cmd]).returncode
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, 'a') as f:
        f.write(f"\n[{time.strftime('%F %T')}] $ {' '.join(map(str, cmd))}\n")
        f.flush()
        return subprocess.run([str(x) for x in cmd], stdout=f, stderr=subprocess.STDOUT).returncode


def preflight_ok(budgets, mode: str) -> bool:
    if mode == 'skip':
        return True
    if mode == 'auto' and PREFLIGHT.is_file():
        try:
            rep = json.loads(PREFLIGHT.read_text())
            head = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
            age = time.time() - PREFLIGHT.stat().st_mtime
            if (rep.get('PASS') and rep.get('git_head') == head and age < 24 * 3600
                    and set(rep.get('budgets', [])) >= set(budgets)):
                append(GLOBAL_LOG, 'PREFLIGHT reused (PASS, matching code HEAD)')
                return True
        except Exception:
            pass
    append(GLOBAL_LOG, 'PREFLIGHT running')
    rc = run([PY, REPO / 'tools/preflight_m1_v2.py', '--budgets', *[str(b) for b in budgets]])
    if rc:
        append(GLOBAL_LOG, f'PREFLIGHT FAILED rc={rc}')
        return False
    append(GLOBAL_LOG, 'PREFLIGHT PASS')
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--no-prompt', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--budgets', type=int, nargs='+', default=None)
    ap.add_argument('--preflight', choices=('auto', 'always', 'skip'), default='auto')
    a = ap.parse_args()
    if not a.execute and not a.dry_run:
        raise SystemExit('use --execute --resume --no-prompt')
    budgets = canonical_budgets(a.budgets)
    if a.dry_run:
        print(json.dumps({'budgets': budgets, 'units_per_budget': 30,
                          'stages_per_budget': 390,
                          'teacher_runs_per_budget': 120,
                          'student_runs_per_budget': 180,
                          'pce_pretrain_per_budget': 30,
                          'fusion_per_budget': 30,
                          'hu_target_per_budget': 30}, indent=2))
        return 0
    if STOP.exists():
        raise SystemExit('MAINTENANCE: formal queue disabled until explicit release')
    try:
        import torch
    except ImportError:
        raise SystemExit('BLOCKED: torch unavailable')
    if not torch.cuda.is_available():
        raise SystemExit('BLOCKED: torch.cuda unavailable')
    os.environ.setdefault('SSR_ASSETS', str(A))
    os.environ.setdefault('SSR_V2_NAMESPACE', str(A / 'm1_v2_final/formal'))
    if not preflight_ok(budgets, a.preflight):
        return 1
    append(GLOBAL_LOG, f'AUTONOMOUS START budgets={budgets}')
    for b in budgets:
        st = load_batch(b)
        audit_file = AUDIT_DIR / f'audit_budget_{b}.json'
        if st.get('status') == 'ACCEPTED' and audit_file.is_file():
            append(LOG_DIR / f'budget_{b}.log', 'BATCH ALREADY ACCEPTED; reuse')
            append(GLOBAL_LOG, f'budget {b} already accepted; skip')
            continue
        if STOP.exists():
            append(GLOBAL_LOG, 'STOP reappeared; abort before next budget')
            return 1
        st.update({'status': 'RUNNING_CORE', 'started': st.get('started', time.strftime('%F %T'))})
        save_batch(b, st)
        save_global(budgets, 'RUNNING', {'current_budget': b})
        append(LOG_DIR / f'budget_{b}.log', f'BATCH {b} START')
        rc = run([PY, REPO / 'tools/run_v2_formal_core.py', '--execute', '--budgets', str(b)],
                 LOG_DIR / f'budget_{b}.log')
        if rc:
            st.update({'status': 'FAILED_CORE', 'last_error': f'core rc={rc}'})
            save_batch(b, st)
            save_global(budgets, 'FAILED', {'current_budget': b})
            append(GLOBAL_LOG, f'budget {b} CORE FAILED rc={rc}')
            return rc
        st['status'] = 'CORE_DONE'
        save_batch(b, st)
        append(LOG_DIR / f'budget_{b}.log', f'BATCH {b} CORE DONE; strict audit')
        rc = run([PY, REPO / 'tools/audit_existing_v2.py', '--budgets', str(b), '--strict'],
                 LOG_DIR / f'budget_{b}.log')
        if rc:
            st.update({'status': 'FAILED_AUDIT', 'last_error': f'strict audit rc={rc}'})
            save_batch(b, st)
            save_global(budgets, 'FAILED', {'current_budget': b})
            append(GLOBAL_LOG, f'budget {b} STRICT AUDIT FAILED rc={rc}')
            return rc
        st['status'] = 'AUDITED'
        save_batch(b, st)
        append(LOG_DIR / f'budget_{b}.log', f'BATCH {b} AUDIT PASS; OOF summary')
        rc = run([PY, REPO / 'tools/summarize_budget_v2.py', '--budgets', str(b)],
                 LOG_DIR / f'budget_{b}.log')
        if rc:
            st.update({'status': 'FAILED_SUMMARY', 'last_error': f'summary rc={rc}'})
            save_batch(b, st)
            save_global(budgets, 'FAILED', {'current_budget': b})
            append(GLOBAL_LOG, f'budget {b} OOF SUMMARY FAILED rc={rc}')
            return rc
        st.update({'status': 'ACCEPTED', 'accepted_at': time.strftime('%F %T')})
        save_batch(b, st)
        save_global(budgets, 'RUNNING', {'current_budget': b})
        append(GLOBAL_LOG, f'budget {b} ACCEPTED')
    append(GLOBAL_LOG, 'ALL BUDGETS ACCEPTED; building ledger/report')
    rc = run([PY, REPO / 'tools/build_m1_v2_ledger.py', '--budgets', *[str(b) for b in budgets]],
             GLOBAL_LOG)
    if rc:
        save_global(budgets, 'COMPLETE_LEDGER_FAILED')
        return rc
    save_global(budgets, 'M1_V2_FORMAL_COMPLETE')
    append(GLOBAL_LOG, 'M1_V2_FORMAL_COMPLETE')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
