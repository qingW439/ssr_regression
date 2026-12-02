#!/usr/bin/env python3
"""Strict, budget-scoped audit of every formal V2 artifact.

The audit never deletes or mutates an artifact.  A stage is VALID only when its
real status checker passes against the frozen protocol and upstream hashes.  A
batch is accepted only when *all* 30 units x 13 stages are present and VALID
(``--strict``).  Quarantined historical artifacts are reported separately and
never counted as formal completeness.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

A = Path('/root/autodl-tmp/rankup_project')
REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault('SSR_V2_NAMESPACE', str(A / 'm1_v2_final/formal'))
sys.path[:0] = [str(REPO), str(REPO / 'src/hdtm'), str(REPO / 'tools')]
from budget_protocol import BudgetProtocol  # noqa: E402
from lb250_status import (  # noqa: E402
    check_fused, check_hu_target, check_pce, check_run, check_teacher,
)

CANONICAL_BUDGETS = (500, 250, 1000)
ARMS = ('hs', 'hdtm', 'hdtd', 'hu', 'pce', 'rankup3d')
STAGES_PER_UNIT = 4 + 1 + 1 + 1 + len(ARMS)  # 13
UNITS_PER_BUDGET = 3 * 5 * 2  # seed x fold x init = 30
OUT_DIR = A / 'm1_v2_final/audits'
COMBINED = A / 'm1_v2_final/EXISTING_ARTIFACTS_AUDIT.json'


def canonical_budgets(values):
    if not values:
        return list(CANONICAL_BUDGETS)
    unknown = sorted(set(values) - set(CANONICAL_BUDGETS))
    if unknown:
        raise SystemExit(f'unsupported budgets: {unknown}; expected {CANONICAL_BUDGETS}')
    # Frozen execution order is always 500 -> 250 -> 1000.
    return [b for b in CANONICAL_BUDGETS if b in set(values)]


def stage_specs(P):
    specs = []
    for j in range(4):
        specs.append((f'teacher{j}', P.teacher_path(j), lambda j=j: check_teacher(P, j)))
    specs.append(('fused', P.fused_path(), lambda: check_fused(P)))
    specs.append(('hu_target', P.hu_target_path, lambda: check_hu_target(P)))
    specs.append(('pce_pretrain', P.pretrain_path('pce'), lambda: check_pce(P)))
    for arm in ARMS:
        specs.append((arm, P.student_dir(arm) / 'result.json',
                      lambda arm=arm: check_run(P, arm)))
    return specs


def audit_budget(budget: int, *, quiet: bool = False) -> dict:
    records = {'valid': [], 'invalid': [], 'missing': []}
    units = []
    stage_counter = Counter()
    for seed in range(3):
        for fold in range(5):
            for init in ('raw', 'uvr_v2'):
                P = BudgetProtocol(budget, seed, fold, protocol='v2', init=init, target='gauss')
                tag = f'lb{budget}_s{seed}_f{fold}_{init}'
                unit_valid = 0
                for stage, marker, check in stage_specs(P):
                    rec = {'unit': tag, 'budget': budget, 'seed': seed, 'fold': fold,
                           'init': init, 'stage': stage, 'path': str(marker),
                           'checked_at': time.strftime('%F %T')}
                    if not marker.exists():
                        records['missing'].append(rec)
                        continue
                    try:
                        issues = check()
                    except BaseException as exc:  # corrupt artifact must be INVALID, not crash audit
                        issues = [f'{type(exc).__name__}: {exc}']
                    rec['issues'] = issues
                    if issues:
                        records['invalid'].append(rec)
                    else:
                        records['valid'].append(rec)
                        unit_valid += 1
                        stage_counter[stage] += 1
                units.append({'unit': tag, 'valid_stages': unit_valid,
                              'expected_stages': STAGES_PER_UNIT,
                              'complete': unit_valid == STAGES_PER_UNIT})
    quarantined = []
    quarantine = A / 'm1_v2_final/formal/quarantine'
    if quarantine.exists():
        for p in sorted(quarantine.rglob('result.json')):
            rec = {'path': str(p), 'status': 'REQUIRES_RERUN'}
            try:
                meta = json.loads(p.read_text()).get('meta', {})
                rec.update({k: meta.get(k) for k in ('budget', 'seed', 'fold', 'init_kind', 'target')})
            except Exception as exc:
                rec['read_error'] = str(exc)
            quarantined.append(rec)
    summary = {k: len(v) for k, v in records.items()}
    units_complete = sum(1 for u in units if u['complete'])
    summary.update({
        'budget': budget,
        'expected': UNITS_PER_BUDGET * STAGES_PER_UNIT,
        'expected_units': UNITS_PER_BUDGET,
        'units_complete': units_complete,
        'units_incomplete': [u['unit'] for u in units if not u['complete']],
        'quarantined': len(quarantined),
        'by_valid_stage': dict(stage_counter),
        'stages_valid': sum(stage_counter.values()),
        'strict_pass': (not records['missing'] and not records['invalid']
                        and summary['units_complete'] == UNITS_PER_BUDGET),
        'reusable_runs': [x['unit'] + '/' + x['stage'] for x in records['valid'] if x['stage'] in ARMS],
    })
    result = {'summary': summary, 'units': units, **records, 'quarantined_records': quarantined}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f'audit_budget_{budget}.json'
    out.write_text(json.dumps(result, indent=2) + '\n')
    if not quiet:
        print(json.dumps({'budget': budget, **{k: summary[k] for k in (
            'expected', 'valid', 'invalid', 'missing', 'units_complete',
            'quarantined', 'strict_pass')},
            'by_valid_stage': summary['by_valid_stage'],
            'incomplete': summary['units_incomplete'][:8],
            'invalid_detail': records['invalid'][:5]}, indent=2))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--budgets', type=int, nargs='+', default=None,
                    help='budgets to audit (default: 500 250 1000 in frozen order)')
    ap.add_argument('--strict', action='store_true',
                    help='fail when any expected stage is missing/invalid or any unit incomplete')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()
    budgets = canonical_budgets(a.budgets)
    per_budget = {}
    combined = {'valid': [], 'invalid': [], 'missing': [], 'quarantined': []}
    for b in budgets:
        res = audit_budget(b, quiet=a.quiet)
        per_budget[str(b)] = res['summary']
        for key in combined:
            if key == 'quarantined':
                continue
            combined[key].extend(res[key])
        combined['quarantined'].extend(res['quarantined_records'])
    totals = {k: len(v) for k, v in combined.items()}
    totals['expected'] = len(budgets) * UNITS_PER_BUDGET * STAGES_PER_UNIT
    totals['expected_units'] = len(budgets) * UNITS_PER_BUDGET
    totals['units_complete'] = sum(x['units_complete'] for x in per_budget.values())
    totals['budgets'] = budgets
    totals['per_budget'] = per_budget
    totals['strict_pass'] = all(x['strict_pass'] for x in per_budget.values())
    combined['summary'] = totals
    COMBINED.parent.mkdir(parents=True, exist_ok=True)
    COMBINED.write_text(json.dumps(combined, indent=2) + '\n')
    print(json.dumps({k: totals[k] for k in (
        'expected', 'valid', 'invalid', 'missing', 'units_complete',
        'expected_units', 'budgets', 'strict_pass')}, indent=2))
    failed = bool(combined['invalid'])
    if a.strict:
        failed = failed or bool(combined['missing']) or not totals['strict_pass']
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
