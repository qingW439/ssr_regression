#!/usr/bin/env python3
"""Final, acceptance-gated unified result reader for the paper tables.

Reuses ``tools/external_results.py`` primitives (``unit_dir``,
``metrics_from_df``) but fixes the known weaknesses of ``seed_summary``:

* only units that pass acceptance are counted: ``result.json`` with a non-empty
  ``metrics`` block, exact gold-identity match of the OOF ``id`` set against
  ``BudgetProtocol.outer_hold_ids()``, and ``steps == 3200`` whenever a step
  count is recorded;
* adds the four matched unified-encoder models and reports both the 3200-step
  base and the post-readout result (internal models also expose both);
* a ``(model, budget)`` only enters a summary when all 3 seeds x 5 folds pass;
* reports macro AND per-dimension V/A/D Mean +- Std (ddof=1);
* never stamps the current global manifest onto historical units.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
REPO = A / 'ssr_clean'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'src/hdtm'))
sys.path.insert(0, str(REPO / 'tools'))
from budget_protocol import BudgetProtocol  # noqa: E402
import external_results as ER  # noqa: E402

DIMS = ('V', 'A', 'D')
BUDGETS = (250, 500, 1000)
SEEDS = (0, 1, 2)
FOLDS = range(5)
MACRO_KEYS = ('mae', 'ccc', 'pearson', 'srcc', 'r2')
PERDIM_KEYS = ('mae', 'ccc', 'pearson', 'srcc', 'r2')

INTERNAL = list(ER.INTERNAL)
EXTERNAL = list(ER.EXTERNAL)
MATCHED = [('supervised_mlp', 'Supervised-MLP'), ('mean_teacher', 'Mean Teacher'),
           ('rankup_rda_uvr', 'RankUp+RDA-UVR'), ('rcus_uvr', 'SSR-RCUS-UVR')]
MATCHED_KEYS = {k for k, _ in MATCHED}


def unit_dir(key, budget, seed, fold):
    if key in MATCHED_KEYS:
        return A / 'matched' / 'formal' / f'lb{budget}' / key / f'{key}_b{budget}_s{seed}_f{fold}'
    return ER.unit_dir(key, budget, seed, fold)


def load_unit_raw(key, budget, seed, fold):
    d = unit_dir(key, budget, seed, fold)
    o = d / 'oof_predictions.parquet'
    r = d / 'result.json'
    if not o.is_file():
        return None
    df = pd.read_parquet(o)
    df['id'] = df['id'].astype(str)
    rep = json.loads(r.read_text()) if r.is_file() else {}
    return {'df': df, 'result': rep, 'dir': d}


def accept(key, budget, seed, fold, u):
    """Acceptance gate: non-empty metrics, steps==3200 when recorded, exact gold identity."""
    rep = u['result']
    df = u['df']
    m = rep.get('metrics') or {}
    if not isinstance(m, dict) or len(m) == 0:
        return False, 'no metrics'
    steps = rep.get('steps')
    if isinstance(steps, dict):
        if not (len(steps) == 3 and all(int(v) == 3200 for v in steps.values())):
            return False, 'steps-dict'
    elif steps is not None and int(steps) != 3200:
        return False, f'steps {steps}'
    for c in ('id', 'y_V', 'y_A', 'y_D'):
        if c not in df.columns:
            return False, f'missing {c}'
    if not any(c in df.columns for c in ('raw_V', 'p_V', 'base_V')):
        return False, 'no prediction columns'
    hold = set(BudgetProtocol(budget, seed, fold).outer_hold_ids())
    if set(df['id']) != hold:
        return False, 'gold id mismatch'
    return True, 'ok'


def _frame(df, which):
    if which == 'base':
        if not all(c in df.columns for c in ('base_V', 'base_A', 'base_D')):
            return None
        d2 = df.rename(columns={'base_V': 'p_V', 'base_A': 'p_A', 'base_D': 'p_D'})
    elif 'raw_V' in df.columns:
        d2 = df.rename(columns={'raw_V': 'p_V', 'raw_A': 'p_A', 'raw_D': 'p_D'})
    elif 'p_V' in df.columns:
        d2 = df
    else:
        return None
    need = ['id', 'y_V', 'y_A', 'y_D', 'p_V', 'p_A', 'p_D']
    if any(c not in d2.columns for c in need):
        return None
    return d2[need].copy()


def seed_metrics(key, budget, seed, which='final'):
    frames = []
    for f in FOLDS:
        u = load_unit_raw(key, budget, seed, f)
        if u is None:
            return None
        ok, _ = accept(key, budget, seed, f, u)
        if not ok:
            return None
        fr = _frame(u['df'], which)
        if fr is None:
            return None
        frames.append(fr)
    if len(frames) != 5:
        return None
    m = ER.metrics_from_df(pd.concat(frames, ignore_index=True))
    return m['macro'], m['per_dim']


def summarize(model_list, family, which='final'):
    rows = []
    for key, name in model_list:
        for b in BUDGETS:
            macros, perdims = [], []
            ok = True
            for s in SEEDS:
                r = seed_metrics(key, b, s, which)
                if r is None:
                    ok = False
                    break
                macros.append(r[0])
                perdims.append(r[1])
            if not ok or len(macros) != 3:
                continue
            rec = {'model': key, 'name': name, 'family': family, 'budget': b, 'which': which, 'n_seeds': 3}
            for k in MACRO_KEYS:
                vals = [m[k] for m in macros]
                rec[f'macro_{k}_mean'] = float(np.mean(vals))
                rec[f'macro_{k}_sd'] = float(np.std(vals, ddof=1))
            for d in DIMS:
                for k in PERDIM_KEYS:
                    vals = [p[d][k] for p in perdims]
                    rec[f'{d}_{k}_mean'] = float(np.mean(vals))
                    rec[f'{d}_{k}_sd'] = float(np.std(vals, ddof=1))
            rows.append(rec)
    return rows


def acceptance_records():
    all_models = [(k, 'internal', BUDGETS) for k, _ in INTERNAL] + \
                 [(k, 'external', BUDGETS) for k, _ in EXTERNAL] + \
                 [(k, 'matched', (500,)) for k, _ in MATCHED]
    recs = []
    for key, family, budgets in all_models:
        for b in budgets:
            for s in SEEDS:
                for f in FOLDS:
                    u = load_unit_raw(key, b, s, f)
                    if u is None:
                        recs.append({'model': key, 'family': family, 'budget': b, 'seed': s, 'fold': f,
                                     'exists': False, 'accepted': False, 'reason': 'missing'})
                        continue
                    ok, why = accept(key, b, s, f, u)
                    recs.append({'model': key, 'family': family, 'budget': b, 'seed': s, 'fold': f,
                                 'exists': True, 'accepted': bool(ok), 'reason': why})
    return recs


def main():
    OUT = A / 'matched' / 'reports'
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    rows += summarize(INTERNAL, 'internal', 'final')
    rows += summarize(INTERNAL, 'internal', 'base')
    rows += summarize(EXTERNAL, 'external', 'final')
    rows += summarize(MATCHED, 'matched', 'final')
    rows += summarize(MATCHED, 'matched', 'base')
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'final_summary.csv', index=False)

    acc = acceptance_records()
    (OUT / 'acceptance.json').write_text(json.dumps(acc, indent=2))
    pd.DataFrame(acc).to_csv(OUT / 'acceptance.csv', index=False)

    t1 = df[(df.budget == 500) & (df['which'] == 'final') &
            (df.model.isin({'supervised_mlp', 'mean_teacher', 'rankup_rda_uvr', 'rcus_uvr', 'hs', 'hdtm'}))]
    t1.to_csv(OUT / 'final_table1_500.csv', index=False)

    t2 = df[(df['which'] == 'final') &
            (df.model.isin({'roberta_vad', 'aan', 'rankup', 'rankup_rda', 'hpl', 'rcus', 'hs', 'hdtm'}))]
    t2.to_csv(OUT / 'final_table2_external.csv', index=False)

    t3 = df[(df['which'] == 'final') & (df.family == 'internal')]
    t3.to_csv(OUT / 'final_table3_ablation.csv', index=False)

    print(json.dumps({'summary_rows': len(df),
                      'accepted_units': sum(1 for r in acc if r['accepted']),
                      'total_units': len(acc)}, indent=1))
    if len(df):
        print(df[['model', 'budget', 'which', 'macro_mae_mean', 'macro_mae_sd', 'macro_ccc_mean']].to_string(index=False))


if __name__ == '__main__':
    main()
