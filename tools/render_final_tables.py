#!/usr/bin/env python3
"""Render the final paper tables (Markdown) from matched/reports/*.csv.

Run after the 60-unit queue finishes and tools/matched_results.py has been re-run.
"""
from pathlib import Path

import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
R = A / 'matched' / 'reports'


def fmt(m, s, nd=4):
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def md(df):
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def table_macro(df, models, budgets, which='final'):
    rows = []
    for b in budgets:
        for key in models:
            q = df[(df.model == key) & (df.budget == b) & (df['which'] == which)]
            if len(q) == 0:
                continue
            r = q.iloc[0]
            rows.append({
                'Method': r['name'], 'Budget': b,
                'MAE': fmt(r['macro_mae_mean'], r['macro_mae_sd']),
                'CCC': fmt(r['macro_ccc_mean'], r['macro_ccc_sd']),
                'Pearson': fmt(r['macro_pearson_mean'], r['macro_pearson_sd']),
                'SRCC': fmt(r['macro_srcc_mean'], r['macro_srcc_sd']),
                'R2': fmt(r['macro_r2_mean'], r['macro_r2_sd']),
            })
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(R / 'final_summary.csv')
    acc = pd.read_json(R / 'acceptance.json')
    lines = ['# FINAL_RESULTS\n', f"Accepted units: {int(acc.accepted.sum())} / {len(acc)}\n"]

    lines.append('## Table 1 - 500-label unified-encoder comparison (post-readout, 3-seed Mean+-Std)\n')
    m1 = ['supervised_mlp', 'mean_teacher', 'rankup_rda_uvr', 'rcus_uvr', 'hs', 'hdtm']
    lines.append(md(table_macro(df, m1, [500], 'final')))

    lines.append('\n## Table 1b - same models at 3200-step base (pre-readout)\n')
    lines.append(md(table_macro(df, m1, [500], 'base')))

    lines.append('\n## Table 2 - original-architecture external system, 3 budgets (MAE)\n')
    m2 = ['roberta_vad', 'aan', 'rankup', 'rankup_rda', 'hpl', 'rcus', 'hs', 'hdtm']
    lines.append(md(table_macro(df, m2, [250, 500, 1000], 'final')))

    lines.append('\n## Table 3 - HDT-M ablation, 3 budgets (MAE)\n')
    m3 = ['hs', 'hu', 'ths', 'hdtd', 'hdtm']
    lines.append(md(table_macro(df, m3, [250, 500, 1000], 'final')))

    (R / 'FINAL_RESULTS.md').write_text('\n'.join(lines) + '\n')
    print('wrote', R / 'FINAL_RESULTS.md')


if __name__ == '__main__':
    main()
