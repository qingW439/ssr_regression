#!/usr/bin/env python3
"""Paper figures: label efficiency, paired deltas, gradient geometry, residual shrinkage."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

A = Path('/root/autodl-tmp/rankup_project')
R = A / 'm1_report'
OUT = A / 'ssr_regression/docs/figures'
OUT.mkdir(parents=True, exist_ok=True)


def load_csv(name):
    p = R / name
    return pd.read_csv(p) if p.is_file() else None


def label_eff():
    rows = []
    for budget, units_file, sum_file in ((250, 'FORMAL_LB250_UNITS.csv', 'FORMAL_LB250_SUMMARY.json'),
                                         (500, 'FORMAL_B500_UNITS.csv', 'FORMAL_B500_SUMMARY.json'),
                                         (1000, 'FORMAL_LB1000_UNITS.csv', 'FORMAL_LB1000_SUMMARY.json')):
        d = load_csv(units_file)
        if d is None or 'model' not in d:
            continue
        for model in ('H-S', 'HDT-M', 'P-CE'):
            sub = d[d.model == model]
            if len(sub):
                rows.append({'budget': budget, 'model': model, 'mae': sub.mae.mean(),
                             'std': sub.mae.std(), 'n': len(sub)})
    if not rows:
        print('no label-efficiency data yet')
        return
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for model, color, marker in (('H-S', '#555555', 'o'), ('HDT-M', '#1f77b4', 's'), ('P-CE', '#d62728', '^')):
        sub = df[df.model == model].sort_values('budget')
        if not len(sub):
            continue
        ax.errorbar(sub.budget, sub.mae, yerr=sub['std'], marker=marker, color=color,
                    capsize=4, label=model, linewidth=1.8)
    ax.set_xlabel('labeled budget'); ax.set_ylabel('Macro-MAE (OOF)')
    ax.set_xticks(sorted(df.budget.unique()))
    ax.grid(alpha=0.25); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / 'label_efficiency.png', dpi=300)
    print('wrote label_efficiency.png', df.round(6).to_dict('records'))


def mechanism():
    rows = []
    for b in (250, 500, 1000):
        p = R / f'MECH_GRAD_b{b}.csv'
        if p.is_file():
            d = pd.read_csv(p)
            rows.append({'budget': b,
                         'cos': d.grad_cos.mean(),
                         'ratio': (d.grad_u_norm / d.grad_s_norm).mean(),
                         'eff': 0.25 * (d.grad_u_norm / d.grad_s_norm).mean()})
    if len(rows) < 2:
        print('not enough grad data')
        return
    df = pd.DataFrame(rows)
    fig, ax1 = plt.subplots(figsize=(5.6, 3.8))
    ax1.plot(df.budget, df.cos, marker='o', color='#1f77b4', label='cos(grad_s, grad_u)')
    ax1.plot(df.budget, df.eff, marker='s', color='#d62728', label='λ·‖grad_u‖/‖grad_s‖')
    ax1.set_xticks(df.budget); ax1.set_ylim(0, 1)
    ax1.set_xlabel('labeled budget'); ax1.grid(alpha=0.25); ax1.legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / 'gradient_geometry.png', dpi=300)
    print('wrote gradient_geometry.png')


if __name__ == '__main__':
    label_eff()
    mechanism()
