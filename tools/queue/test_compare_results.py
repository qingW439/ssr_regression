#!/usr/bin/env python3
"""Verify Base/Readout/Delta tables from saved OOF without modifying assets."""
import tempfile
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import compare_results as c

with tempfile.TemporaryDirectory() as td:
    c.main(td)
    base = pd.read_csv(Path(td) / 'main_comparison_base.csv')
    final = pd.read_csv(Path(td) / 'main_comparison.csv')
    delta = pd.read_csv(Path(td) / 'main_comparison_delta.csv')
    row = lambda df: df[(df.model == 'hdtm') & (df.budget == 250)].iloc[0]
    b, f, d = map(row, (base, final, delta))
    keys = ['mae', 'ccc', 'pearson', 'srcc', 'r2']
    for k in keys:
        for prefix in ['', 'V_', 'A_', 'D_']:
            col = f'{prefix}{k}_mean'
            assert np.isfinite([b[col], f[col], d[col]]).all(), col
            assert abs((f[col] - b[col]) - d[col]) < 1e-9, col
    m, why = c.seed_metrics('hdtm', 'internal', 250, 0, 'base')
    assert why == 'ok' and m[0]['mae'] > 0
    print('PASS_base_readout_delta_columns_and_values')
