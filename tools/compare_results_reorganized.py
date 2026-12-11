#!/usr/bin/env python3
"""Aggregate the frozen EmoBank results from the logical 01_EmoBank tree."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/root/autodl-tmp/rankup_project')
SRC = ROOT/'ssr_compare/tools/compare_results.py'
spec = importlib.util.spec_from_file_location('legacy_compare_module', SRC)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
E = ROOT/'01_EmoBank'
OUT = E/'results'
MAIN = [
    ('supervised_mlp','Supervised-MLP','main'),
    ('aan','AAN','main'),
    ('mean_teacher','Mean Teacher','main'),
    ('rankup_rda_uvr','RankUp+RDA-UVR','main'),
    ('hpl_uvr','HPL-UVR','main'),
    ('ssr_rcus_uvr','SSR-RCUS-UVR','main'),
    ('hs','H-S','main'),
    ('hdtm','HDT-M','main'),
]
MECHANISM = [
    ('hs','H-S','main'), ('hu','H-U','ablation'),
    ('ths','T-HS','ablation'), ('hdtd','HDT-D','ablation'),
    ('hdtm','HDT-M','main'),
]
EXTENSION = [('pce','P-CE','extension')]

def logical_unit(key, group, b, s, f):
    return E/'experiments'/group/key/f'lb{b}'/f'seed{s}'/f'fold{f}'

def aggregate(models, stem):
    m.MODELS = models
    final, gaps = m.summarize('final')
    base, gaps_base = m.summarize('base')
    expected = len(models)*3
    if len(final) != expected or gaps:
        raise RuntimeError(f'{stem}: {len(final)}/{expected} final rows; gaps={gaps}')
    pd.DataFrame(final).to_csv(OUT/f'{stem}.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(base).to_csv(OUT/f'{stem}_base.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(gaps_base).to_csv(OUT/f'{stem}_base_gaps.csv',index=False,encoding='utf-8-sig')
    return final, base, gaps_base

def main():
    m.unit_dir = logical_unit
    OUT.mkdir(parents=True, exist_ok=True)
    main_rows, main_base, main_gaps = aggregate(MAIN,'main_eight_250_500_1000')
    mechanism, _, _ = aggregate(MECHANISM,'mechanism_five_250_500_1000')
    extension, _, _ = aggregate(EXTENSION,'pce_extension_250_500_1000')
    before = pd.read_csv(ROOT/'matched/reports/main_comparison.csv')
    now = pd.DataFrame(main_rows)
    keys = ('name','budget')
    prior = before.set_index(list(keys))
    current = now.set_index(list(keys))
    diffs = {}
    for idx,row in current.iterrows():
        for field in ('mae_mean','ccc_mean','pearson_mean','srcc_mean','r2_mean'):
            a,b = float(row[field]),float(prior.loc[idx,field])
            if not np.isclose(a,b,atol=1e-12,rtol=0):
                diffs[f'{idx}:{field}'] = [a,b]
    if diffs:
        raise RuntimeError(f'comparison changed: {diffs}')
    report = {'main_rows':len(main_rows),'mechanism_rows':len(mechanism),
              'extension_rows':len(extension),'main_matches_prior':True,
              'main_contains_srv':False,'base_rows':len(main_base),
              'base_gaps':main_gaps,'source':'01_EmoBank/experiments'}
    (OUT/'REORGANIZED_RESULT_VALIDATION.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k != 'base_gaps'},indent=2))

if __name__ == '__main__':
    main()
