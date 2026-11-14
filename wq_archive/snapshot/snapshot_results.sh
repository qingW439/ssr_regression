#!/bin/bash
set -e
WT=$1
cd "$WT"
/root/autodl-tmp/rankup_project/envs/rankup/bin/python - <<'PY'
import csv, glob, json, os, statistics

out_dir = 'repro_records/vadswap_20261029'
os.makedirs(out_dir, exist_ok=True)
rows = []
for p in sorted(glob.glob('saved_models/vad_research/*/dev_metrics_best.json')):
    d = json.load(open(p))
    m = d['metrics']
    name = os.path.basename(os.path.dirname(p))
    row = {'run': name, 'best_step': d.get('step', ''),
           'macro_mae': m['macro_mae_original_scale'],
           'macro_ccc': statistics.mean(m[k]['ccc'] for k in ('V','A','D')),
           'macro_r2': statistics.mean(m[k]['r2'] for k in ('V','A','D'))}
    for k in ('V','A','D'):
        row[f'{k}_mae'] = m[k]['mae']
        row[f'{k}_ccc'] = m[k]['ccc']
        row[f'{k}_r2'] = m[k]['r2']
    rows.append(row)
rows.sort(key=lambda r: r['macro_mae'])
fields = list(rows[0].keys()) if rows else ['run']
with open(os.path.join(out_dir, 'metrics_summary.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader(); w.writerows(rows)
print(f'wrote {len(rows)} rows to {out_dir}/metrics_summary.csv')
PY
ls -la repro_records/vadswap_20261029/
