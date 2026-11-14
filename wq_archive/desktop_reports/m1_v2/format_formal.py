#!/usr/bin/env python3
"""Format the formal aggregate JSON into report tables."""
import json, sys
from pathlib import Path

p = Path(sys.argv[1] if len(sys.argv) > 1 else 'work/m1_v2/formal.json')
d = json.loads(p.read_text())
arms = ['R', 'off', 'raw', 'direct', 'graph']
seeds = [0, 1, 2]

print('## Per-seed merged OOF')
header = '| Arm | ' + ' | '.join(f'seed {s}' for s in seeds) + ' | mean | SD |'
print(header)
print('|---|' + '---:|' * (len(seeds) + 2))
for arm in arms:
    vals = []
    for s in seeds:
        k = f'{arm}_s{s}'
        if k in d['merged']:
            vals.append(d['merged'][k]['mae'])
    if not vals:
        continue
    mean = sum(vals) / len(vals)
    sd = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
    print(f'| {arm} | ' + ' | '.join(f'{v:.6f}' for v in vals) + f' | **{mean:.6f}** | {sd:.6f} |')

print('\n## Secondary metrics (mean over seeds)')
print('| Arm | CCC | R2 | SD ratio | mid MAE | tail MAE | V | A | D |')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for arm in arms:
    keys = [f'{arm}_s{s}' for s in seeds if f'{arm}_s{s}' in d['merged']]
    if not keys:
        continue
    def avg(field):
        return sum(d['merged'][k][field] for k in keys) / len(keys)
    pd_ = {dim: sum(d['merged'][k]['per_dim'][dim]['mae'] for k in keys) / len(keys) for dim in 'VAD'}
    print(f'| {arm} | {avg("ccc"):.4f} | {avg("r2"):.4f} | {avg("sd_ratio"):.3f} | {avg("mid_mae"):.6f} | {avg("tail_mae"):.6f} | '
          f'{pd_["V"]:.6f} | {pd_["A"]:.6f} | {pd_["D"]:.6f} |')

print('\n## Paired deltas')
for ref in ('R', 'off'):
    print(f'### vs {ref} (negative = arm better)')
    print('| Arm | ' + ' | '.join(f's{s}' for s in seeds) + ' | mean |')
    print('|---|' + '---:|' * (len(seeds) + 1))
    for arm in arms:
        if arm == ref:
            continue
        vals = []
        for s in seeds:
            k = f'{arm}_vs_{ref}_s{s}'
            if k in d['paired']:
                vals.append(d['paired'][k]['delta'])
        if vals:
            print(f'| {arm} | ' + ' | '.join(f'{v:+.6f}' for v in vals) + f' | {sum(vals)/len(vals):+.6f} |')

print('\n## Paired wins vs off (per-ID)')
for arm in arms:
    vals = [d['paired'][f'{arm}_vs_off_s{s}'] for s in seeds if f'{arm}_vs_off_s{s}' in d['paired']]
    if vals:
        print(f'{arm}: ' + ', '.join(f"s{v['n'] and [k for k in d['paired'] if d['paired'][k] is v][0][-1]}: {v['wins']}/{v['n']}" for v in vals))
