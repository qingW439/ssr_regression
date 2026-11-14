#!/bin/bash
cd /root/autodl-tmp/rankup_project
/root/autodl-tmp/rankup_project/envs/rankup/bin/python - <<'PY'
import json, statistics
BASE='/root/autodl-tmp/rankup_project'
def load(p):
    d=json.load(open(p)); m=d['metrics']
    return (d['step'], m['macro_mae_original_scale'],
            statistics.mean(m[k]['ccc'] for k in ('V','A','D')),
            statistics.mean(m[k]['r2'] for k in ('V','A','D')))
def table(name, paths):
    rows=[load(p) for p in paths]
    print(f'== {name} ==')
    for i,r in enumerate(rows):
        print(f'  s{i}: MAE={r[1]:.6f} CCC={r[2]:.4f} R2={r[3]:.4f} step={r[0]}')
    print(f'  MEAN MAE={statistics.mean(r[1] for r in rows):.6f} '
          f'CCC={statistics.mean(r[2] for r in rows):.4f} '
          f'R2={statistics.mean(r[3] for r in rows):.4f}')
    return rows
p2=table('P2', [f'{BASE}/Semi-Supervised-Regression/saved_models/vad_research/p2_control_lb500_s{s}/dev_metrics_best.json' for s in range(3)])
b1=table('B1 noARC + LA-PLC + GCF + VRRC', [
    f'{BASE}/Semi-Supervised-Regression-lcrankup/saved_models/vad_research/b1_noarc_local/dev_metrics_best.json',
    f'{BASE}/Semi-Supervised-Regression-lcrankup/saved_models/vad_research/b1_noarc_local_s1/dev_metrics_best.json',
    f'{BASE}/Semi-Supervised-Regression-lcrankup/saved_models/vad_research/b1_noarc_local_s2/dev_metrics_best.json'])
b3=table('B3 noARC + RDA + GCF + VRRC', [
    f'{BASE}/Semi-Supervised-Regression-lcrankup/saved_models/vad_research/b3_noarc_rda/dev_metrics_best.json',
    f'{BASE}/Semi-Supervised-Regression-lcrankup/saved_models/vad_research/b3_noarc_rda_s1/dev_metrics_best.json',
    f'{BASE}/Semi-Supervised-Regression-lcrankup/saved_models/vad_research/b3_noarc_rda_s2/dev_metrics_best.json'])
a1=table('A1 JACF + VRRC', [
    f'{BASE}/Semi-Supervised-Regression-acvr/saved_models/vad_research/jacf_a1_vrrc_s0/dev_metrics_best.json',
    f'{BASE}/Semi-Supervised-Regression-acvr/saved_models/vad_research/jacf_a1_vrrc_s1/dev_metrics_best.json',
    f'{BASE}/Semi-Supervised-Regression-acvr/saved_models/vad_research/jacf_a1_vrrc_s2/dev_metrics_best.json'])
print('== paired deltas (B1 - A1) ==')
for s in range(3): print(f'  s{s}: {b1[s][1]-a1[s][1]:+.6f}')
print('== paired deltas (B3 - A1) ==')
for s in range(3): print(f'  s{s}: {b3[s][1]-a1[s][1]:+.6f}')
PY
