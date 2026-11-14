import json, glob, os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path('/root/autodl-tmp/rankup_project')
DATA = ROOT/'data/emobank_processed'
AV = ROOT/'Semi-Supervised-Regression-avrrc/outputs'
R = ROOT/'Semi-Supervised-Regression-rankup-m1'

# 1. labels
lb = pd.read_parquet(DATA/'lb500_s0/train_lb.parquet')
print('LB columns', lb.columns.tolist())
print('LB shape', lb.shape, 'dups', lb.id.duplicated().sum())
print('orig range', lb[['V','A','D']].min().tolist(), lb[['V','A','D']].max().tolist())
print('norm range', lb[['V_norm','A_norm','D_norm']].min().tolist(), lb[['V_norm','A_norm','D_norm']].max().tolist())

# 2. manifests
for s in (0,1,2):
    mpath = AV/('p0' if s==0 else f'p0_s{s}')/'fold_manifest.json'
    man = json.loads(mpath.read_text())
    print('manifest seed', s, list(man.keys()))
    print(' fold sizes', [len(man['fold_ids'][str(f)]) for f in range(5)])
    ids = [i for f in range(5) for i in man['fold_ids'][str(f)]]
    print(' unique', len(set(ids)), 'n', len(ids))

# 3. OOF baseline per method
foldcsv = pd.read_csv(ROOT/'m1_baseline_results/M1_BASELINE_FOLD_RESULTS.csv')
print('FOLD CSV methods', foldcsv.method.unique(), 'rows', len(foldcsv))

def unit_dir(method, seed, fold):
    if method == 'S':
        return R/f'outputs/rankup_m1/off_b2_seed{seed}_fold{fold}'
    if method == 'R':
        return R/f'outputs/rankup_m1_v2/off_b3v2_seed{seed}_fold{fold}'
    if method == 'R_full':
        return R/f'outputs/rankup_m1_v2/off_b3rdav2_seed{seed}_fold{fold}'

def metrics(Y, P):
    per = {}
    for i, d in enumerate('VAD'):
        y, x = Y[:, i], P[:, i]
        per[d] = {
            'mae': float(np.abs(x-y).mean()*4),
            'ccc': float(2*((x-x.mean())*(y-y.mean())).mean()/(x.var()+y.var()+(x.mean()-y.mean())**2+1e-12)),
            'r2': float(1-((y-x)**2).sum()/((y-y.mean())**2).sum()),
            'sd_ratio': float(x.std()/(y.std()+1e-12)),
        }
    return {'mae': float(np.mean([v['mae'] for v in per.values()])),
            'ccc': float(np.mean([v['ccc'] for v in per.values()])),
            'per': per}

for method in ('S','R','R_full'):
    rows=[]
    for seed in (0,1,2):
        for fold in range(5):
            p = unit_dir(method,seed,fold)/'sup96/oof_predictions.parquet'
            d = pd.read_parquet(p)
            y = d[['y_V','y_A','y_D']].to_numpy(); raw = d[['raw_V','raw_A','raw_D']].to_numpy()
            mm = metrics(y, raw)
            rows.append({'seed':seed,'fold':fold,'mae':mm['mae'],'ccc':mm['ccc']})
    df=pd.DataFrame(rows)
    print(method, 'n',len(df), 'mean',df.mae.mean(), 'seeds', df.groupby('seed').mae.mean().round(6).to_dict())
    merged=[]
    for seed in (0,1,2):
        yy=[];pp=[]
        for fold in range(5):
            d=pd.read_parquet(unit_dir(method,seed,fold)/'sup96/oof_predictions.parquet')
            yy.append(d[['y_V','y_A','y_D']].to_numpy()); pp.append(d[['raw_V','raw_A','raw_D']].to_numpy())
        merged.append(metrics(np.concatenate(yy),np.concatenate(pp))['mae'])
    print('   merged OOF by seed', [round(x,6) for x in merged], 'mean', round(float(np.mean(merged)),6))
