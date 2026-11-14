cd /root/autodl-tmp/rankup_project
echo '== v2 causal assets =='
find . -maxdepth 3 -type d \( -iname '*causal*v2*' -o -iname '*p0p1p2*v2*' \) | head -20
find . -maxdepth 3 -name 'result.json' | xargs grep -l '"arm": "P2"' 2>/dev/null | head -20
echo '== root json listing =='
ls -la *V2* *v2* 2>/dev/null | head -30
echo '== M1_ARC_ROOT_CAUSE_V2_RESULTS =='
head -60 M1_ARC_ROOT_CAUSE_V2_RESULTS.json 2>/dev/null
echo '== diagnostic id audit =='
envs/rankup/bin/python - <<'PY'
import json, numpy as np, pandas as pd
from pathlib import Path
ROOT=Path('/root/autodl-tmp/rankup_project'); DATA=ROOT/'data/emobank_processed'; AV=ROOT/'Semi-Supervised-Regression-avrrc/outputs'
def split_320_80(y, seed=20261111):
    rng=np.random.default_rng(seed); q=pd.qcut(y[:,0],4,labels=False,duplicates='drop'); tr=[];va=[]
    for k in np.unique(q):
        idx=np.where(q==k)[0]; rng.shuffle(idx); n_va=max(1,int(round(len(idx)*0.2)))
        va.extend(idx[:n_va].tolist()); tr.extend(idx[n_va:].tolist())
    while len(va)>80: tr.append(va.pop())
    while len(va)<80: va.append(tr.pop())
    return np.array(tr),np.array(va)
dev=pd.read_parquet(DATA/'dev_gold.parquet'); dev_ids=set(dev['id'])
for s in (0,1):
    lb=pd.read_parquet(DATA/f'lb500_s{s}/train_lb.parquet')
    man=json.loads((AV/('p0' if s==0 else f'p0_s{s}')/'fold_manifest.json').read_text())
    for f in (0,1):
        hold=set(man['fold_ids'][str(f)]); outer=lb[~lb['id'].isin(hold)].reset_index(drop=True)
        itr,iva=split_320_80(outer[['V_norm','A_norm','D_norm']].to_numpy())
        q=set(outer.iloc[iva]['id'])
        print('s',s,'f',f,'outer',len(outer),'diag',len(q),'diag∩hold',len(q&hold),'diag∩dev',len(q&dev_ids),
              'diag∩outer',len(q&set(outer['id'])))
PY
