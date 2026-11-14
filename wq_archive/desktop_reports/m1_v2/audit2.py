import json
from pathlib import Path
import pandas as pd, numpy as np
ROOT=Path('/root/autodl-tmp/rankup_project'); DATA=ROOT/'data/emobank_processed'; AV=ROOT/'Semi-Supervised-Regression-avrrc/outputs'
sets=[]; texts={}
for s in (0,1,2):
    u=pd.read_parquet(DATA/f'lb500_s{s}/train_ulb.parquet')
    print('ulb seed',s,len(u),u.id.nunique(),u.text.nunique())
    sets.append(set(u.id)); texts.update(dict(zip(u.id,u.text)))
pool=sorted(set.intersection(*sets))
print('intersection ids',len(pool),'unique texts',len(set(texts[i] for i in pool)))
# dup groups
from collections import Counter
c=Counter(texts[i] for i in pool)
print('dup texts',sum(1 for v in c.values() if v>1),'max repeat',max(c.values()))
# overlap with dev and each fold holdout
dev=pd.read_parquet(DATA/'dev_gold.parquet')
print('dev',len(dev),'dev id overlap pool',len(set(dev.id)&set(pool)),'dev text overlap pool',len(set(dev.text)&set(texts[i] for i in pool)))
for s in (0,1,2):
    man=json.loads((AV/('p0' if s==0 else f'p0_s{s}')/'fold_manifest.json').read_text())
    for f in range(5):
        h=set(man['fold_ids'][str(f)])
        print('seed',s,'fold',f,'pool id overlap holdout',len(h&set(pool)))
# test?
for p in DATA.rglob('*test*'):
    print('TEST FILE',p)
# isolated pool
for p in ROOT.rglob('train_ulb_iso.parquet'):
    d=pd.read_parquet(p); print('ISO',p,len(d),d.columns.tolist())
