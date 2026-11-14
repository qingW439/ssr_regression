cd /root/autodl-tmp/rankup_project
envs/rankup/bin/python - <<'PY'
import pandas as pd, numpy as np
from pathlib import Path
DATA=Path('data/emobank_processed')
u=pd.read_parquet(DATA/'lb500_s0/train_ulb.parquet')
uids=set(np.load('m1_v2_assets/u_ids.npy',allow_pickle=True))
u=u[u.id.isin(uids)]
for s in (0,1,2):
    lb=pd.read_parquet(DATA/f'lb500_s{s}/train_lb.parquet')
    ov=set(u.text)&set(lb.text)
    print('seed',s,'U texts matching a label text:',len(ov),'U rows:',int(u.text.isin(ov).sum()))
    if s==0:
        print('examples',list(ov)[:3])
PY
