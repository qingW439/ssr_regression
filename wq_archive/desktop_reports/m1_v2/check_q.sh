cd /root/autodl-tmp/rankup_project
envs/rankup/bin/python - <<'PY'
import json,numpy as np,pandas as pd
from pathlib import Path
A=Path('m1_v2_assets'); DATA=Path('data/emobank_processed')
s=json.load(open(A/'splits/A_s0_f0/split.json')); lb=pd.read_parquet(DATA/'lb500_s0/train_lb.parquet').reset_index(drop=True)
q_ids=s['query_ids']; qi=[i for i,k in enumerate(lb['id']) if k in set(q_ids)]
Yq=lb.iloc[qi][['V_norm','A_norm','D_norm']].to_numpy()
for j in range(4):
    d=np.load(A/'xfit'/f'A_s0_f0_j{j}.npz',allow_pickle=True)
    print('j',j,'hold_mae',float(np.abs(d['hold_y']-d['hold_pred']).mean()*4),
          'q_mae',float(np.abs(d['query_y']-d['query_pred']).mean()*4),
          'q_y_match',np.allclose(d['query_y'], Yq),
          'q_sd',d['query_pred'].std(0).round(3),'y_sd',Yq.std(0).round(3))
PY
