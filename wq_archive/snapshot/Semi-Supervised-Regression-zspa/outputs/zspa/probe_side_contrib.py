import json
import numpy as np
import pandas as pd
W = '/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-zspa'
m = json.load(open(f'{W}/outputs/zspa/seed0_fold0/zspa/zspa_metrics.json'))
side = pd.read_parquet(f'{W}/outputs/zspa/side_features.parquet')
cols = [c for c in side.columns if c not in ('id','split')]
s = side[side['split']=='holdout'][cols].to_numpy(float)
Wt = np.array(m['side_w_final'])  # [3,21]
contrib = s @ Wt.T
print('side col std (holdout):', np.round(s.std(0),3))
print('side weight:', np.round(Wt,4))
print('contrib std per dim:', np.round(contrib.std(0),4))
print('contrib mean per dim:', np.round(contrib.mean(0),4))
print('ctrl raw pred std:', m['raw']['pred_std'])
