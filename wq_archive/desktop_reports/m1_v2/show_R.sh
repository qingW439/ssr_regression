cd /root/autodl-tmp/rankup_project
envs/rankup/bin/python - <<'PY'
import pandas as pd
d=pd.read_csv('m1_baseline_results/M1_BASELINE_FOLD_RESULTS.csv')
r=d[d.method=='R'].pivot(index='fold',columns='seed',values='macro_mae')
print(r.round(6).to_string())
print('mean per fold', r.mean(1).round(6).tolist())
print('mean per seed', r.mean(0).round(6).to_dict())
PY
