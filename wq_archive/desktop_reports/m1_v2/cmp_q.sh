cd /root/autodl-tmp/rankup_project
envs/rankup/bin/python - <<'PY'
import json,numpy as np
s=json.load(open('m1_v2_assets/splits/A_s0_f0/split.json'))
d=np.load('m1_v2_assets/xfit/A_s0_f0_j0.npz',allow_pickle=True)
print(len(s['query_ids']),len(d['query_ids']))
print(s['query_ids'][:6])
print(list(d['query_ids'][:6]))
print('equal', list(d['query_ids'])==s['query_ids'])
PY
