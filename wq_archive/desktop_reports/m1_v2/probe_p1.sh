cd /root/autodl-tmp/rankup_project
PY=envs/rankup/bin/python
$PY - <<'PY'
import json
from pathlib import Path
for p in ['causal_p0p1p2/seed0_P1_fold0/result.json','causal_v2/seed0_P1U_fold0/result.json']:
    d=json.load(open(p))
    print('FILE',p)
    print(json.dumps({k:v for k,v in d.items() if k!='grad_logs'},indent=1)[:1800])
# search all result.json for 0.189408
import glob
for f in glob.glob('/root/autodl-tmp/rankup_project/**/result.json',recursive=True):
    try:
        d=json.load(open(f))
        m=d.get('metrics',{}).get('mae')
        if m and abs(m-0.189408)<1e-5:
            print('MATCH',f,m,d.get('arm'),d.get('seed'),d.get('fold'))
    except Exception as e:
        pass
PY
