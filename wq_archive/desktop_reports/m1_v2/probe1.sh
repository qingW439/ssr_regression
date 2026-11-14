set -e
cd /root/autodl-tmp/rankup_project
ls -la *manifest* *protocol* 2>/dev/null | head -20
PY=envs/rankup/bin/python
$PY - <<'PY'
import json,glob
for f in glob.glob('/root/autodl-tmp/rankup_project/*manifest*.json')[:3]:
    print('FILE',f)
    m=json.load(open(f))
    print(type(m), list(m)[:8] if isinstance(m,dict) else len(m))
    print(json.dumps(m, indent=1)[:1800])
PY
echo '== dirs =='
ls -d Semi-Supervised-Regression-rankup-m1/outputs/rankup_m1_v2/off_* | sed 's#.*/##' | sed 's/_seed.*//' | sort | uniq -c
