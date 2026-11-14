cd /root/autodl-tmp/rankup_project
PY=envs/rankup/bin/python
$PY - <<'PY'
import json,glob
for f in glob.glob('/root/autodl-tmp/rankup_project/Semi-Supervised-Regression*/outputs/p2_honest/p2_calibration.json')[:3]:
    d=json.load(open(f))
    print('FILE',f)
    print(json.dumps(d['results'],indent=1)[:3000])
    break
PY
