#!/bin/bash
cd /root/autodl-tmp/rankup_project/Semi-Supervised-Regression-m1-validity-v2
/root/autodl-tmp/rankup_project/envs/rankup/bin/python - <<'PY'
import json
p='docs/m1/M1_TARGET_UTILITY_VALIDITY_V2_RUN_MANIFEST.json'
d=json.load(open(p))
print('top keys:', list(d.keys()))
for k,v in d.items():
    if isinstance(v,list):
        print(k, 'list len', len(v), 'first', v[:2])
    elif isinstance(v,dict):
        print(k, 'dict keys', list(v.keys())[:12])
    else:
        print(k, '=', str(v)[:120])
PY
echo "== pth files =="
find . -name '*.pth' -o -name '*.pt' | head -20
