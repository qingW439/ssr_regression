#!/bin/bash
cd /root/autodl-tmp/rankup_project
echo "mem.max=$(cat /sys/fs/cgroup/memory.max 2>/dev/null)"
echo "mem.current=$(cat /sys/fs/cgroup/memory.current 2>/dev/null)"
/root/autodl-tmp/rankup_project/envs/rankup/bin/python -u verify_split.py
echo "== mmap load =="
/root/autodl-tmp/rankup_project/envs/rankup/bin/python -u - <<'PY'
import torch
p='/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-m1-validity-v2/saved_models/vad_research/m1_target_validity_v2/reference_320_only.pth'
d=torch.load(p, map_location='cpu', weights_only=False, mmap=True)
print('keys', list(d.keys()))
for k,v in d.items():
    if k!='model':
        print(k, type(v).__name__, (list(v.keys())[:5] if isinstance(v,dict) else str(v)[:120]))
PY
echo "rc=$?"
