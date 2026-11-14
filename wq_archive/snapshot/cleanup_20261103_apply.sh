#!/bin/bash
set -u
cd /root/autodl-tmp/rankup_project || exit 1
PY=envs/rankup/bin/python

echo "===== 0. before ====="
df -h /root/autodl-tmp | tail -1
du -sh Semi-Supervised-Regression Semi-Supervised-Regression-avrrc Semi-Supervised-Regression-vadswap 2>/dev/null

echo "===== 1. manifest groups ====="
$PY - <<'PY'
import json, collections
m = json.load(open('/root/autodl-tmp/rankup_project/cleanup_20261103/deletion_manifest.json'))
g = collections.defaultdict(lambda: [0, 0])
for f in m['files']:
    g[f['cluster']][0] += 1
    g[f['cluster']][1] += f['bytes']
for k, (n, b) in sorted(g.items()):
    print(f"  {k:<24}{n:>4} files {b/2**30:>7.2f} GB")
print(f"  TOTAL {len(m['files'])} files {m['bytes']/2**30:.2f} GB")
PY

echo "===== 2. dry run (hash verification) ====="
$PY cleanup_20261103_delete.py
DRY=$?
echo "dry_rc=$DRY"
if [ $DRY -ne 0 ]; then echo "ABORT: dry run failed"; exit 1; fi

echo "===== 3. apply ====="
$PY cleanup_20261103_delete.py --apply
APP=$?
echo "apply_rc=$APP"
if [ $APP -ne 0 ]; then echo "ABORT: apply refused"; exit 2; fi

echo "===== 4. post-delete verification ====="
$PY cleanup_20261103_verify.py after
echo "verify_rc=$?"

echo "===== 5. after ====="
df -h /root/autodl-tmp | tail -1
du -sh Semi-Supervised-Regression Semi-Supervised-Regression-avrrc Semi-Supervised-Regression-vadswap 2>/dev/null
find /root/autodl-tmp/rankup_project -xdev -name '*.pth' -type f | wc -l
