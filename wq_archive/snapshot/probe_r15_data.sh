#!/bin/bash
set -e
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
$PY - <<'PY'
import pandas as pd
base="/root/autodl-tmp/rankup_project/data/emobank_processed/lb500_s0"
d=pd.read_parquet(base+"/train_lb.parquet")
print("LB columns:", d.columns.tolist(), "n=", len(d))
print(d.head(5).to_string())
u=pd.read_parquet(base+"/train_ulb.parquet")
print("ULB columns:", u.columns.tolist(), "n=", len(u))
print(u.head(5).to_string())
print("id samples:", u["id"].head(20).tolist())
PY
echo "--- raw emobank ---"
find /root/autodl-tmp/rankup_project/data -maxdepth 3 -iname '*emobank*' -o -iname '*emobank*' | head -30
find /root/autodl-tmp/rankup_project -maxdepth 4 -iname '*emobank*' | head -40
