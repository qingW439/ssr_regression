#!/bin/bash
set -e
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
$PY - <<'PY'
import pandas as pd
p="/root/autodl-tmp/rankup_project/data/emobank_source/EmoBank/corpus/raw.csv"
d=pd.read_csv(p)
print(d.columns.tolist(), len(d))
print(d.head(5).to_string())
print("--- emobank.csv ---")
e=pd.read_csv("/root/autodl-tmp/rankup_project/data/emobank_source/EmoBank/corpus/emobank.csv")
print(e.columns.tolist(), len(e))
print(e.head(5).to_string())
PY
